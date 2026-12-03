import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

from cases import CASES, OUT, write
from runtime import Runtime
from worker import compiler_state, summary


def main(args,case,res):
    res["requested_tiles"]=dict(mask=[128,128],forward=[128,128],dq=[128,128],dkdv=[128,args.tile_n])
    r=Runtime(case,res,args.tile_n,args.dispatch,args.multibuffer)
    t=r.t
    variants=list(case.variants) if args.variant is None else [args.variant]
    start=time.perf_counter()
    r.inputs(args.seed)
    r.sync()
    res["input_ms"]=(time.perf_counter()-start)*1000
    specs=[case.spec(v,args.seed) for v in variants]
    res["specs"]=specs
    if args.action=="validate":
        errors=[]
        for seed in range(3):
            if seed!=args.seed: r.inputs(seed)
            for v in variants:
                s=case.spec(v,seed)
                try:
                    if seed==0:
                        record=r.audit(s)
                    else:
                        resource=r.prepare(s,True)
                        out=r.run(s,resource)
                        record=dict(spec=s,max_abs=r.verify(s,resource,out))
                    res.setdefault("checks",[]).append(record)
                except Exception:
                    errors.append(dict(spec=s,traceback=traceback.format_exc()))
                res["errors"]=errors
                write(args.output,res)
        assert not errors,errors[0]
        return
    if args.action=="audit":
        for s in specs:
            if args.action=="audit":
                record=r.audit(s)
            else:
                resources=r.prepare(s,True)
                out=r.run(s,resources)
                record=dict(spec=s,max_abs=r.verify(s,resources,out))
            res.setdefault("checks",[]).append(record)
            write(args.output,res)
        return
    if args.action=="pmu":
        for s in specs:
            resource=r.prepare(s)
            repeats=3 if case.mask in ("window","window_sink") else 1
            for _ in range(repeats):
                r.run(s,resource)
                r.sync()
        return
    if args.action=="trace":
        res["trace_dispatch"]=[r.audit(s) for s in specs]
        write(args.output,res)
    prepared={}
    def warm(s):
        resource=r.prepare(s)
        r.run(s,resource)
        r.sync()
        return resource
    start=time.perf_counter()
    for s in specs:
        resource=warm(s)
        if args.scope=="ready":
            prepared[s["variant"]]=resource
        del resource
    res["warm_ms"]=(time.perf_counter()-start)*1000
    if args.scope=="ready":
        for s in specs:
            resource=prepared[s["variant"]]
            plan=getattr(resource,"_load_balance_plan",None)
            out=r.run(s,resource)
            checks=r.verify(s,resource,out)
            assert plan is getattr(resource,"_load_balance_plan",None)
            res.setdefault("ready_verified",[]).append(dict(spec=s,max_abs=checks,identity=id(resource),
                mojo_plan_identity=id(plan) if plan is not None else None))
            del out
    before=compiler_state(t)
    def step(s,segmented=False,traced=False):
        v=s["variant"]
        w,g=s["W"],s["G"]
        if args.scope=="ready" and case.impl=="swa":
            r.module.get_mask_causal_with_window(128,128,w,g)
        if args.scope=="ready" and case.impl=="flash":
            assert len(specs)==1
        r.sync()
        stamps=[]
        def mark():
            if segmented:
                r.sync()
                stamps.append(time.perf_counter_ns())
        def label(name):
            return t.profiler.record_function(name) if traced else contextlib.nullcontext()
        cache=lambda:getattr(r.module,"_COMPRESSED_MASK",None) if case.impl=="swa" else None
        old=cache()
        resource=prepared.get(v)
        if not segmented and not traced:
            tic=time.perf_counter_ns()
            if args.scope=="fresh":
                resource=r.prepare(s)
            r.clear(resource)
            out=r.forward(s,resource)
            after_f=cache() if case.impl=="swa" else None
            r.backward(out,resource)
            r.sync()
            toc=time.perf_counter_ns()
            row=dict(seed=args.seed,variant=v,W=w,G=g,scope=args.scope,ms=(toc-tic)/1e6,card=res["card"])
            if case.impl=="swa":
                row.update(forward_template_hit=old is after_f,backward_template_hit=after_f is cache())
                assert row["backward_template_hit"] and (args.scope!="ready" or row["forward_template_hit"])
            return row
        with label(f"step_{args.scope}_v{v}"):
            tic=time.perf_counter_ns()
            if args.scope=="fresh":
                with label("cpu_metadata"):
                    h=r.host(s)
                mark()
                with label("h2d"):
                    h={k:x.npu() for k,x in h.items()}
                mark()
                with label("external_build_layout"):
                    resource=r.build(s,h)
                mark()
            with label("forward"):
                r.clear(resource)
                out=r.forward(s,resource)
            after_f=cache()
            mark()
            if r.training:
                with label("backward"):
                    r.backward(out,resource)
            r.sync()
            toc=time.perf_counter_ns()
        row=dict(seed=args.seed,variant=v,W=w,G=g,scope=args.scope,ms=(toc-tic)/1e6,card=res["card"])
        if case.impl=="swa":
            row.update(forward_template_hit=old is after_f,backward_template_hit=after_f is cache())
            assert row["backward_template_hit"] and (args.scope!="ready" or row["forward_template_hit"])
        if segmented:
            edges=[tic]+stamps+[toc]
            names=(["cpu","h2d","build"] if args.scope=="fresh" else [])+["forward","backward_or_final_sync"]
            row["parts_ms"]=dict(zip(names,[(b-a)/1e6 for a,b in zip(edges,edges[1:])]))
        return row
    if args.action=="bench":
        rows=[step(specs[i%len(specs)]) for i in range(30)]
        res.update(samples=rows,summary=summary([x["ms"] for x in rows]),
                   by_variant={s["variant"]:summary([x["ms"] for x in rows if x["variant"]==s["variant"]]) for s in specs})
        res["components"]=[step(specs[i%len(specs)],True) for i in range(30)]
        after=compiler_state(t)
        assert before==after,"Compilation state changed during timing"
    elif args.action=="trace":
        import torch_npu.profiler as prof
        dest=args.output.parent/(args.output.stem+"-trace")
        with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU],
                          record_shapes=True,experimental_config=prof._ExperimentalConfig(
                          profiler_level=prof.ProfilerLevel.Level1,aic_metrics=prof.AiCMetrics.PipeUtilization),
                          on_trace_ready=prof.tensorboard_trace_handler(str(dest))) as p:
            repeats=3 if case.mask in ("window","window_sink") else 1
            for rep in range(repeats):
                for s in specs:
                    res.setdefault("traced_steps",[]).append(dict(step(s,traced=True),repeat=rep))
                    p.step()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case",choices=[c.key for c in CASES])
    p.add_argument("action",choices=["audit","validate","bench","trace","pmu"])
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--variant",type=int)
    p.add_argument("--scope",choices=["fresh","ready"],default="fresh")
    p.add_argument("--tile-n",type=int,choices=[64,128],default=128)
    p.add_argument("--dispatch",choices=["bwd_dkdv"])
    p.add_argument("--multibuffer",type=int,choices=[0,1])
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    res=dict(case=a.case,action=a.action,scope=a.scope,seed=a.seed,status="running",command=sys.argv)
    write(a.output,res)
    try:
        main(a,next(c for c in CASES if c.key==a.case),res)
        res["status"]="passed"
    except Exception:
        res.update(status="failed",traceback=traceback.format_exc())
        traceback.print_exc()
    write(a.output,res)
    sys.exit(int(res["status"]!="passed"))
