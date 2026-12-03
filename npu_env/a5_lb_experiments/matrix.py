"""Paired A5 runs. Mask construction is synchronized outside timed intervals."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
from types import SimpleNamespace
import traceback

from attention_case import Case, base, torch
import device_plan
import onchip

CASES = [(1024,"causal",256)] + [(1024,m,w) for m in ("window","window_sink") for w in (256,204,170)] + [(1024,"text_image",256)] + [(4096,m,1024) for m in ("causal","window","text_image","video")]
NAMES = ["tasklist","rr","onchip","device"]
OUT = Path(os.environ.get("A5_CASE_DIR", "."))
CARD = os.environ.get("NPU_PREFLIGHT_DEVICE")


def with_globals(fn, **changes):
    from types import FunctionType
    return FunctionType(fn.__code__, dict(fn.__globals__, **changes),
                        fn.__name__, fn.__defaults__, fn.__closure__)


def rr_dkdv(bm,z,hk,nk,km,cores,device,build_dkdv):
    return base._build_dkdv_side_plan(bm,z,hk,nk,km,cores,device,False)


# Same RR switches as the historical Mojo harness. Retain the branch's
# original cache, tensor allocation, and forward/backward orchestration.
rr_q = with_globals(base._build_q_side_plan, _may_need_q_task_schedule=lambda *args: False)
rr_builder = with_globals(base._build_load_balance_plan, _build_q_side_plan=rr_q,
                          _build_dkdv_side_plan=rr_dkdv)
rr_plan = with_globals(base._get_or_build_load_balance_plan, _build_load_balance_plan=rr_builder)
rr = SimpleNamespace(
    flex_attention_fwd_impl=with_globals(base.flex_attention_fwd_impl, _get_or_build_load_balance_plan=rr_plan),
    flex_attention_bwd_impl=with_globals(base.flex_attention_bwd_impl, _get_or_build_load_balance_plan=rr_plan))
IMPL = dict(tasklist=base, rr=rr, onchip=onchip, device=device_plan)


def fresh(mask):
    # A new BlockMask object shares immutable, prebuilt sparse metadata. The
    # first attention call sees exactly the same cache miss as a new builder result.
    bm = copy.copy(mask)
    for attr in ("_a5_device_key","_a5_device_plan","_load_balance_plan","_load_balance_plan_cache_key"):
        if hasattr(bm,attr):
            delattr(bm,attr)
    return bm


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2)+"\n")
    tmp.replace(path)


def check_plan(bm, case):
    plan = bm._a5_device_plan
    nb = case.length//128
    hq, hk = case.cpu[0].shape[1], case.cpu[1].shape[1]
    qids = plan.q_task_ids.cpu().tolist()
    offsets = plan.dkdv_task_offsets.cpu().tolist()
    active = plan.dkdv_work_items[:offsets[-1]].cpu().tolist()
    weights = (bm.q_num_blocks + bm.full_q_num_blocks).flatten().cpu().tolist()
    hot = plan.hot_columns.cpu().tolist()
    assert sorted(qids)==list(range(hq*nb))
    assert offsets==sorted(offsets) and offsets[0]==0 and len(offsets)==29
    observed_slots = set()
    for h in range(hk):
        for c in range(nb):
            parts = sorted((a,b,s) for head,col,a,b,s in active if (head,col)==(h,c))
            assert parts and parts[0][0]==0 and parts[-1][1]==weights[c]
            assert all(a[1]==b[0] for a,b in zip(parts,parts[1:]))
            if c in hot:
                slots = [(h*len(hot)+hot.index(c))*4 + i for i in range(4)]
                assert [s for _,_,s in parts]==slots
                observed_slots.update(slots)
            else:
                assert parts==[(0, weights[c], -1)]
    return dict(q_slots=len(qids), active_items=len(active), offsets=offsets,
                hot_columns=hot, partial_slots=len(observed_slots), weights=weights,
                table_shape=list(plan.dkdv_work_items.shape))


def correctness(case, bm):
    ref = case.reference()
    result = {}
    for name, mod in IMPL.items():
        mask = fresh(bm)
        a = [x.detach().cpu() for x in case.step(mod, mask)]
        b = [x.detach().cpu() for x in case.step(mod, mask)]
        row = {}
        for k,x,y,repeated in zip(("out","dq","dk","dv"), a, ref, b):
            row[k] = dict(violations=int((~torch.isclose(x.float(),y,atol=.005,rtol=.005)).sum()),
                          max_abs=float((x.float()-y).abs().max()),
                          repeat_equal=torch.equal(x.view(torch.int16),repeated.view(torch.int16)))
        result[name] = row
        if name=="device":
            result["plan"] = check_plan(mask,case)
    return result


def wall(case, bm):
    caches = {name:fresh(bm) for name in NAMES}
    for name in NAMES:
        case.step(IMPL[name],caches[name])
    torch.npu.synchronize()
    rows = []
    for trial in range(3):
        order = NAMES[trial:] + NAMES[:trial]
        for mode in ("ready","fresh-schedule"):
            for name in order:
                resources = ([caches[name]] * 24 if mode=="ready"
                             else [case.build() for _ in range(24)])
                torch.npu.synchronize()
                mod=IMPL[name]
                for _ in range(6):
                    case.step(mod,caches[name])
                torch.npu.synchronize()
                samples=[]
                for m in resources:
                    start=time.time_ns()
                    t0=time.perf_counter_ns()
                    case.step(mod,m)
                    torch.npu.synchronize()
                    us=(time.perf_counter_ns()-t0)/1000.
                    samples.append(dict(us=us,start_ns=start,end_ns=time.time_ns()))
                rows.append(dict(impl=name,trial=trial,mode=mode,samples=samples))
    return rows


def planning(case, bm):
    n=case.length//128
    hq,hk=case.inputs[0].shape[1],case.inputs[1].shape[1]
    attrs=base._prepare_block_mask_attrs(bm,case.inputs[0],n,128,128)
    rows=[]
    for trial in range(3):
        for name,planner in (("tasklist",base._get_or_build_load_balance_plan),
                             ("device",device_plan.get_plan)):
            cases=[]
            for _ in range(12):
                obj=fresh(bm)
                torch.npu.synchronize()
                begin_ns=time.time_ns()
                start=time.perf_counter_ns()
                planner(obj,attrs,1,hq,hk,n,n,1,1,case.inputs[0].device,True)
                submit=time.perf_counter_ns()
                torch.npu.synchronize()
                done=time.perf_counter_ns()
                end_ns=time.time_ns()
                cases.append(dict(submit_us=(submit-start)/1000.,wall_us=(done-start)/1000.,
                                  start_ns=begin_ns,end_ns=end_ns))
            rows.append(dict(trial=trial,impl=name,samples=cases))
    return rows


def audited_timings(c,bm,result):
    import bisect
    import sys
    audit=OUT/"active_clock.csv"
    proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).with_name("clock_audit.py")),str(audit)])
    try:
        for _ in range(200):
            if proc.poll() is not None:
                raise RuntimeError(f"clock sampler exited {proc.returncode}")
            if audit.exists() and audit.stat().st_size>100:
                break
            time.sleep(.01)
        result["timings"]=wall(c,bm)
        result["planning"]=planning(c,bm)
        (OUT/"device_work_finished_ns.txt").write_text(str(time.time_ns()))
    finally:
        proc.terminate()
        proc.wait()
    with audit.open() as f:
        readings=list(csv.DictReader(f))
    stamps=[(int(v["begin_ns"])+int(v["end_ns"]))//2 for v in readings]
    def match(s):
        left=bisect.bisect_left(stamps,s["start_ns"])
        right=bisect.bisect_right(stamps,s["end_ns"])
        if left==right:
            # Brief calls may lie between two reads. Both sides must be
            # present and within 4 ms, with identical healthy clocks.
            if left==0 or right==len(stamps) or s["start_ns"]-stamps[left-1]>4_000_000 or stamps[right]-s["end_ns"]>4_000_000:
                return []
            left-=1
            right+=1
        return sorted({int(v["current_mhz"]) if int(v["status"])==0 else -1 for v in readings[left:right]})
    for group in result["timings"]+result["planning"]:
        for sample in group["samples"]:
            sample["observed_mhz"]=match(sample)
        ok=[s for s in group["samples"] if s["observed_mhz"]==[1650]]
        group["accepted"]=len(ok)
        if "mode" in group:
            group["median_us"]=statistics.median(s["us"] for s in ok) if ok else None


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["validate","bench"])
    p.add_argument("index",type=int)
    args=p.parse_args()
    assert CARD and CARD==os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    torch.set_num_threads(4)
    length,mask,w=CASES[args.index]
    result=dict(index=args.index,length=length,mask=mask,window=w,physical_card=int(CARD),
                action=args.action,start_ns=time.time_ns())
    try:
        c=Case(length,mask,w)
        bm=c.build()
        torch.npu.synchronize()
        if args.action=="validate":
            result["checks"]=correctness(c,bm)
            result["passed"]=all(v["violations"]==0 and (v["repeat_equal"] or name in ("rr","tasklist"))
                                 for name in NAMES for v in result["checks"][name].values())
        else:
            audited_timings(c,bm,result)
            result["passed"]=True
    except Exception:
        result.update(passed=False,traceback=traceback.format_exc())
    result["end_ns"]=time.time_ns()
    write(OUT/"case.json",result)
    print("case",args.action,args.index, result["passed"],flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
