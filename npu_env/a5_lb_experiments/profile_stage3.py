"""Same-card PMU and pipeline collection, separate from unprofiled wall timing."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import sys
import time

from clock_audit import Clock
CARD=os.environ.get("NPU_PREFLIGHT_DEVICE")
OUT=Path(os.environ.get("A5_CASE_DIR","."))


@contextmanager
def record_main_kernels(record, planners, label):
    from triton.runtime.jit import JITFunction
    original = JITFunction.run
    targets = {"onchip_dkdv", "flex_attention_backward_dkdv_kernel",
               "flex_attention_backward_dkdv_kernel_tasklist"}
    def run(kernel, *args, **kwargs):
        name = kernel.fn.__name__
        if name in targets or name=="build_plan":
            entries=planners if name=="build_plan" else record
            entries.append(dict(**label,kernel=name,start_ns=time.time_ns()))
        return original(kernel,*args,**kwargs)
    JITFunction.run = run
    try:
        yield
    finally:
        JITFunction.run = original


def collect(index, occupancy):
    from matrix import CASES, IMPL, NAMES, Case, base, device_plan, fresh, rr_plan, torch, write
    torch.set_num_threads(4)
    import torch_npu.profiler as prof
    from contextlib import nullcontext
    c = Case(*CASES[index])
    mask = c.build()
    warmed = {k:fresh(mask) for k in NAMES}
    if occupancy:
        n=c.length//128
        hq,hk=c.inputs[0].shape[1],c.inputs[1].shape[1]
        for name, bm in warmed.items():
            attrs=base._prepare_block_mask_attrs(bm,c.inputs[0],n,128,128)
            planner={"rr":rr_plan,"device":device_plan.get_plan}.get(name,base._get_or_build_load_balance_plan)
            planner(bm,attrs,1,hq,hk,n,n,1,1,c.inputs[0].device,True)
    else:
        for name in NAMES:
            c.step(IMPL[name], warmed[name])
    torch.npu.synchronize()
    clock = Clock()
    calls, steps, planners = [], [], []
    context = nullcontext() if occupancy else prof.profile(
        activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
        record_shapes=True, experimental_config=prof._ExperimentalConfig(
            profiler_level=prof.ProfilerLevel.Level1, aic_metrics=prof.AiCMetrics.PipeUtilization),
        on_trace_ready=prof.tensorboard_trace_handler(str(OUT/"pipe")))
    with context as profile:
        for mode in ("ready","fresh-schedule"):
            for name in NAMES:
                bm = warmed[name] if mode=="ready" else fresh(mask)
                label = dict(index=index, mode=mode, impl=name)
                with record_main_kernels(calls,planners,label):
                    before = clock.read()
                    annotation=(nullcontext() if occupancy else
                                torch.profiler.record_function(f"A5step/{index}/{mode}/{name}"))
                    with annotation:
                        c.step(IMPL[name], bm)
                    torch.npu.synchronize()
                    after = clock.read()
                steps.append(dict(**label, before=before, after=after))
                if profile is not None:
                    profile.step()
        if not occupancy:
            (OUT/"device_work_finished_ns.txt").write_text(str(time.time_ns()))
    if len(calls) != len(steps):
        raise ValueError(f"Unexpected dK/dV dispatch sequence: {calls}")
    write(OUT/"manifest.json",dict(physical_card=int(CARD), steps=steps,calls=calls,planners=planners,index=index))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["occupancy","op-pipe","capture","pipeline"])
    parser.add_argument("index",type=int)
    args = parser.parse_args()
    if not CARD or CARD != os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        parser.error("launch via run_npu.py")
    if args.action in ("occupancy","op-pipe"):
        app=shlex.join([sys.executable,str(Path(__file__).resolve()),"capture",str(args.index)])
        metric="Occupancy" if args.action=="occupancy" else "PipeUtilization"
        replay=os.getenv("A5_PROF_REPLAY","kernel")
        if replay=="application":
            # Retry the fast kernel mode after correcting a filter. A failed
            # collection with a different filter does not test kernel replay.
            earlier=OUT.parent.glob("occupancy-"+str(args.index)+"-*/command.txt")
            tried_filter=any("--kernel-name=*dkdv*" in f.read_text() and "--replay-mode=kernel" in f.read_text()
                             and (f.parent/"exit").exists() and (f.parent/"exit").read_text().strip()=="0" for f in earlier)
            if not tried_filter:
                replay="kernel"
        cmd=["msprof","op","--kernel-name=*dkdv*","--aic-metrics="+metric,
             "--launch-count=8","--warm-up=0","--replay-mode="+replay,
             "--output="+str(OUT/"pmu"),"--application="+app]
        (OUT/"command.txt").write_text(shlex.join(cmd)+"\n")
        os.execvp(cmd[0], cmd)
    collect(args.index,args.action=="capture")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
