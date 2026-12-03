"""Checkpointed sequential driver. Invoke on the deployed host."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from cases import CASES, ROOT, OUT, write

HERE=Path(__file__).resolve().parent


def passed(path):
    return path.exists() and json.loads(path.read_text()).get("status")=="passed"


def job(case,action,seed=0,scope="fresh",variant=None,root=OUT,extra=(),cache_root=None,kernel_filter=None):
    directory=root/case.key
    name=f"{action}-{seed}-{scope}"+(f"-v{variant}" if variant is not None else "")
    directory.mkdir(parents=True,exist_ok=True)
    result=directory/(name+".json")
    status=directory/(name+".status.json")
    if passed(status): return
    if status.exists() or result.exists():
        prior=directory/"attempts"/(name+"-"+str(time.time_ns()))
        prior.mkdir(parents=True)
        for f in [result,status,directory/(name+".command.sh"),directory/(name+".log"),
                  directory/(name+"-trace"),directory/(name+"-pmu"),directory/(name+".export_error.json")]:
            if f.exists(): f.rename(prior/f.name)
    script="npu_env/"+("torch_npu_post11/" if case.impl=="post11" else "")+"activate.sh"
    cache=(cache_root or root/"cache")/case.key
    app=["python",str(HERE/"measure.py"),case.key,action,"--scope",scope,"--seed",str(seed),"--output",str(result)]
    app+=list(extra)
    if variant is not None: app+=["--variant",str(variant)]
    if action=="pmu":
        kernel=kernel_filter or {"post11":"triton_flex_attention_","swa":"_swa_","flash":"paged_prefill_kernel"}.get(case.impl,"flex_attention")
        app=["msprof","op","--kernel-name="+kernel,"--aic-metrics=Occupancy","--launch-count=100",
             "--replay-mode=application","--warm-up=0","--output="+str(directory/(name+"-pmu")),
             "--application="+shlex.join(app)]
    cmd=f"cd {ROOT} && source {script} && cd mojo_opset && export TRITON_CACHE_DIR={cache}/triton TORCHINDUCTOR_CACHE_DIR={cache}/inductor && "+shlex.join(
        ["python","../npu_env/run_npu.py","--device","auto","--"]+app)
    (directory/(name+".command.sh")).write_text(cmd+"\n")
    while True:
        log=directory/(name+".log")
        with log.open("a") as f:
            rc=subprocess.call(["bash","-c",cmd],stdout=f,stderr=subprocess.STDOUT)
        if rc!=75: break
        tail=log.read_text()[-450:]
        if "No requested card is available" not in tail and "Resource temporarily unavailable" not in tail: break
        time.sleep(45)
    ok=rc==0 and passed(result)
    write(status,dict(status="passed" if ok else "failed",exit_code=rc,command=cmd))
    print(case.key,name,ok,flush=True)


def validate_ok(c):
    return passed(OUT/c.key/"validate-0-fresh.status.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["audit","validate","bench","trace","pmu"])
    args=parser.parse_args()
    representatives=[CASES[i] for i in (0,1,8,12,13,14,10,11)]
    if args.stage=="audit":
        for c in representatives: job(c,"audit",variant=0)
    elif args.stage=="validate":
        for c in CASES:
            job(c,"validate")
    elif args.stage=="bench":
        for c in representatives:
            job(c,"audit",variant=0)
        for c in CASES:
            if not validate_ok(c): job(c,"validate")
        for seed in range(3):
            ordered=CASES[seed*5:]+CASES[:seed*5]
            if seed==1: ordered=ordered[::-1]
            for c in ordered:
                if validate_ok(c):
                    for scope in ("fresh","ready"): job(c,"bench",seed,scope)
    else:
        for c in CASES:
            if validate_ok(c):
                if args.stage=="trace":
                    for scope in ("fresh","ready"): job(c,"trace",scope=scope)
                else:
                    for v in c.variants: job(c,"pmu",variant=v)
