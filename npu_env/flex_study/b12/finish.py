"""Retry independent failed collections, save phase one, then apply the gates."""
from collections import Counter
import shutil
from pathlib import Path

from analyze import collect, read
from cases import CASES, OUT, write
from suite import passed, job, validate_ok, HERE
from report import report
from phase2 import supplement, run_ablation
from appendix import appendix


def finish():
    for c in CASES:
        if not validate_ok(c):continue
        for s in range(3):
            for scope in ("fresh","ready"):
                if not passed(OUT/c.key/f"bench-{s}-{scope}.status.json"):job(c,"bench",s,scope)
        for scope in ("fresh","ready"):
            if not passed(OUT/c.key/f"trace-0-{scope}.status.json"):job(c,"trace",scope=scope)
    traces,cores,walls=collect()
    for c in CASES:
        if not validate_ok(c):continue
        for scope in ("fresh","ready"):
            if any(x["case"]==c.key and x["scope"]==scope for x in traces):continue
            status=OUT/c.key/f"trace-0-{scope}.status.json"
            if passed(status):
                previous=read(status)
                previous["status"]="failed_export"
                write(status,previous)
            job(c,"trace",scope=scope)
    traces,cores,walls=collect()
    for c in CASES:
        if not validate_ok(c):continue
        for v in c.variants:
            roles={x["role"] for x in cores if x["case"]==c.key and x["variant"]==v}
            for role in (({"fwd","dq","dkdv"} if c.mode=="train" else {"fwd"})-roles):
                found=next((t["name"] for r in traces if r["case"]==c.key and r["variant"]==v
                            for t in r["tasks"] if t["category"]==role),None)
                if not found:continue
                if c.impl=="post11":
                    found={"fwd":"triton_flex_attention_fwd_mask_out","dkdv":"triton_flex_attention_bwd_dkdv","dq":"triton_flex_attention_bwd_dq"}[role]
                job(c,"pmu",variant=v,root=OUT/"pmu_supplement"/role,cache_root=OUT/"cache",kernel_filter=found)
    report()
    from check_coverage import check
    check()
    traces,cores,walls=collect()
    write(OUT/"phase1_checkpoint.json",dict(phase="phase1_saved",case_count=len(CASES),
        correctness=sum(len(read(OUT/c.key/"validate-0-fresh.json").get("checks",[])) for c in CASES),
        measured_wall_groups=len(walls),trace_steps=len(traces),pmu_launches=len(cores)))
    print("PHASE_ONE_SAVED",flush=True)
    truth={(r["mask"],r["variant"]):r for r in read(OUT/"truth/index.json")}
    decisions=supplement(traces,cores,truth)
    write(OUT/"phase2/decisions.json",decisions)
    print({key:(v["state"],v["W"]) for key,v in decisions.items()},flush=True)
    for key in ("A-post11","B-swa","B-post11"):
        if decisions[key]["state"]=="已触发":
            run_ablation(key,decisions[key])
    appendix()
    source=OUT/"environment"/"harness"
    source.mkdir(parents=True,exist_ok=True)
    for p in HERE.glob("*.py"):shutil.copy2(p,source/p.name)
    print("APPENDIX_SAVED",flush=True)


if __name__=="__main__":finish()
