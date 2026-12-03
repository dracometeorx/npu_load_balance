"""Check per-case sample counts, both trace scopes, actual dispatch and PMU."""
from collections import Counter
import gzip
import hashlib
from pathlib import Path
from cases import CASES, OUT, L, write
from analyze import read, phase


def signature(record,impl):
    if impl=="post11":
        return sorted((a["phase"],a["kernel"].rsplit("_",1)[0],a["constants"],a["gqa_groups"]) for a in record.get("active",[]))
    return dict(kernels=[(x["kernel"],x["params"]) for x in record["launches"] if phase(x["kernel"]) in ("fwd","dq","dkdv")],plan=record.get("plan"))


def check():
    traces=read(OUT/"analysis/trace.json");pmus=read(OUT/"analysis/pmu.json")
    inventory=[];issues=[]
    for truth in read(OUT/"truth/index.json"):
        path=OUT/"truth"/f'{truth["mask"]}-v{truth["variant"]}.u8.gz'
        raw=gzip.decompress(path.read_bytes())
        assert len(raw)==L*L and hashlib.sha256(raw).hexdigest()==truth["sha256"] and sum(raw)==truth["E"]
    for c in CASES:
        d=OUT/c.key
        validation=read(d/"validate-0-fresh.json")
        correct={(r["spec"]["variant"],r["spec"]["seed"]) for r in validation["checks"]}
        for v in c.variants:
            row=dict(case=c.key,variant=v,correct_seeds=sorted(s for x,s in correct if x==v))
            valid=len(row["correct_seeds"])==3
            expected_roles={"fwd","dq","dkdv"} if c.mode=="train" else {"fwd"}
            sigs=[]
            for scope in ("fresh","ready"):
                counts=[]
                for seed in range(3):
                    p=d/f"bench-{seed}-{scope}.json"
                    if p.is_file():
                        r=read(p)
                        counts.append(sum(x["variant"]==v for x in r.get("samples",[])) if r["status"]=="passed" else 0)
                    else:counts.append(0)
                valid &= counts==[30//len(c.variants)]*3
                row[scope+"_sample_counts"]=counts
                p=d/f"trace-0-{scope}.json"
                t=[x for x in traces if x["case"]==c.key and x["variant"]==v and x["scope"]==scope]
                valid &= len(t)==(3 if c.mask in ("window","window_sink") else 1)
                row[scope+"_trace_steps"]=len(t)
                if p.is_file():
                    a=next((r for r in read(p).get("trace_dispatch",[]) if r["spec"]["variant"]==v),None)
                    if a:sigs.append(signature(a,c.impl))
                    if a and c.impl=="post11":
                        host={x["kernel"] for x in a["active"]}
                        hw={k["name"].removesuffix("_mix_aic") for tx in t for k in tx["tasks"] if k["category"] in expected_roles}
                        row[scope+"_actual_post11_calls"]=sorted(host)
                        row[scope+"_post11_trace_match"]=host==hw
                        valid &= host==hw
                        cache=OUT/"cache"/c.key/"inductor"
                        valid &= all((cache/x["wrapper"]).is_file() for x in a["active"])
            row["same_main_configuration_and_plan"]=len(sigs)==2 and sigs[0]==sigs[1]
            hw=[x for x in pmus if x["case"]==c.key and x["variant"]==v]
            row["pmu_launches"]=dict(Counter(x["role"] for x in hw if x["role"] in expected_roles))
            row["physical_pmu_cards"]=sorted({str(x.get("card") or x["device"]) for x in hw})
            valid &= expected_roles<=set(row["pmu_launches"]) and row["same_main_configuration_and_plan"]
            row["complete"]=bool(valid)
            inventory.append(row)
            if not valid:issues.append(row)
    result=dict(cases=len(CASES),variants=len(inventory),complete=sum(x["complete"] for x in inventory),
                samples=sum(sum(x[scope+"_sample_counts"]) for x in inventory for scope in ("fresh","ready")),
                trace_steps=len(traces),missing=issues,rows=inventory)
    write(OUT/"coverage_check.json",result)
    print("Coverage",result["complete"],"/",len(inventory),"variants;",result["samples"],"samples.",flush=True)
    return result


if __name__=="__main__":check()
