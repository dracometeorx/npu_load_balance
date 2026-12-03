"""Apply the plan's two independent gates to saved phase-one evidence."""
import json
import math
import statistics
from pathlib import Path

from cases import OUT, CASES, HQ, HKV, L, BLOCK, write
from analyze import collect, collect_export, read, pmu, trace, phase
from suite import job, passed

P2=OUT/"phase2"


def middle(xs): return statistics.median(xs)


def summary(xs):
    return dict(median=middle(xs),min=min(xs),max=max(xs),samples=xs)


def swa_assignment(w,g,n,groups):
    # Matches _swa_bwd_dkdv_kernel for B=1 and Lq=Lkv. Count actual KV
    # tasks assigned to the program loop, including the tail redistribution.
    chunks=math.ceil(L/n)
    ratio=(L//BLOCK)//(math.ceil(w/BLOCK)+1)
    if ratio>=2:
        global_chunks=math.ceil(g/n)
        local=math.ceil((chunks-global_chunks)/ratio)
        if (global_chunks+local)*HKV>groups and HKV%groups:
            wave=groups//(HKV%groups)
            mixed=min((wave-global_chunks%wave)%wave,local)
            only=max(0,min((local-mixed)*ratio,chunks-global_chunks-mixed*ratio))
            chunks=global_chunks+mixed+only
        else:chunks=global_chunks+local
    else:
        tail=(chunks*HKV)%groups
        if chunks*HKV>groups and 0<tail<groups//2-1 and math.ceil(tail/HKV)<=math.ceil(w/n):
            chunks-=math.ceil(tail/HKV)
    return min(groups,chunks*HKV)


def determine(traces,cores,truth):
    decisions={}
    for impl in ("post11","swa"):
        evidence=[]
        for v in range(3):
            pair={}
            for mask in ("window","window_sink"):
                c=next(c for c in CASES if c.impl==impl and c.mask==mask)
                tr=[r for r in traces if r["case"]==c.key and r["scope"]=="ready" and r["variant"]==v]
                hw=[r for r in cores if r["case"]==c.key and r["variant"]==v and r["role"]=="dkdv"]
                if not tr or not hw: continue
                dks=[next(x for x in r["tasks"] if x["category"]=="dkdv") for r in tr]
                ratios=[x["counters"]["aic_mac_ratio"] for x in dks if "aic_mac_ratio" in x["counters"]]
                if not ratios:continue
                record=truth[mask,v]
                audit=read(OUT/c.key/"validate-0-fresh.json")
                a=next(z for z in audit["checks"] if z["spec"]["seed"]==0 and z["spec"]["variant"]==v)
                active=tr[0].get("active_calls") or a.get("active",[])
                launch=[x["kernel"] for x in active if x["phase"]=="dkdv"]
                plain=impl=="post11" and len(launch)==1 and "tasklist" not in launch[0] and all(
                    x["name"].removesuffix("_mix_aic")==launch[0] for x in dks) and not any(
                    t["category"]=="reduce" for r in tr for t in r["tasks"])
                groups=hw[0]["groups"]
                largest=[x["us"]>=max(t["us"] for t in r["tasks"] if (t["stage"]=="backward" or t["category"] in ("dq","dkdv")) and t.get("task_type") not in ("MEMCPY_ASYNC","MEMCPY","EVENT_RECORD","EVENT_WAIT"))
                         for x,r in zip(dks,tr)]
                pair[mask]=dict(W=record["W"],G=record["G"],E=record["E"],density=record["density"],
                    weight=record["kv_nonempty_q_counts"][0],dkdv_us=summary([x["us"] for x in dks]),
                    us_per_E=summary([x["us"]/record["E"] for x in dks]),cube_mac=summary(ratios),
                    max_mean=summary([x["max_mean"] for x in hw]),largest=largest,plain=plain,launch=launch,
                    groups=groups,assigned=(swa_assignment(record["W"],record["G"],BLOCK,groups) if impl=="swa" else
                    min(groups,HKV*(L//BLOCK)) if plain else None),trace=tr[0]["trace"],trace_card=tr[0]["card"],
                    pmu=[x["file"] for x in hw],pmu_cards=sorted({str(x.get("card") or x["device"]) for x in hw}))
            evidence.append(pair)
        for which in (("A","B") if impl=="post11" else ("B",)):
            options=[]; decisions_by_w=[]
            for v,pair in enumerate(evidence):
                if len(pair)!=2:
                    decisions_by_w.append("missing");continue
                w,k=pair["window"],pair["window_sink"]
                if which=="A":
                    yes=all(x["plain"] for x in (w,k)) and k["weight"]>w["weight"] and all(
                        k[f]["median"]>w[f]["median"] for f in ("us_per_E","max_mean"))
                    score=k["max_mean"]["median"]-w["max_mean"]["median"]
                else:
                    biggest=[x for x in (w,k) if sum(x["largest"])>len(x["largest"])/2]
                    idle=any(x["assigned"] is not None and x["assigned"]<x["groups"] for x in (w,k))
                    yes=bool(biggest) and (idle or (k["density"]<w["density"] and k["cube_mac"]["median"]<w["cube_mac"]["median"]))
                    score=max((x["dkdv_us"]["median"] for x in biggest),default=0)
                decisions_by_w.append(bool(yes))
                if yes:options.append((score,v))
            v=max(options)[1] if options else None
            decisions[which+"-"+impl]=dict(state="已触发" if options else
                ("证据不足" if "missing" in decisions_by_w else "未触发"),variant=v,
                W=truth["window",v]["W"] if v is not None else None,per_variant=decisions_by_w,evidence=evidence)
    return decisions


def run_ablation(key,decision):
    impl=key.split("-")[1]
    variant=decision["variant"]
    rows=[]
    arms=[]
    for mask in ("window","window_sink"):
        c=next(c for c in CASES if c.impl==impl and c.mask==mask)
        for test in ("default","split" if key.startswith("A") else "n64"):
            root=P2/key/test
            extra=[]
            if test=="split":extra+=["--dispatch","bwd_dkdv"]
            if test=="n64":extra+=["--tile-n","64"]
            if impl=="swa":
                record=read(OUT/"swa-window-train"/"validate-0-fresh.json")
                audit=next(z for z in record["checks"] if z["spec"]["seed"]==0 and z["spec"]["variant"]==variant)
                mf=next(x["params"]["multibuffer"] for x in audit["launches"] if "dkdv" in x["kernel"])
                extra+=["--multibuffer",str(int(mf))]
            job(c,"validate",variant=variant,root=root,extra=extra)
            status=root/c.key/f"validate-0-fresh-v{variant}.status.json"
            if not passed(status):
                rows.append(dict(case=c.key,test=test,status="failed",path=str(status.relative_to(OUT))))
                continue
            arms.append((c,root,extra))
            rows.append(dict(case=c.key,test=test,path=str((root/c.key).relative_to(OUT)),variant=variant))
    for seed in range(3):
        for c,root,extra in (arms if seed!=1 else reversed(arms)):
            for scope in ("fresh","ready"):
                job(c,"bench",seed,scope,variant,root,extra)
    for c,root,extra in arms:
        for scope in ("fresh","ready"):
            job(c,"trace",scope=scope,variant=variant,root=root,extra=extra)
        job(c,"pmu",variant=variant,root=root,extra=extra)
    write(P2/key/"coverage.json",rows)


def supplement(traces,cores,truth):
    decisions=determine(traces,cores,truth)
    jobs=set()
    for key,rec in decisions.items():
        impl=key.split("-")[1]
        for v,pair in enumerate(rec["evidence"]):
            ambiguous=len(pair)!=2
            if len(pair)==2:
                win,sink=pair["window"],pair["window_sink"]
                fields=("us_per_E","max_mean") if key.startswith("A") else ("cube_mac",)
                def overlap(x,y):
                    return x["max"]>=y["min"] and y["max"]>=x["min"]
                if key.startswith("A"):
                    ambiguous=all(x["plain"] for x in (win,sink)) and any(overlap(win[f],sink[f]) for f in fields)
                else:
                    idle=any(x["assigned"] is not None and x["assigned"]<x["groups"] for x in (win,sink))
                    mixed=any(0<sum(x["largest"])<len(x["largest"]) for x in (win,sink))
                    ambiguous=mixed or (not idle and any(any(x["largest"]) for x in (win,sink)) and overlap(win["cube_mac"],sink["cube_mac"]))
            if ambiguous:jobs.add((impl,v))
    for impl,v in sorted(jobs):
        for mask in ("window","window_sink"):
            c=next(c for c in CASES if c.impl==impl and c.mask==mask)
            root=OUT/"paired_retest"
            if not passed(OUT/c.key/"validate-0-fresh.json"):continue
            job(c,"trace",scope="ready",variant=v,root=root,cache_root=OUT/"cache")
            cp=root/c.key/f"trace-0-ready-v{v}.json"
            if passed(cp):traces.extend(collect_export(trace,c,cp.with_suffix(".export_error.json"),"ready",cp,truth))
            job(c,"pmu",variant=v,root=root,cache_root=OUT/"cache",kernel_filter=(
                "triton_flex_attention_bwd_dkdv" if impl=="post11" else "_swa_bwd_dkdv_kernel"))
            folder=root/c.key/f"pmu-0-fresh-v{v}-pmu"
            if passed(root/c.key/f"pmu-0-fresh-v{v}.status.json"):
                cores.extend(dict(r,variant=v) for r in collect_export(pmu,c,folder.parent/f"pmu-{v}.export_error.json",folder))
    write(OUT/"paired_retest/coverage.json",[dict(impl=i,variant=v) for i,v in sorted(jobs)])
    return determine(traces,cores,truth)


if __name__=="__main__":
    traces,cores,walls=collect()
    truth={(r["mask"],r["variant"]):r for r in read(OUT/"truth/index.json")}
    decisions=supplement(traces,cores,truth)
    write(P2/"decisions.json",decisions)
    for key in ("A-post11","B-swa","B-post11"):
        if decisions[key]["state"]=="已触发":
            run_ablation(key,decisions[key])
