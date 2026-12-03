"""Join synchronized walls, actual device activities and independent per-core PMU."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
from pathlib import Path
import statistics
import sys
import traceback

from cases import CASES, OUT, ROOT, D, HQ, write
sys.path.append(str(ROOT/"npu_env/flex_study"))
from analyze_profiles import decode_records

PEAK=378e12


def read(p):
    return json.loads(p.read_text())


def phase(name):
    n=name.lower()
    if "reduce" in n and ("dkdv" in n or "partial" in n): return "reduce"
    if "dkdv" in n and ("kernel" in n or "triton_flex_attention_bwd_dkdv" in n): return "dkdv"
    if "bwd_dq" in n or "backward_dq_kernel" in n: return "dq"
    if any(k in n for k in ("flex_attention_kernel","flex_attention_fwd_mask_out","swa_fwd_kernel","paged_prefill_kernel")): return "fwd"
    if "mask_compact" in n or "mask_out" in n: return "mask_out"
    if "preprocess" in n: return "preprocess"
    if "mask" in n: return "mask/build"
    if any(k in n for k in ("copy","memcpy","cast","transdata","transpose")): return "copy/layout"
    if any(k in n for k in ("zero","memset","fill")): return "zero/fill"
    return "other"


def nanos(v):
    return int(Decimal(str(v))*1000)


def union(intervals):
    total,end=0,0
    for a,b in sorted(intervals):
        total+=max(0,b-max(end,a))
        end=max(end,b)
    return total


def mfu(e,coeff,us):
    return 100*coeff*HQ*D*e/(PEAK*us*1e-6) if us else None


def trace(case,scope,casefile,truth,*,host_steps=False):
    from bisect import bisect_right
    parent=casefile.parent
    data=read(casefile)
    exports=list((parent/(casefile.stem+"-trace")).rglob("trace_view.json"))
    assert len(exports)==1,exports
    timeline=read(exports[0])
    ids={x["args"]["name"]:x["pid"] for x in timeline if x.get("name")=="process_name"}
    tasks=[x for x in timeline if x["pid"]==ids["Ascend Hardware"] and x["ph"]=="X" and x.get("args",{}).get("Task Type")!="PLACE_HOLDER_SQE"]
    spans=[x for x in timeline if x["pid"]==ids["Python"] and x["ph"]=="X"]
    cpu_times={(x["cat"],x["id"]):nanos(x["ts"]) for x in timeline if x["ph"]=="s" and x.get("cat") in ("async_npu","HostToDevice")}
    links=defaultdict(dict)
    for x in timeline:
        cat=x.get("cat")
        if x["ph"]=="f" and (cat,x.get("id")) in cpu_times:
            links[x["tid"],nanos(x["ts"])][cat]=cpu_times[cat,x["id"]]
    csvpath=exports[0].with_name("kernel_details.csv")
    with csvpath.open() as f:
        details={(int(row["Stream ID"]),int(row["Task ID"]),nanos(row["Start Time(us)"].strip())):row for row in csv.DictReader(f)}
    out=[]
    for step in data["traced_steps"]:
        v=step["variant"]
        labels=[x for x in spans if x["name"]==f"step_{scope}_v{v}"]
        labels.sort(key=lambda x:nanos(x["ts"]))
        label=labels[step.get("repeat",0)]
        lo=nanos(label["ts"]); hi=lo+nanos(label["dur"])
        stages=[x for x in spans if x["name"] in ("cpu_metadata","h2d","external_build_layout","forward","backward") and lo<=nanos(x["ts"])<hi]
        stages=sorted((nanos(x["ts"]),nanos(x["ts"])+nanos(x["dur"]),x["name"]) for x in stages)
        rows=[]; seen=set()
        for x in tasks:
            a=nanos(x["ts"]); b=a+nanos(x["dur"])
            origins=links[x["tid"],a]
            if host_steps:
                # Some captures have a host/device clock offset larger than
                # the gap between steps. Use actual CPU launch flows for membership.
                assert origins, ("missing host launch",x["name"],a)
                origin=origins.get("async_npu",origins.get("HostToDevice"))
                if not lo<=origin<hi: continue
            elif a<lo or a>=hi:
                continue
            key=(x["tid"],int(x["args"]["Task Id"]),a)
            if key in seen: continue
            seen.add(key)
            row=details.get(key,{})
            category=phase(x["name"])
            tag,via=None,None
            for origin in ("async_npu","HostToDevice"):
                if origin not in origins: continue
                tag=next((label for left,right,label in stages if left<=origins[origin]<=right),None)
                if tag is not None:
                    via=origin
                    break
            rows.append(dict(name=x["name"],category=category,stage=tag,via=via,
                             start_ns=a-lo,end_ns=(b if host_steps else min(hi,b))-lo,us=float(x["dur"]),
                             task_id=key[1],stream=key[0],block_num=row.get("Block Num"),mix_block_num=row.get("Mix Block Num"),task_type=x.get("args",{}).get("Task Type"),counters={k:float(val) for k,val in row.items()
                                  if k.endswith("_ratio") and val not in ("","N/A")}))
        # Missing links can occur for runtime copies. Bound them using in-stream
        # submission order only when the neighboring stages agree.
        for stream in {x["stream"] for x in rows}:
            seq=sorted([x for x in rows if x["stream"]==stream],key=lambda x:x["start_ns"])
            for i,x in enumerate(seq):
                if x["stage"]: continue
                left=next((z["stage"] for z in reversed(seq[:i]) if z["stage"]),None)
                right=next((z["stage"] for z in seq[i+1:] if z["stage"]),None)
                if left==right or not (left and right):
                    x["stage"]=left or right
                    x["via"]="stream_order"
        main={k:[x for x in rows if x["category"]==k] for k in ("fwd","dq","dkdv")}
        assert len(main["fwd"])==1 and len(main["dq"])==len(main["dkdv"])==int(case.mode=="train"),{k:[x["name"] for x in r] for k,r in main.items()}
        # Synchronization at step boundaries makes total device work exact;
        # preserve genuinely ambiguous phase attribution for explicit inspection.
        times=Counter()
        for x in rows:
            times[x["stage"] or "unattributed"]+=x["us"]
        wall=step["ms"]*1000
        e=truth[case.mask,v]["E"]
        fw=main["fwd"][0]["us"]
        bw=sum(x["us"] for k in ("dq","dkdv") for x in main[k])
        total=sum(times.values())
        if host_steps:
            # Device offsets start at the first device event in the same launch
            # group. CPU overlap cannot be inferred across the two clocks.
            assert not times["unattributed"], "missing stage for host-linked device activity"
            base=min(x["start_ns"] for x in rows)
            for x in rows:
                x["start_ns"]-=base
                x["end_ns"]-=base
        entry=dict(case=case.key,scope=scope,variant=v,repeat=step.get("repeat",0),W=step["W"],card=data["card"],E=e,
                   density=truth[case.mask,v]["density"],trace=str(exports[0].relative_to(OUT)),step_wall_us=wall,
                   device_union_us=union([(x["start_ns"],x["end_ns"]) for x in rows])/1000,
                   stage_device_us=dict(times),kernel_us={k:(r[0]["us"] if r else None) for k,r in main.items()},
                   device_work_us=total,main_fwd_mfu=mfu(e,4,fw),main_bwd_mfu=mfu(e,8,bw),
                   main_step_mfu=mfu(e,12 if bw else 4,fw+bw),device_step_mfu=mfu(e,12 if bw else 4,total),
                   complete_fwd_mfu=mfu(e,4,total-times["backward"]) if not times["unattributed"] else None,
                   complete_bwd_mfu=mfu(e,8,times["backward"]) if not times["unattributed"] else None,
                   tasks=rows)
        if host_steps:
            entry["device_timing_origin"]="first device event assigned by host launch flow"
        intervals=sorted((x["start_ns"],x["end_ns"]) for x in rows)
        cursor=0; gaps=[]
        for start,end in intervals+[(hi-lo,hi-lo)]:
            if start>cursor: gaps.append((cursor,start))
            cursor=max(cursor,end)
        host=[(nanos(x["ts"])-lo,nanos(x["ts"])+nanos(x["dur"])-lo,x["name"])
              for x in timeline if x["pid"] in (ids["Python"],ids.get("CANN")) and x["ph"]=="X"
              and lo<=nanos(x["ts"])<hi and not x["name"].startswith("step_")]
        gaps_with_host=[]
        for a,b in ([] if host_steps else sorted(gaps,key=lambda ab:ab[1]-ab[0],reverse=True)[:5]):
            overlap=Counter()
            for first,last,name in host:
                duration=min(b,last)-max(a,first)
                if duration>0:overlap[name]=max(overlap[name],duration/1000)
            gaps_with_host.append(dict(start_us=a/1000,duration_us=(b-a)/1000,
                concurrent_cpu_max_overlap_us=overlap.most_common(8)))
        entry["largest_device_gaps"]=gaps_with_host
        entry["sync_events"]=[dict(name=name,start_us=a/1000,duration_us=(b-a)/1000) for a,b,name in host if "synchroniz" in name.lower()]
        entry["active_calls"]=next((a.get("active",[]) for a in data.get("trace_dispatch",[]) if a["spec"]["variant"]==v),[])
        entry["duty_pct"]=100*entry["device_union_us"]/wall
        out.append(entry)
    return out


def pmu(case,folder):
    out=[]
    application=folder.with_name(folder.name.removesuffix("-pmu")+".json")
    card=read(application).get("card") if application.is_file() else None
    for p in sorted(folder.rglob("visualize_data.bin")):
        for rec in decode_records(p):
            x=rec["data"]
            if "mix_block_detail" not in x: continue
            r=x["mix_block_detail"]
            if not r["row"]: continue
            cores=[dict(zip(("id","cube_us","vec0_us","vec1_us"),map(float,v["value"]))) for v in r["row"]]
            assert len(cores)==int(x["block_dim"])
            vals=[v["cube_us"] for v in cores]
            mean=statistics.mean(vals)
            out.append(dict(kernel=x["name"],role=phase(x["name"]),case=case.key,task_us=x["duration"],
                            device=x["device_id"],card=card,frequency=x["cur_freq"],cores=cores,groups=len(cores),
                            max_mean=max(vals)/mean,cv=statistics.pstdev(vals)/mean,
                            file=str(p.relative_to(OUT))))
    return out


def collect_export(parser,case,path,*args):
    try:
        return parser(case,*args)
    except (OSError,KeyError,ValueError,TypeError,IndexError,AssertionError,StopIteration):
        write(path,dict(status="failed_export",case=case.key,traceback=traceback.format_exc()))
        return []


def collect():
    truth={(x["mask"],x["variant"]):x for x in read(OUT/"truth/index.json")}
    traces=[]; cores=[]; walls=[]; coverage=[]
    for c in CASES:
        d=OUT/c.key
        check=d/"validate-0-fresh.json"
        record=read(check) if check.is_file() else {}
        for seed in range(3):
            for v in c.variants:
                found=next((x for x in record.get("checks",[]) if x["spec"]["seed"]==seed and x["spec"]["variant"]==v),None)
                coverage.append(dict(case=c.key,action="correctness",seed=seed,variant=v,
                    status="passed" if found else record.get("status","pending"),checks=found["max_abs"] if found else {},
                    path=str(check.relative_to(OUT))))
                if seed==0 and found:
                    coverage.append(dict(case=c.key,action="launch_audit",variant=v,status="passed",
                        launches=found.get("active") or [x for x in found.get("launches",[]) if x.get("kernel")],
                        path=str(check.relative_to(OUT))))
        for scope in ("fresh","ready"):
            for a in ("trace","bench"):
                for s in range(3 if a=="bench" else 1):
                    p=d/f"{a}-{s}-{scope}.json"
                    state=read(p).get("status") if p.exists() else "pending"
                    coverage.append(dict(case=c.key,scope=scope,action=a,seed=s,status=state))
                    if state!="passed":continue
                    if a=="trace":
                        captured=collect_export(trace,c,d/f"{a}-{s}-{scope}.export_error.json",scope,p,truth)
                        if not captured: coverage[-1]["status"]="failed_export"
                        traces.extend(captured)
                        continue
                    result=read(p)
                    for v in c.variants:
                        ms=result["by_variant"][str(v)]["median"]
                        walls.append(dict(case=c.key,scope=scope,variant=v,W=truth[c.mask,v]["W"],seed=s,
                                          card=result["card"],median_ms=ms,p95_ms=result["by_variant"][str(v)]["p95"],
                                          mfu=mfu(truth[c.mask,v]["E"],12 if c.mode=="train" else 4,ms*1000)))
        for v in c.variants:
            folder=d/f"pmu-0-fresh-v{v}-pmu"
            s=d/f"pmu-0-fresh-v{v}.status.json"
            data=collect_export(pmu,c,d/f"pmu-{v}.export_error.json",folder) if s.exists() and read(s)["status"]=="passed" else []
            for extra in (OUT/"pmu_supplement").glob(f"*/{c.key}/pmu-0-fresh-v{v}-pmu"):
                if (extra.parent/f"pmu-0-fresh-v{v}.status.json").is_file() and read(extra.parent/f"pmu-0-fresh-v{v}.status.json")["status"]=="passed":
                    data.extend(collect_export(pmu,c,extra.parent/f"pmu-{v}.export_error.json",extra))
            for x in data: x["variant"]=v
            cores+=data
            coverage.append(dict(case=c.key,action="pmu",variant=v,roles=sorted({x["role"] for x in data})))
    write(OUT/"analysis/trace.json",traces)
    write(OUT/"analysis/pmu.json",cores)
    write(OUT/"analysis/wall.json",walls)
    write(OUT/"coverage.json",coverage)
    return traces,cores,walls


if __name__=="__main__":collect()
