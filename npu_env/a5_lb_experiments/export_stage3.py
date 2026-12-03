"""Export paired measurements. Unknown clocks and partial pairings stay explicit."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"
sys.path.insert(0,str(HERE.parent/"flex_study"))
from analyze_profiles import decode_records

NAMES = ("tasklist","rr","onchip","device")


def read(path):
    return json.loads(path.read_text())


def csv_out(name, rows):
    if not rows:
        return
    with (RESULTS/name).open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def complete(pattern):
    for p in sorted(RESULTS.glob(pattern)):
        exit_path=p.parent/"exit"
        if exit_path.is_file() and exit_path.read_text().strip()=="0":
            yield p.parent


def verified(row):
    if "observed_mhz" in row:
        return row["observed_mhz"]==[1650]
    return all(row[k]["status"]==0 and row[k]["current_mhz"]==1650 for k in ("before","after"))


def bench_data():
    times, plans, summary=[],[],[]
    for folder in complete("bench-*/case.json"):
        d=read(folder/"case.json")
        common=dict(index=d["index"],length=d["length"],mask=d["mask"],window=d["window"],
                    card=d["physical_card"],run=folder.name)
        for row in d["timings"]:
            times.append(dict(**common,impl=row["impl"],trial=row["trial"],mode=row["mode"],
                              valid_samples=row["accepted"],total=len(row["samples"]),median_us=row["median_us"]))
        for row in d["planning"]:
            ok=[s for s in row["samples"] if verified(s)]
            plans.append(dict(**common,impl=row["impl"],trial=row["trial"],valid_samples=len(ok),
                              submit_us=statistics.median(s["submit_us"] for s in ok) if ok else None,
                              wall_us=statistics.median(s["wall_us"] for s in ok) if ok else None))
        for mode in ("ready","fresh-schedule"):
            trial_rows=[r for r in d["timings"] if r["mode"]==mode]
            valid=all(r["accepted"]>0 for r in trial_rows) and len(trial_rows)==12
            m={k:statistics.median(r["median_us"] for r in trial_rows if r["impl"]==k) if valid else None
               for k in NAMES}
            summary.append(dict(**common,mode=mode,valid=valid,**m,
                                onchip_gain_pct=100*(1-m["onchip"]/m["tasklist"]) if valid else None,
                                schedule_gain_pct=100*(1-m["device"]/m["onchip"]) if valid else None,
                                total_gain_pct=100*(1-m["device"]/m["tasklist"]) if valid else None))
    csv_out("stage3_wall_trials.csv", times)
    csv_out("stage3_wall_paired.csv", summary)
    csv_out("stage3_schedule_trials.csv",plans)


def occupancy(folder):
    data=read(folder/"manifest.json")
    by_kernel=defaultdict(list)
    for label in data["calls"]:
        by_kernel[label["kernel"]].append(label)
    actual=defaultdict(list)
    for p in folder.rglob("visualize_data.bin"):
        for r in decode_records(p):
            info=r["data"]
            if not isinstance(info,dict) or not info.get("mix_block_detail",{}).get("row"):
                continue
            name=info["name"].removesuffix("_mix_aic")
            if name in by_kernel:
                actual[name].append((p,info))
    summaries,details=[],[]
    for name,labels in by_kernel.items():
        recs=actual[name]
        if len(recs)!=len(labels):
            raise ValueError(f"{name}: {len(recs)} hardware records for {len(labels)} launches")
        recs.sort(key=lambda item:int(item[0].parent.name) if item[0].parent.name.isdigit() else 0)
        if len(recs)>1 and len({p.parent.name for p,_ in recs})!=len(recs):
            raise ValueError(f"{name}: ambiguous invocation order")
        for l,(p,info) in zip(labels,recs):
            fields=info["mix_block_detail"]
            if fields["head_name"]!=["Block ID","Cube0 Duration (μs)","Vector0 Duration (μs)","Vector1 Duration (μs)"]:
                raise ValueError(fields["head_name"])
            if int(info["block_dim"])!=28:
                raise ValueError(info["block_dim"])
            common=dict(index=l["index"],mode=l["mode"],impl=l["impl"],card=data["physical_card"],
                        reported_device=info["device_id"],mhz=int(info["cur_freq"]),run=folder.name,
                        kernel=info["name"],source=str(p.relative_to(RESULTS)))
            cores=[tuple(map(float,v["value"])) for v in fields["row"]]
            assert sorted(c[0] for c in cores)==list(range(28))
            cube=[c[1] for c in cores]
            summaries.append(dict(**common,task_us=float(info["duration"]),cube_max_us=max(cube),
                                  cube_mean_us=statistics.mean(cube),max_over_mean=max(cube)/statistics.mean(cube)))
            details.extend(dict(**common,block_id=int(b),cube_us=c,vector0_us=v0,vector1_us=v1) for b,c,v0,v1 in cores)
    return summaries,details


def pipeline(folder):
    m=read(folder/"manifest.json")
    files=list(folder.rglob("kernel_details.csv"))
    if not files: raise ValueError("missing kernel_details.csv")
    allrows=[]
    for f in files:
        with f.open() as stream:
            allrows.extend(csv.DictReader(stream))
    kernels={x["kernel"] for x in m["calls"]}
    actual=sorted([r for r in allrows if r["Name"].removesuffix("_mix_aic") in kernels],key=lambda r:float(r["Start Time(us)"]))
    if len(actual)!=len(m["calls"]):
        raise ValueError(f"{len(actual)} device kernels for {len(m['calls'])} recorded launches")
    rows=[]
    for label,step,r in zip(m["calls"],m["steps"],actual):
        assert r["Name"].removesuffix("_mix_aic")==label["kernel"]
        rows.append(dict(index=label["index"],mode=label["mode"],impl=label["impl"],
                         card=m["physical_card"],reported_device=r["Device_id"],run=folder.name,
                         kernel=r["Name"],mhz_before=step["before"]["current_mhz"],
                         mhz_after=step["after"]["current_mhz"],valid_clock=verified(step),
                         task_us=float(r["Duration(us)"]),aic_mac_ratio=float(r["aic_mac_ratio"]),
                         aic_fixpipe_ratio=float(r["aic_fixpipe_ratio"])))
    actual_plan=sorted((r for r in allrows if r["Name"].startswith("build_plan")),
                       key=lambda r:float(r["Start Time(us)"]))
    plan_labels=m.get("planners")
    if plan_labels is not None and len(actual_plan)!=len(plan_labels):
        raise ValueError("planner launch count disagrees with trace")
    sched=[]
    for i,r in enumerate(actual_plan):
        label=plan_labels[i] if plan_labels is not None else {}
        step=next((s for s in m["steps"] if (s["mode"],s["impl"])==(label.get("mode"),label.get("impl"))),None)
        sched.append(dict(index=m["index"],run=folder.name,card=m["physical_card"],kernel=r["Name"],
                          task_us=float(r["Duration(us)"]),blocks=r["Block Num"],mode=label.get("mode"),
                          impl=label.get("impl"),valid_clock=verified(step) if step else False))
    return rows,sched


def sync_evidence(folder):
    meta=read(folder/"manifest.json")
    rows=[]
    for file in folder.rglob("trace_view.json"):
        trace=read(file)
        if isinstance(trace,dict):
            trace=trace.get("traceEvents",[])
        for label in trace:
            name=label.get("name","")
            if not name.startswith("A5step/") or label.get("ph")!="X":
                continue
            _,index,mode,impl=name.split("/")
            start=float(label["ts"])
            stop=start+float(label["dur"])
            names=[e.get("name","").split("@")[-1] for e in trace
                   if e.get("ph")=="X" and e.get("tid")==label["tid"]
                   and str(e.get("name","")).startswith("AscendCL@")
                   and start<=float(e["ts"])<stop]
            rows.append(dict(index=index,mode=mode,impl=impl,card=meta["physical_card"],run=folder.name,
                             aclrtMemcpy=names.count("aclrtMemcpy"),
                             explicit_sync=sum("Synchronize" in n for n in names),
                             aclrtMemcpyAsync=names.count("aclrtMemcpyAsync")))
    return rows


def main():
    checks=[]
    for p in sorted(RESULTS.glob("validate-*/case.json")):
        d=read(p)
        for name in NAMES:
            for k,v in d.get("checks",{}).get(name,{}).items():
                checks.append(dict(index=d["index"],length=d["length"],mask=d["mask"],window=d["window"],
                                   impl=name,tensor=k,card=d["physical_card"],run=p.parent.name,**v))
    csv_out("stage3_accuracy.csv",checks)
    bench_data()
    occ,cores,pipe,sched,sync,errors=[],[],[],[],[],[]
    for action in ("occupancy","pipeline"):
        for folder in complete(action+"-*/manifest.json"):
            try:
                if action=="occupancy":
                    a,b=occupancy(folder); occ.extend(a); cores.extend(b)
                else:
                    a,b=pipeline(folder); pipe.extend(a); sched.extend(b)
                    sync.extend(sync_evidence(folder))
            except (ValueError,KeyError,AssertionError,TypeError) as exc:
                errors.append(dict(run=folder.name,error=repr(exc)))
    for name,rows in (("stage3_pmu.csv",occ),("stage3_cores.csv",cores),("stage3_pipe.csv",pipe),
                      ("stage3_planner_kernel.csv",sched),("stage3_sync.csv",sync)):
        csv_out(name,rows)
    (RESULTS/"stage3_export_errors.json").write_text(json.dumps(errors,indent=2)+"\n")
    print("accuracy tensors",len(checks),"occupancy",len(occ),"pipeline",len(pipe),"errors",errors)


if __name__=="__main__":
    main()
