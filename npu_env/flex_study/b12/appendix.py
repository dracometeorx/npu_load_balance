"""Separate fixed-W ablation appendix for completed or blocked measurements."""
import math
import re
import statistics
from analyze import read, trace, pmu, collect_export
from cases import OUT, CASES, L, BLOCK, write
from report import fmt, table, csv_out
from suite import passed


def fixed_trace(case,scope,casefile,truth):
    try:
        return trace(case,scope,casefile,truth)
    except AssertionError:
        return trace(case,scope,casefile,truth,host_steps=True)


def saved_trace(case,scope,path,truth):
    attempts=path.parent/"attempts"
    previous=sorted(attempts.glob(path.stem+"-*/"+path.name),reverse=True)
    for candidate in [path,*previous]:
        if passed(candidate):
            hardware=collect_export(fixed_trace,case,candidate.with_suffix(".export_error.json"),scope,candidate,truth)
            if hardware:
                return hardware
    return []


def visits(impl,truth,n):
    if impl=="post11":
        # Each KV subdivision consults its parent sparse block's same Q list.
        weights=truth["kv_nonempty_q_counts"]
        return [weights[k//BLOCK] for k in range(0,L,n)]
    counts=[]
    for start in range(0,L,n):
        limit=L if start<truth["G"] else min(L,start+n+truth["W"])
        counts.append(math.ceil(limit/BLOCK)-start//BLOCK)
    return counts


def appendix():
    base=OUT/"phase2"
    decisions=read(base/"decisions.json")
    truths={(r["mask"],r["variant"]):r for r in read(OUT/"truth/index.json")}
    lines=["# 第二阶段固定 W 配对实验",""]
    rows=[]; alltr=[]; allpmu=[]
    for name,rec in decisions.items():
        lines+=["## "+name,"",f'{rec["state"]}。选取的 W 为 {rec["W"] if rec["W"] is not None else "—"}。',""]
        evidence=[]
        for v,pair in enumerate(rec["evidence"]):
            for mask,x in pair.items():
                evidence.append([x["W"],mask,x["weight"],fmt(x["density"],4),fmt(x["dkdv_us"]["median"]),
                    fmt(1e6*x["us_per_E"]["median"],1),fmt(x["max_mean"]["median"]),fmt(x["cube_mac"]["median"]),
                    str(x["assigned"])+" / "+str(x["groups"]),f'{sum(x["largest"])} / {len(x["largest"])}',
                    str(x["trace_card"])+" / "+",".join(x["pmu_cards"])])
        lines+=table(["W","mask","KV0 权重","有效密度","dK/dV µs","dK/dV ps/E","Cube max/mean","Cube MAC","有 KV 工作 / 核组","反向最慢次数","trace / PMU 卡"],evidence)
        if rec["state"]!="已触发":continue
        coverage=base/name/"coverage.json"
        if not coverage.exists():
            lines+=["尚无固定 W 实验记录。",""]; continue
        for entry in read(coverage):
            path=OUT/entry["path"]
            if entry.get("status")=="failed":
                case_file=path.with_name(path.name.removesuffix(".status.json")+".json")
                validation=read(case_file)
                errors="\n".join(x["traceback"] for x in validation.get("errors",[]))
                overflow=re.search(r"ub overflow, requires (\d+) bits while (\d+) bits available",errors)
                reason="验证失败。"
                if overflow:
                    required,available=(int(n)/8192 for n in overflow.groups())
                    reason=f"编译阶段 UB 溢出，需要 {required:g} KiB，可用 {available:g} KiB。该配置未进入正式计时。"
                cmd=case_file.with_suffix(".command.sh").relative_to(base)
                lines+=[f'{entry["case"]} {entry["test"]} {reason} [验证记录]({case_file.relative_to(base)}) · [复现命令]({cmd})',""]
                continue
            c=next(x for x in CASES if x.key==entry["case"])
            v=entry["variant"]
            n=64 if entry["test"]=="n64" else 128
            counts=visits(c.impl,truths[c.mask,v],n)
            for scope in ("fresh","ready"):
                wall=[]
                for s in range(3):
                    p=path/f"bench-{s}-{scope}-v{v}.json"
                    if passed(p):wall.append(read(p)["summary"]["median"])
                tr=path/f"trace-0-{scope}-v{v}.json"
                hardware=saved_trace(c,scope,tr,truths)
                alltr.extend(hardware)
                branches=sorted({t["name"] for x in hardware for t in x["tasks"] if t["category"] in ("dkdv","reduce")})
                row=dict(experiment=name,case=c.key,arm=entry["test"],W=rec["W"],scope=scope,
                         dkdv_us=statistics.median(x["kernel_us"]["dkdv"] for x in hardware) if hardware else None,
                         backward_us=statistics.median(x["stage_device_us"].get("backward",0) for x in hardware) if hardware else None,
                         reduce_us=statistics.median(sum(t["us"] for t in x["tasks"] if t["category"]=="reduce") for x in hardware) if hardware else None,
                         wall_ms=statistics.median(wall) if wall else None,rounds=len(wall),
                         names=" ".join(branches),tile_n=n,visits_per_head=sum(counts),
                         covered_area_per_head=sum(counts)*BLOCK*n,sink_parent_area=sum(counts[:BLOCK//n])*BLOCK*n,
                         per_kv_subblock=counts,path=entry["path"])
                rows.append(row)
            pp=path/f"pmu-0-fresh-v{v}-pmu"
            if pp.is_dir():allpmu.extend(dict(x,experiment=name,arm=entry["test"]) for x in collect_export(pmu,c,pp.parent/f"pmu-{v}.export_error.json",pp))
        group=[x for x in rows if x["experiment"]==name]
        if group:
            lines+=table(["mask / 实现","配置","档","墙钟 ms","dK/dV µs","完整反向 µs","reduce µs","单头子块访问数","覆盖面积"],
                [[r["case"],r["arm"],r["scope"],fmt(r["wall_ms"]),fmt(r["dkdv_us"]),fmt(r["backward_us"]),
                  fmt(r["reduce_us"]),r["visits_per_head"],r["covered_area_per_head"]] for r in group])
            lines+=["访问数按实际 tile 和核内遍历边界从源码推导。SWA 逐 KV 子块计算可见 Q 的起止块，普通 post11 子块复用父 BlockMask 的 Q 列表。",""]
            pmu_rows=[]
            for case,arm in sorted({(r["case"],r["arm"]) for r in group}):
                launches=[r for r in allpmu if (r["experiment"],r["case"],r["arm"],r["role"])==(name,case,arm,"dkdv")]
                if launches:
                    pmu_rows.append([case,arm,", ".join(sorted({str(r["card"]) for r in launches})),
                        len(launches),", ".join(sorted({str(r["groups"]) for r in launches})),
                        fmt(statistics.median(r["max_mean"] for r in launches))])
            lines+=table(["用例","配置","PMU 物理卡","dK/dV 采样次数","每次采样核组数","Cube 核组时长 max/mean 中位数"],pmu_rows)
    diffs=[]
    for r in rows:
        if r["arm"]=="default":continue
        ref=next((x for x in rows if x["experiment"]==r["experiment"] and x["arm"]=="default" and
            x["case"]==r["case"] and x["scope"]==r["scope"]),None)
        if ref:
            d={k:r[k] for k in ("experiment","case","scope","W")}
            for k in ("dkdv_us","backward_us","reduce_us","wall_ms","covered_area_per_head","sink_parent_area"):
                d[k]=r[k]-ref[k] if r[k] is not None and ref[k] is not None else None
            diffs.append(d)
    if diffs:
        lines+=["## 配对差值","","差值取消融配置减去同一 W、同一口径下重测的默认配置。",""]
        lines+=table(["实验","用例","单步档","Δ dK/dV µs","Δ 完整反向 µs","Δ reduce µs","Δ 墙钟 ms","Δ 单头覆盖面积","Δ 首个稀疏块覆盖面积"],
            [[x["experiment"],x["case"],x["scope"],fmt(x["dkdv_us"]),fmt(x["backward_us"]),fmt(x["reduce_us"]),
              fmt(x["wall_ms"]),x["covered_area_per_head"],x["sink_parent_area"]] for x in diffs])
    lines+=["[逐步设备 trace 汇总](trace.json) · [逐核 PMU 样本及原文件路径](pmu.json)",""]
    csv_out(base/"paired_deltas.csv",diffs)
    csv_out(base/"fixed_W.csv",rows)
    write(base/"trace.json",alltr)
    write(base/"pmu.json",allpmu)
    (base/"APPENDIX.md").write_text("\n".join(lines))


if __name__=="__main__":appendix()
