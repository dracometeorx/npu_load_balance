"""Quantitative comparisons for the first-stage report."""
import statistics
from collections import defaultdict
from pathlib import Path

from cases import CASES, OUT
from analyze import read
from report import fmt,table,csv_out


def interpret():
    traces=read(OUT/"analysis/trace.json")
    cores=read(OUT/"analysis/pmu.json")
    truths={(x["mask"],x["variant"]):x for x in read(OUT/"truth/index.json")}
    med=statistics.median
    def stat(rows,key):
        return med([r[key] for r in rows]) if rows else None
    lines=["## window 与 window_sink 的配对归因","",
           "每组共用 W、seed 和输入。下表在 ready 训练中比较 dK/dV，时间按单头 E 归一化，单位 ps/可见位置。Cube MAC 是流水线活跃周期比例。核间长尾和活跃率描述同一段主核时间。",""]
    pipes=[]
    for r in traces:
        for t in r["tasks"]:
            if t["category"] in ("fwd","dq","dkdv","reduce"):
                pipes.append(dict(case=r["case"],scope=r["scope"],W=r["W"],variant=r["variant"],
                                  repeat=r["repeat"],card=r["card"],kernel=t["name"],phase=t["category"],
                                  us=t["us"],trace=r["trace"],**t["counters"]))
    csv_out(OUT/"analysis/pipelines.csv",pipes)
    comparison=[]
    for impl in ("post11","mojo","swa"):
        for v in range(3):
            cells=[]
            for mask in ("window","window_sink"):
                c=f"{impl}-{mask}-train"
                tr=[x for x in traces if x["case"]==c and x["variant"]==v and x["scope"]=="ready"]
                kernels=[next(t for t in x["tasks"] if t["category"]=="dkdv") for x in tr]
                pm=[x for x in cores if x["case"]==c and x["variant"]==v and x["role"]=="dkdv"]
                r=truths[mask,v]
                cells.append(dict(density=r["density"],us=stat(kernels,"us"),
                    ps_E=stat(kernels,"us")*1e6/r["E"] if kernels else None,tail=stat(pm,"max_mean"),
                    mac=stat([k["counters"] for k in kernels if "aic_mac_ratio" in k["counters"]],"aic_mac_ratio"),
                    weight=r["kv_nonempty_q_counts"][0]))
            def pair(key):return " → ".join(fmt(x[key],3) for x in cells)
            comparison.append([impl,truths["window",v]["W"],pair("density"),pair("us"),pair("ps_E"),pair("tail"),pair("mac")])
    lines+=table(["实现","W","E/E_tile","dK/dV µs","ps/E","Cube max/mean","Cube MAC"],comparison)
    lines+=["## 外部准备、辅助核和设备空档",""]
    details=[]; gaps=[]
    for c in CASES:
        for v in c.variants:
            rr=[x for x in traces if x["case"]==c.key and x["variant"]==v]
            if not rr: continue
            for scope in ("fresh","ready"):
                selected=[x for x in rr if x["scope"]==scope]
                if not selected:continue
                x=min(selected,key=lambda r:abs(r["step_wall_us"]-stat(selected,"step_wall_us")))
                aux=defaultdict(float)
                for task in x["tasks"]:
                    if task["category"] not in ("fwd","dq","dkdv"):aux[task["name"]]+=task["us"]
                bycost=sorted(aux,key=aux.get,reverse=True)
                first=x["largest_device_gaps"][0] if x["largest_device_gaps"] else {}
                details.append(dict(case=c.key,variant=v,W=x["W"],scope=scope,card=x["card"],step_us=x["step_wall_us"],
                    duty=x["duty_pct"],device_work_us=x["device_work_us"],auxiliary_us=sum(aux.values()),
                    top_aux=bycost[:3],top_aux_us=[aux[k] for k in bycost[:3]],
                    largest_gap_us=first.get("duration_us",0),cpu_during_gap=first.get("concurrent_cpu_max_overlap_us",[]),
                    sync_us=[e["duration_us"] for e in x["sync_events"]]))
                if v==0 and c.impl in ("post11","mojo","swa","flash") and c.mask in ("window_sink","causal") and (
                    scope=="fresh" or c.mode=="forward"):
                    gaps.append([c.key,scope,fmt(x["duty_pct"],1),fmt(sum(aux.values()),1),
                        fmt(first.get("duration_us"),1),", ".join(k for k,_ in first.get("concurrent_cpu_max_overlap_us",[])[:3])])
    csv_out(OUT/"analysis/auxiliary_and_gaps.csv",details)
    lines+=table(["代表用例","档","设备占空比 %","辅助设备工作 µs","最大设备空档 µs","同期 CPU 调用或区间"],gaps)
    lines+=["完整阶段 MFU 包含构建、mask_out、转换、清零和归约等实际设备工作。逐项设备时长和 CPU 关联保存在 [trace.json](analysis/trace.json)。最大空档列使用与该变体墙钟中位数最接近的单步 trace；同期 CPU 区间可能相互嵌套。",""]
    diag=[]
    for impl in ("mojo","generic","rr"):
        c=impl+"-text_image-train"
        p=OUT/c/"validate-0-fresh.json"
        if not p.is_file():continue
        for record in read(p).get("checks",[]):
            if "plan" not in record:continue
            s=record["spec"];plan=record["plan"]
            diag.append([impl,s["W"],plan["use_q_task_list"],plan["use_dkdv_task_list"]])
    lines+=["## text_image 实际调度",""]+table(["实现","W","Q tasklist","dK/dV tasklist"],diag)
    audit=[]
    for c in CASES:
        if c.impl!="post11":continue
        p=OUT/c.key/"trace-0-ready.json"
        if not p.is_file() or read(p).get("status")!="passed": continue
        result=read(p)
        for record in result.get("trace_dispatch",[]):
            spec=record["spec"]; v=spec["variant"]
            matches=[x for x in traces if x["case"]==c.key and x["scope"]=="ready" and x["variant"]==v]
            if not matches:continue
            called={x["kernel"] for x in record["active"] if x["phase"]=="dkdv"}
            device={t["name"] for r in matches for t in r["tasks"] if t["category"]=="dkdv"}
            reduce={t["name"] for r in matches for t in r["tasks"] if t["category"]=="reduce"}
            helper=sorted({t["name"] for r in matches for t in r["tasks"] if t["category"]=="mask_out"})
            plans=[p for p in result.get("tasklist_calls",[]) if p.get("spec",{}).get("variant")==v]
            branch="纯前向" if c.mode=="forward" else "普通" if called and all("tasklist" not in k for k in called) else "tasklist 拆分" if reduce else "tasklist 无拆分"
            audit.append(dict(case=c.key,W=spec["W"],env=result.get("dispatch_env"),resolved=result.get("resolved_dispatch"),
                dkdv=branch,actual_calls=sorted(called),device_dkdv=sorted(device),reduce=sorted(reduce),
                host_table_calls=len(plans),host_table_us=sum(p["host_api_us"] for p in plans),aux=helper,
                trace=matches[0]["trace"],record=str(p.relative_to(OUT))))
    csv_out(OUT/"analysis/post11_dispatch.csv",audit)
    lines+=["## post11 默认分派","","配置与实际 wrapper、运行时调用行号、参数及 trace 按变体关联。下表以 ready trace 对照实际调用点。",""]
    lines+=table(["用例","W","dK/dV 路径","设备 dK/dV","归约核","主机建表调用次数"],
        [[x["case"],x["W"],x["dkdv"],", ".join(x["device_dkdv"]) or "—",", ".join(x["reduce"]) or "0",x["host_table_calls"]] for x in audit])
    # Use per-trial medians for step comparisons and seed-zero trace medians
    # for attribution. Keep those sampling populations explicit.
    def wall(case,scope):
        trials=[read(p)["summary"]["median"] for p in (OUT/case).glob(f"bench-*-{scope}.json")
                if read(p).get("status")=="passed"]
        return med(trials) if len(trials)==3 else None
    def device_stat(case,scope,name,variant=None):
        rr=[x for x in traces if x["case"]==case and x["scope"]==scope and (variant is None or x["variant"]==variant)]
        return med(x[name] for x in rr) if rr else None
    def part(case,key):
        rr=[]
        for p in (OUT/case).glob("bench-*-fresh.json"):
            x=read(p)
            if x.get("status")=="passed":rr.append(med(r["parts_ms"][key] for r in x["components"]))
        return med(rr) if len(rr)==3 else None
    explanations=[]
    fwd=[("post11",wall("post11-causal-forward","ready")),("Mojo Flex",wall("mojo-causal-forward","ready")),
         ("Flash",wall("flash-causal-forward","ready"))]
    if all(x is not None for _,x in fwd):
        explanations.append("causal 纯前向的 ready 单次调用分别为 "+ "、".join(f"{n} {x:.3f} ms" for n,x in fwd)+"。")
    if all(wall(i+"-text_image-train","fresh") is not None for i in ("mojo","generic","rr")):
        diff=wall("generic-text_image-train","fresh")-wall("mojo-text_image-train","fresh")
        build=part("generic-text_image-train","build")-part("mojo-text_image-train","build")
        rr=wall("rr-text_image-train","ready")-wall("generic-text_image-train","ready")
        explanations.append(f"text_image 中，通用 builder 相对专用 builder 的 fresh 墙钟差值为 {diff:+.3f} ms，独立同步的构建分段差值为 {build:+.3f} ms。保留通用 builder 后，轮转相对默认调度的 ready 差值为 {rr:+.3f} ms。")
    for impl in ("post11","mojo","swa"):
        c=impl+"-window_sink-train"
        r=[x for x in traces if x["case"]==c and x["scope"]=="ready" and x["variant"]==0]
        if r:
            main=stat(r,"main_step_mfu");device=stat(r,"device_step_mfu");duty=stat(r,"duty_pct")
            ww=[x for x in read(OUT/"analysis/wall.json") if x["case"]==c and x["scope"]=="ready" and x["variant"]==0]
            if len(ww)==3:
                explanations.append(f"{impl} 的 window_sink（W=256）ready 训练有效 MFU，主核为 {main:.2f}%，计入全部设备任务后为 {device:.2f}%，单步墙钟为 {stat(ww,'mfu'):.2f}%。对应 trace 的设备占空比为 {duty:.1f}%。")
    templates=[]
    for mask in ("window","window_sink"):
        c=f"swa-{mask}-train"
        for scope in ("fresh","ready"):
            for seed in range(3):
                p=OUT/c/f"bench-{seed}-{scope}.json"
                if not p.is_file():continue
                res=read(p)
                if res.get("status")!="passed":continue
                for v in range(3):
                    rows=[r for r in res["samples"] if r["variant"]==v]
                    templates.append(dict(mask=mask,seed=seed,W=rows[0]["W"],G=rows[0]["G"],scope=scope,samples=len(rows),
                        fwd_hit=sum(r["forward_template_hit"] for r in rows),bwd_hit=sum(r["backward_template_hit"] for r in rows)))
    csv_out(OUT/"analysis/swa_template_hits.csv",templates)
    if len(templates)==36:
        for scope in ("fresh","ready"):
            tt=[x for x in templates if x["scope"]==scope]
            n=sum(x["samples"] for x in tt)
            explanations.append(f"SWA 两类 mask 的 {scope} 共 {n} 步，单槽模板前向命中 {sum(x['fwd_hit'] for x in tt)} 次，反向命中 {sum(x['bwd_hit'] for x in tt)} 次。")
    if explanations:lines+=["## 实测差值",""]+["- "+x for x in explanations]+[""]
    return lines
