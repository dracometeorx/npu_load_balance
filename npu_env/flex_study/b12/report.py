"""Render tables from this experiment's artifacts, preserving missing cells."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import statistics

from analyze import collect, read, mfu, pmu, trace
from cases import CASES, OUT, BLOCK, HQ, HKV, D, L, write

med=statistics.median


def fmt(x,places=3):
    return "—" if x is None else f"{x:.{places}f}"


def table(headers,rows):
    return ["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"]+[
        "| "+" | ".join(map(str,row))+" |" for row in rows]+[""]


def csv_out(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def report():
    traces,cores,walls=collect()
    truth={(r["mask"],r["variant"]):r for r in read(OUT/"truth/index.json")}
    lines=["# Ascend 950PR 短序列 attention 第一阶段","",
           "BF16，B=1，12 个 Q 头按连续三头共享 4 个 KV 头，L=1024，D=128。稀疏块和三个 attention 主核均以实际审计的 128×128 为准。有效 FLOPs 按单头可见位置 E 计算，前向、反向、训练分别取 4HDE、8HDE、12HDE。分母采用 28-Cube A5 的标称 BF16 峰值 378 TFLOPS。","",
           "## CPU 真值",""]
    lines[2:2]=[f"覆盖进度为 {len(walls)} / 210 个按 W、seed 和档位统计的墙钟分组；完整性以 coverage.json 和逐用例状态为准。",""]
    lines+=table(["mask","W","G","E","E_tile","E/E_tile","full / partial / empty","各 KV 块的 Q 块数"],
        [[r["mask"],r["W"],r["G"],r["E"],r["E_tile"],fmt(r["density"],4),
          " / ".join(str(r[k]) for k in ("full","partial","empty")),str(r["kv_nonempty_q_counts"])] for r in truth.values()])
    wallrows=[];byround=[];components=[];dispatch=[]
    for c in CASES:
        for scope in ("fresh","ready"):
            overall=[];effective=[]
            for seed in range(3):
                p=OUT/c.key/f"bench-{seed}-{scope}.json"
                if not p.is_file():continue
                x=read(p)
                if x.get("status")!="passed":continue
                assert len(x["samples"])==30
                ctr=Counter(r["variant"] for r in x["samples"])
                assert all(ctr[v]==30//len(c.variants) for v in c.variants)
                value=med(mfu(truth[c.mask,r["variant"]]["E"],12 if c.mode=="train" else 4,r["ms"]*1000) for r in x["samples"])
                effective.append(value)
                byround.append(dict(case=c.key,scope=scope,seed=seed,card=x["card"],mfu_pct=value,**x["summary"]))
                overall.append(x["summary"]["median"])
                for v in c.variants:
                    parts=[r for r in x["components"] if r["variant"]==v]
                    components.append(dict(case=c.key,scope=scope,variant=v,seed=seed,**{
                      k:med(r["parts_ms"][k] for r in parts) for k in parts[0]["parts_ms"]}))
            if len(overall)==3:wallrows.append(dict(case=c.key,scope=scope,w="all",ms=med(overall),mfu_pct=med(effective),rounds=len(overall)))
            for v in c.variants:
                rows=[r for r in walls if (r["case"],r["scope"],r["variant"])==(c.key,scope,v)]
                if len(rows)==3:wallrows.append(dict(case=c.key,scope=scope,w=truth[c.mask,v]["W"],ms=med(x["median_ms"] for x in rows),
                                             mfu_pct=med(x["mfu"] for x in rows),rounds=len(rows)))
        p=OUT/c.key/"validate-0-fresh.json"
        if p.is_file():
            result=read(p)
            for a in result.get("checks",[]):
                if a["spec"]["seed"]!=0:continue
                v=a["spec"]["variant"]
                names=[x["kernel"] for x in a.get("active",[])] or [x["kernel"] for x in a.get("launches",[]) if "kernel" in x]
                plan=a.get("plan",{})
                t=[x for x in traces if x["case"]==c.key and x["variant"]==v and x["scope"]=="ready"]
                recorded=sorted({y["name"] for x in t for y in x["tasks"] if y["category"] in ("fwd","dq","dkdv","reduce","mask_out")})
                dispatch.append(dict(case=c.key,variant=v,W=a["spec"]["W"],source_launch=" ".join(names),trace_names=" ".join(recorded),
                    q_tasklist=plan.get("use_q_task_list"),dkdv_tasklist=plan.get("use_dkdv_task_list"),
                    inherited=result.get("inherited_dispatch"),env=result.get("dispatch_env"),resolved=result.get("resolved_dispatch")))
    stats=OUT/"analysis"
    csv_out(stats/"rounds.csv",byround); csv_out(stats/"wall_by_W.csv",wallrows)
    csv_out(stats/"components.csv",components); csv_out(stats/"dispatch.csv",dispatch)
    for title,group in [("四类 mask 的训练",CASES[:10]),("causal 三路纯前向",CASES[10:13]),("text_image 定点诊断",[CASES[6],*CASES[13:]])]:
        lines+=["## "+title,"","单位 ms，每轮 30 个独立同步样本，表中取三个 seed 各自 p50 的中位数。按 W 的配对、每轮 p50/p95 和物理卡号见 analysis 目录。",""]
        rows=[]
        for c in group:
            matches=[x for x in wallrows if x["case"]==c.key and x["w"]=="all"]
            rows.append([c.mask,c.impl,*[fmt(next((x[k] for x in matches if x["scope"]==s),None)) for k in ("ms","mfu_pct") for s in ("fresh","ready")]])
        lines+=table(["mask","实现","fresh p50","ready p50","fresh MFU %","ready MFU %"],rows)
    lines+=["## 设备阶段与主核","",
        "设备阶段采用去重设备任务的时长之和。设备占空比取同一条 trace 内单步的设备活动并集除以该步同步墙钟，包含已记录的拷贝。墙钟 MFU 使用单独的无 profiler 样本。CPU 发射与设备时间重叠，分段诊断独立采集。",""]
    stage=[]
    batches=defaultdict(list)
    for r in traces:batches[r["case"],r["scope"],r["variant"]].append(r)
    for (case,scope,v),rr in batches.items():
        x=rr[0]
        def metric(k):
            vals=[r[k] for r in rr if r[k] is not None]
            return med(vals) if vals else None
        stage.append(dict(case=case,scope=scope,W=x["W"],variant=v,trace=x["trace"],
            F_us=med(r["kernel_us"]["fwd"] for r in rr),
            dQ_us=med(r["kernel_us"]["dq"] for r in rr) if x["kernel_us"]["dq"] else None,
            dKdV_us=med(r["kernel_us"]["dkdv"] for r in rr) if x["kernel_us"]["dkdv"] else None,
            **{k:metric(k) for k in ("main_fwd_mfu","complete_fwd_mfu","main_bwd_mfu","complete_bwd_mfu",
                                     "main_step_mfu","device_step_mfu","duty_pct")}))
    csv_out(stats/"stage_mfu.csv",stage)
    lines+=table(["实现与 mask","W","单步","F / dQ / dK dV µs","前向 MFU 主核 / 完整 %","反向 MFU 主核 / 完整 %","占空比 %"],
                 [[r["case"],r["W"],r["scope"]," / ".join(fmt(r[k],1) for k in ("F_us","dQ_us","dKdV_us")),
                   " / ".join(fmt(r[k],2) for k in ("main_fwd_mfu","complete_fwd_mfu")),
                   " / ".join(fmt(r[k],2) for k in ("main_bwd_mfu","complete_bwd_mfu")),fmt(r["duty_pct"],2)] for r in stage])
    coretab=[]
    for x in cores:
        if x["role"] not in ("fwd","dq","dkdv"):continue
        coretab.append({k:x[k] for k in ("case","variant","kernel","task_us","device","groups","max_mean","cv","file")})
    csv_out(stats/"core_balance.csv",coretab)
    lines+=["## 计时边界与证据","",
        "fresh 包含各实现需要的 CPU 元数据、H2D、构建、转换或分页，再执行公开前向及训练用例的反向。ready 使用当前变体的 BlockMask、SWA 原生布局与 W/G 模板，或 Flash 页表、分页 K/V 和 prepare_metadata。Mojo 预热同一对象的计划。post11 内部 mask_out 和 Flash 公开调用内的 1024×3072 辅助 mask 在两档均计入。纯前向使用关闭梯度的独立进程。","",
        "逐样本墙钟、模板命中和编译热身在各用例的 bench JSON。每轮统计见 [rounds.csv](analysis/rounds.csv)，按 W 的墙钟及有效 MFU 见 [wall_by_W.csv](analysis/wall_by_W.csv)，分段见 [components.csv](analysis/components.csv)。实际发射、调用点与设备名称见 [dispatch.csv](analysis/dispatch.csv) 及对应验证 JSON。每核时长、流水线比例与设备活动明细见 [pmu.json](analysis/pmu.json) 和 [trace.json](analysis/trace.json)。",""]
    from interpret import interpret
    lines+=interpret()
    (OUT/"REPORT.md").write_text("\n".join(lines))


if __name__=="__main__":report()
