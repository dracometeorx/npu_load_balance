"""Render only four-way, same-run, frequency-verified Stage 3 measurements."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/"results"
NAMES=("tasklist","rr","onchip","device")
MODES=("ready","fresh-schedule")
LABELS=("1024 causal","1024 window 256","1024 window 204","1024 window 170","1024 sink 256",
        "1024 sink 204","1024 sink 170","1024 text_image","4096 causal","4096 window 1024",
        "4096 text_image","4096 video")


def rows(name):
    path=RESULTS/name
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def paired(name,valid):
    groups=defaultdict(dict)
    for r in rows(name):
        if valid(r):
            k=(int(r["index"]),r["mode"],r["run"],r["card"])
            groups[k][r["impl"]]=r
    return [(i,m,run,c,p) for (i,m,run,c),p in sorted(groups.items()) if set(p)==set(NAMES)]


def row(*fields):
    return "| "+" | ".join(map(str,fields))+" |"


def tables():
    wall=[r for r in rows("stage3_wall_paired.csv") if r["valid"]=="True"]
    pipe=paired("stage3_pipe.csv",lambda r:r["valid_clock"]=="True")
    pmu=paired("stage3_pmu.csv",lambda r:int(r["mhz"])==1650)
    lines=["### 全矩阵健康卡配对结果","",
           f"同步墙钟、流水线、逐核 Occupancy 分别有 {len({(r['index'],r['mode']) for r in wall})}/24、"
           f"{len({(i,m) for i,m,*_ in pipe})}/24、{len({(i,m) for i,m,*_ in pmu})}/24 个用例口径获得合格的四实现配对。"
           "每行四个实现同卡同轮；不同指标分别采集，表中给出各自物理卡号。","","#### 端到端墙钟","",
           "单位为 µs。两列增量分别为 Stage 1 相对 Tasklist、完整版相对 Stage 1 的缩时百分比。负值表示变慢。","",
           row("用例","口径","卡","Tasklist","RR","Stage 1","Stage 1+2","片上累加","设备调度及拆分"),
           row("---","---","---:","---:","---:","---:","---:","---:","---:")]
    for r in sorted(wall,key=lambda r:(int(r["index"]),MODES.index(r["mode"]))):
        lines.append(row(LABELS[int(r["index"])],r["mode"],r["card"],*(f'{float(r[k]):.1f}' for k in NAMES),
                         f'{float(r["onchip_gain_pct"]):+.1f}%',f'{float(r["schedule_gain_pct"]):+.1f}%'))
    lines+=["","#### 首次调度与设备规划核","","所有主机计时取 3 轮中位数。设备核时长来自独立的流水线采集。","",
            row("用例","墙钟卡","Tasklist 提交/同步 µs","完整版提交/同步 µs","设备核卡","设备核 µs"),
            row("---","---:","---:","---:","---:","---:")]
    plans=defaultdict(lambda:defaultdict(dict))
    for r in rows("stage3_schedule_trials.csv"):
        if int(r["valid_samples"])>0:
            plans[(int(r["index"]),r["run"],r["card"])][r["impl"]][int(r["trial"])]=r
    kernel={int(r["index"]):r for r in rows("stage3_planner_kernel.csv") if r.get("valid_clock")=="True" and r.get("mode")=="fresh-schedule"}
    for (i,run,card),impl in sorted(plans.items()):
        if any(set(impl[name])!={0,1,2} for name in ("tasklist","device")):
            continue
        values=[]
        for name in ("tasklist","device"):
            values.append(" / ".join(f'{median(float(r[k]) for r in impl[name].values()):.1f}' for k in ("submit_us","wall_us")))
        k=kernel.get(i,{})
        lines.append(row(LABELS[i],card,*values,k.get("card","—"),k.get("task_us","—")))
    lines+=["","#### dK/dV 流水线与逐核时长","",
            "每个单元依次为 Fixpipe 比例、MAC 比例、28 核 Cube 执行时长 max/mean。流水线和 Occupancy 各自在表列卡号上完成四实现配对。破折号表示缺少合格样本。","",
            row("用例","口径","流水线卡","逐核卡","Tasklist","RR","Stage 1","Stage 1+2"),
            row("---","---","---:","---:","---:","---:","---:","---:")]
    pipe_by={(i,m):(card,p) for i,m,_,card,p in pipe}
    pmu_by={(i,m):(card,p) for i,m,_,card,p in pmu}
    for i,m in sorted(pipe_by.keys()|pmu_by.keys(),key=lambda k:(k[0],MODES.index(k[1]))):
        pc,p=pipe_by.get((i,m),("—",{}))
        oc,o=pmu_by.get((i,m),("—",{}))
        values=[]
        for n in NAMES:
            ratios=[f'{float(p[n][k]):.3f}' if n in p else "—" for k in ("aic_fixpipe_ratio","aic_mac_ratio")]
            values.append(" / ".join([*ratios,f'{float(o[n]["max_over_mean"]):.3f}' if n in o else "—"]))
        lines.append(row(LABELS[i],m,pc,oc,*values))
    for file in sorted(RESULTS.glob("queue-attempts-*/attempts.json")):
        exit_file=file.parent/"exit"
        if not exit_file.exists() or exit_file.read_text().strip()!="0":
            continue
        data=json.loads(file.read_text())
        samples=data["rows"]
        if len(samples)!=36 or not all(all(r[k]["status"]==0 and r[k]["current_mhz"]==1650
                                          for k in ("before","after")) for r in samples):
            continue
        lines+=["","#### Stage 0 补充计时","",
                f"物理卡 {data['card']}，1650 MHz。表列 3 轮设备事件及同步墙钟中位数。"
                "每次成本按实际游标增量折算，包含终止领号。任务漏领或重领时，这组数据只描述队列尝试的成本。",
                "",row("任务数","chunk","事件 µs","同步墙钟 µs","事件 µs/领号","任务核算通过"),
                row("---:","---:","---:","---:","---:","---:")]
        for n in (256,1024):
            for c in (1,2,4):
                subset=[r for r in samples if r["n"]==n and r["chunk"]==c]
                event=[r for r in subset if r["method"]=="event"]
                times=[median(r["us"] for r in subset if r["method"]==method) for method in ("event","wall")]
                lines.append(row(n,c,*(f"{t:.2f}" for t in times),
                                 f'{median(r["us_per_executed_fetch"] for r in event):.3f}',
                                 str(sum(r["accounting_ok"] for r in subset))+"/6"))
        break
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=ROOT/"REPORT.md"
    src=p.read_text()
    start="<!-- paired-results-start -->"
    end="<!-- paired-results-end -->"
    section=start+"\n"+tables()+end+"\n\n"
    if start in src:
        a=src.index(start)
        b=src.index(end,a)+len(end)
        src=src[:a]+section+src[b:].lstrip("\n")
    else:
        at=src.index("## 环境及首次可用性快照")
        src=src[:at]+section+src[at:]
    p.write_text(src)
