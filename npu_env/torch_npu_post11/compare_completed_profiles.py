"""Join measured Mojo and post11 results without initializing an NPU."""
import csv
import json
from decimal import Decimal
from pathlib import Path
from statistics import mean, median

from compare_mfu import OLD, NEW, OUT, mojo, count, PEAK_TFLOPS

COMPLETION = NEW.parent / "completion"
NATIVE = OLD / "mojo-native-mask"
read = lambda path: json.loads(path.read_text())


def video_stages(kernel_csv):
    events = read(kernel_csv.with_name("trace_view.json"))
    starts = {e["id"]: e for e in events if e.get("cat") == "async_npu" and e["ph"] == "s"}
    hosts = {Decimal(e["ts"]): starts[e["id"]] for e in events if e.get("cat") == "async_npu" and e["ph"] == "f"}
    def spans(name):
        return sorted((e for e in events if e.get("cat") == "cpu_op" and e.get("name") == name), key=lambda e: Decimal(e["ts"]))
    scope = []
    for i, (mask, train, back) in enumerate(zip(spans("dynamic_mask_build"), spans("attention_training_step"), spans("CompiledFunctionBackward"))):
        for phase, event, lo, hi in [
            ("mask_build", mask, Decimal(mask["ts"]), Decimal(mask["ts"])+Decimal(str(mask["dur"]))),
            ("forward", train, Decimal(train["ts"]), Decimal(back["ts"])),
            ("backward", back, Decimal(back["ts"]), Decimal(train["ts"])+Decimal(str(train["dur"]))),
        ]:
            scope.append((i, phase, event["tid"], lo, hi))
    assert len(scope) == 9
    stage = {k:[0.]*3 for k in ("mask_build","forward","backward")}
    with kernel_csv.open() as f:
        for row in csv.DictReader(f):
            h = hosts[Decimal(row["Start Time(us)"].strip())]
            matches = [(i,k) for i,k,tid,lo,hi in scope if tid==h["tid"] and lo<=Decimal(h["ts"])<hi]
            assert len(matches)==1,(row["Name"],matches)
            i,k=matches[0]
            if "fwd_mask_out" in row["Name"]: assert k=="forward"
            if "bwd_dq_mask_out" in row["Name"] or "bwd_dkdv_mask_out" in row["Name"]: assert k=="backward"
            stage[k][i]+=float(row["Duration(us)"])
    return stage


def compare():
    completed = read(COMPLETION/"analysis.json")
    assert len(completed["latency"]) == 30 and all(r["status"]=="passed" for r in completed["records"])
    unified = read(OUT/"comparison.json")["results"]
    video = next(r["profile"] for r in completed["records"] if r["stage"]=="profile")
    vk = COMPLETION / video["kernel_csv"]
    vstages = video_stages(vk)
    assert abs(sum(mean(x) for x in vstages.values()) - video["total_device_mean_us"]) < 1e-6
    unified += [dict(mojo("video"),mask="video"),dict(mask="video",backend="post11_inductor",stage_us=vstages,
                main_us={k:[float(row["Duration(us)"]) for row in rows] for k,rows in video["main_raw_rows"].items()})]
    lines = ["# Mojo 与 post11 Inductor 的完整对比", "",
             "Mojo 使用 hw/950-perf 和 torch-npu post8，Inductor 使用 post11 mask_out。两者均为 CANN 9.1.0、BF16、B=1、Hq/Hkv=16/8、D=128，主矩阵三个 attention 核均为 128×128。以下为已有独立采集的数据，物理卡、温度和采集时刻有差别，时钟未锁定。", "",
             "## 4096 tokens 的设备时间与有效 MFU", "",
             "每格为设备时间 μs / 有效 MFU。时间为三个动态变体的平均值；MFU 为总有效 FLOPs / 总设备时间 / 378 TFLOPS。前向系数 4HDE、反向 8HDE，E 为每头允许的 token 对数。Mojo 使用通用 builder。完整前向包括外部 mask 构建和内部辅助任务；完整反向包括归约、转换等辅助任务。video 依 torch_to_npu 关联将设备任务分配给主机调用，将反向起点设为 CompiledFunctionBackward 入口。", "",
             "| mask | 实现 | 前向主核 | 反向主核 | 完整前向 | 完整反向 | dQ / dK-dV 主核 μs |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for rec in unified:
        mask=rec["mask"]; main=rec["main_us"]; stage=rec["stage_us"]
        base=16*128*mean(count(mask,4096,i)["useful_pairs_per_head"] for i in range(3))
        times=[mean(main["forward"]),mean(main["dq"])+mean(main["dkdv"]),mean(stage["mask_build"])+mean(stage["forward"]),mean(stage["backward"])]
        cells=[f"{t:.1f} / {100*factor*base/(1e6*PEAK_TFLOPS*t):.2f}%" for t,factor in zip(times,(4,8,4,8))]
        lines.append(f"| {mask} | {rec['backend']} | "+" | ".join(cells)+f" | {mean(main['dq']):.1f} / {mean(main['dkdv']):.1f} |")
    lines+=["","## CPU 准备与 H2D 计入的训练时延和 MFU","",
            "每步重建 mask，包含调度、前向、反向和最终同步。时延为三轮中位数的中位数；有效训练 MFU 用 12HDE，逐轮取所有样本总 FLOPs / 总墙钟时间，再取三轮中位数。专用 builder 仅单独采集了 mask trace，因此本表给出其实测端到端 MFU。","","| mask | 实现 | mask 构建墙钟 ms | 完整训练墙钟 ms | 完整训练有效 MFU |","|---|---|---:|---:|---:|"]
    for mask in ("text_image","window"):
        for kind,path in [("Mojo 通用", "generic"),("Mojo 专用","native"),("Inductor post11",None)]:
            mask_ms=[];wall=[];mfus=[]
            for seed in range(3):
                r=read((NATIVE if path else NEW)/f"{mask}-seed{seed}.json")
                tm=r["timing"][path] if path else r["timing"]
                samples=tm["full_e2e"]["samples_ms"] if path else tm["full_e2e_samples_ms"]
                mask_ms.append(tm["mask_only"]["summary"]["median"] if path else tm["components"]["block_mask_api_ms"]["median"])
                wall.append(median(samples))
                useful=sum(12*16*128*count(mask,4096,i)["useful_pairs_per_head"] for i in range(3))*len(samples)/3
                mfus.append(100*useful/(sum(samples)*1e9*PEAK_TFLOPS))
            lines.append(f"| {mask} | {kind} | {median(mask_ms):.3f} | {median(wall):.3f} | {median(mfus):.2f}% |")
    lines+=["","## 五种 mask、两档长度、三档复用次数","",
            "元数据已就绪，每次建一份 mask，连续 K 次完整前向与反向，除以 K。每格为 Mojo 通用 / Inductor post11，单位 ms/次。两边均为三个种子的中位数汇总。Mojo 使用原始性能矩阵，上一表使用后续 builder 配对实验，独立采样会有波动。","","| 长度 | mask | K=1 | K=4 | K=16 |","|---:|---|---:|---:|---:|"]
    latency={(r["length"],r["mask"],r["reuse"]):r for r in completed["latency"]}
    for length in (4096,16384):
        for mask in ("causal","window","text_image","cross","video"):
            cells=[]
            for k in (1,4,16):
                trials=[read(OLD/f"backend-mojo_action-bench_mask-{mask}_length-{length}_seed-{i}_mode-fresh_reuse-{k}.json") for i in range(3)]
                ind=latency[length,mask,k];assert len(ind["trials"])==3 and all(t["status"]=="passed" for t in trials)
                cells.append(f"{median(t['timing']['e2e_ms_per_attention']['median'] for t in trials):.3f} / {ind['median_ms']:.3f}")
            lines.append(f"| {length} | {mask} | "+" | ".join(cells)+" |")
    lines+=["","## 流水线与核间时长","",
            "4096 text/image，按前向、dQ、dK/dV 顺序，Cube MAC 活跃周期比例中位数为 Mojo 60.3%、75.5%、74.2%，post11 为 59.7%、77.7%、68.3%。同顺序 Vector 活跃周期比例为 Mojo 72.5%、43.0%、44.8%，post11 为 74.0%、37.0%、38.3%。各流水线可以重叠。", "",
            "相同 text/image 变体 0 的单次逐核采样中，28 个 Cube 核组的最长/平均时长依次为 Mojo 1.030、1.029、1.061，post11 为 1.109、1.107、1.139。post11 另外两组变体的 dK/dV 为 1.383、1.316，Mojo 缺少对应的逐核采样。该指标衡量时长分布，单独量化调度收益需要同核实现的调度消融。", "",
            "专用 builder 的完整训练墙钟实测见上表；其单独 mask profile 中，text/image 和 window 的设备任务平均耗时分别为 569.7、565.7 μs。通用 builder 在同批对照中分别为 1375.0、924.6 μs。", "",
            "[Mojo 逐核采样](../../../flex_study/results/op-profile/CORE_PROFILES.md) · [post11 逐核数据](../performance/cores/core_profile_summary.json)。"]
    lines+=["","证据：[设备阶段与方法](REPORT.md) · [Mojo 三种 mask 的主核 trace](../../../flex_study/results/TRACE_RESULTS.md) · [Inductor 完整矩阵](../completion/REPORT.md) · [Mojo 专用 builder](../../../flex_study/results/mojo-native-mask/REPORT.md) · [post11 分段与逐核结果](../performance/REPORT.md)。"]
    (OUT/"FULL_COMPARISON.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    compare()
