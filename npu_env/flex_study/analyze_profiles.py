"""Export labeled hardware durations from MindStudio's visualization records.

Preserves the original .bin. The observed format is little-endian length/type/
0x5A5A framing with a four-byte-aligned JSON payload (zero to three NUL padding
bytes). Fail closed on other formats.
These are profiler block/core-group durations, not modeled sparse-block visits.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import struct


def decode_records(path):
    data = path.read_bytes()
    offset = 0
    records = []
    while offset < len(data):
        if len(data) - offset < 12:
            raise ValueError(f"Truncated profiler header at {offset}")
        size, tag, marker = struct.unpack_from("<QHH", data, offset)
        offset += 12
        if marker != 0x5A5A or size < 1 or size > len(data) - offset:
            raise ValueError(f"Unexpected profiler framing at {offset-12}")
        payload = data[offset:offset+size]
        json_bytes = payload.rstrip(b"\0")
        if size % 4 or len(payload) - len(json_bytes) > 3:
            raise ValueError("Unexpected JSON alignment padding")
        records.append({"tag": tag, "data": json.loads(json_bytes)})
        offset += size
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    summaries = []
    for path in sorted(args.directory.rglob("visualize_data.bin")):
        # The profiler creates intermediate files during collection. Only read
        # a completed launcher run whose application passed its reference check.
        status_path = next((parent/"status.json" for parent in path.parents
                            if (parent/"status.json").is_file()), None)
        if status_path is None or json.loads(status_path.read_text()).get("exit_code") != 0:
            continue
        case_path = status_path.parent/"case.json"
        if not case_path.exists() or json.loads(case_path.read_text()).get("status") != "passed":
            continue
        records = decode_records(path)
        (path.parent/"visualize_data.decoded.json").write_text(json.dumps(records,indent=2)+"\n")
        for record in records:
            info = record["data"]
            if not isinstance(info,dict) or "mix_block_detail" not in info:
                continue
            table = info["mix_block_detail"]
            if not table["row"]:
                # BasicInfo-only profiles legitimately have no per-core data.
                continue
            headers = table["head_name"]
            expected = ["Block ID", "Cube0 Duration (μs)", "Vector0 Duration (μs)", "Vector1 Duration (μs)"]
            if headers != expected:
                raise ValueError(f"Unexpected duration columns: {headers}")
            rows = [{"block_id":int(row["value"][0]), **dict(zip(
                ("cube_us","vector0_us","vector1_us"),map(float,row["value"][1:])))} for row in table["row"]]
            if len(rows) != int(info["block_dim"]) or len({r["block_id"] for r in rows}) != len(rows):
                raise ValueError("Duration rows do not match the reported block count")
            if any(not math.isfinite(r[key]) or r[key] <= 0
                   for r in rows for key in ("cube_us","vector0_us","vector1_us")):
                raise ValueError("Non-positive or non-finite hardware duration")
            with (path.parent/"core_durations.csv").open("w") as f:
                writer=csv.DictWriter(f,fieldnames=("block_id","cube_us","vector0_us","vector1_us"))
                writer.writeheader(); writer.writerows(rows)
            summary={"profile":str(path.relative_to(args.directory)), "kernel":info["name"],
                     "label":status_path.parent.name,"case":json.loads(case_path.read_text())["case"],
                     "device":info["device_id"],"frequency_mhz":info["cur_freq"],
                     "task_us":info["duration"],"block_dim":int(info["block_dim"]),
                     "source_headers":headers,"rows":rows}
            for key in ("cube_us","vector0_us","vector1_us"):
                values=[r[key] for r in rows]; mean=statistics.mean(values)
                summary[key]={"min":min(values),"mean":mean,"max":max(values),
                              "max_mean":max(values)/mean if mean else None,
                              "cv":statistics.pstdev(values)/mean if mean else None}
            summaries.append(summary)
            if args.plots:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
                for key,label in (("cube_us","Cube"),("vector0_us","Vector 0"),("vector1_us","Vector 1")):
                    ax.plot([r["block_id"] for r in rows],[r[key] for r in rows],"o-",label=label,markersize=3)
                ax.set(xlabel="Profiler block / core-group ID",ylabel="Measured duration (μs)")
                ax.set_title(f"{status_path.parent.name}\n{info['name']}\nDevice {info['device_id']}; {info['cur_freq']} MHz; one profiled invocation",fontsize=10)
                ax.legend()
                fig.savefig(path.parent/"core_durations.png",dpi=160)
                fig.savefig(path.parent/"core_durations.pdf")
                plt.close(fig)
    (args.directory/"core_profile_summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    lines=["# Measured core-group execution durations", "",
           "Each row describes one PMU-profiled invocation, not a benchmark median. The exported Cube/Vector duration columns are execution durations; compute-pipeline activity is a separate metric. See the case JSON for mask, shape, seed, and correctness checks.","",
           "| Profile | Kernel | Device | MHz | Groups | Task (μs) | Cube mean (μs) | Cube max (μs) | Cube max/mean |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        csv_path=Path(s["profile"]).parent/"core_durations.csv"
        lines.append(f"| [{s['label']}]({csv_path}) | {s['kernel']} | {s['device']} | {s['frequency_mhz']} | {s['block_dim']} | {s['task_us']:.3f} | {s['cube_us']['mean']:.3f} | {s['cube_us']['max']:.3f} | {s['cube_us']['max_mean']:.4f} |")
    (args.directory/"CORE_PROFILES.md").write_text("\n".join(lines)+"\n")
    if args.plots:
        forward = {}
        for s in summaries:
            c=s["case"]
            if c["mask"] != "text_image" or c["length"] != 4096:
                continue
            if s["kernel"] in ("flex_attention_kernel_mix_aic","triton_tem_fused_0_mix_aic"):
                forward[c["backend"]]=s
        if len(forward)==3:
            fig,ax=plt.subplots(figsize=(10,4.8),layout="constrained")
            for backend,color in (("inductor","#2479a8"),("mojo","#e08024"),("mojo-rr","#388b65")):
                s=forward[backend]; mean=s["cube_us"]["mean"]
                ax.plot([r["block_id"] for r in s["rows"]],
                        [r["cube_us"]/mean for r in s["rows"]],"o-",color=color,markersize=3,
                        label=f"{backend}: mean {mean:.1f} μs; max/mean {s['cube_us']['max_mean']:.3f}")
            ax.axhline(1,color="gray",linestyle="--",linewidth=.8)
            ax.set(xlabel="Profiler block / core-group ID",ylabel="Cube duration / same-kernel mean",
                   title="Measured forward core balance — text/image, L=4,096, Hq/Hkv=16/8\nOne profiled invocation per backend; device/frequency recorded in CORE_PROFILES.md")
            ax.legend(fontsize=9)
            fig.savefig(args.directory/"forward_core_balance.png",dpi=160)
            fig.savefig(args.directory/"forward_core_balance.pdf")
            plt.close(fig)
    for s in summaries:
        print(s["profile"],s["kernel"],"Cube max/mean",round(s["cube_us"]["max_mean"],4),
              "duration range (μs)",round(s["cube_us"]["min"],3),round(s["cube_us"]["max"],3))


if __name__ == "__main__":
    main()
