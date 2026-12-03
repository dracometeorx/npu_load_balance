"""Summarize only observed experiment records; optional Matplotlib export."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics
from suite import cases, case_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    records = []
    for path in sorted(args.directory.glob("backend-*.json")):
        record = json.loads(path.read_text())
        record["file"] = path.name
        records.append(record)
    columns = ["backend", "action", "mask", "length", "q_heads", "kv_heads", "seed", "mode", "reuse", "status", "physical_device", "cube_cores",
               "e2e_median_ms", "e2e_p95_ms", "q_max_mean", "dkdv_max_mean", "error_type", "file"]
    rows = []
    for r in records:
        c = r["case"]
        env, timing, sched = r.get("environment",{}), r.get("timing",{}), r.get("scheduling",{})
        row = {k:c.get(k) for k in columns if k in c}
        row.update(status=r["status"], file=r["file"], physical_device=env.get("physical_device"),
                   cube_cores=env.get("properties",{}).get("num_aicore"), error_type=r.get("error_type"))
        if r["status"] == "passed":
            row.update(e2e_median_ms=timing.get("e2e_ms_per_attention",{}).get("median"),
                       e2e_p95_ms=timing.get("e2e_ms_per_attention",{}).get("p95"),
                       q_max_mean=sched.get("actual_q_schedule",{}).get("max_mean"),
                       dkdv_max_mean=sched.get("actual_dkdv_schedule",{}).get("max_mean"))
        rows.append(row)
    with (args.directory / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Dynamic-mask FlexAttention: observed results", "",
             "This file is generated from saved case JSON. Missing cases are not measured results.", "",
             "## Status", "", f"Recorded cases: {dict(Counter(r['status'] for r in records))}", "",
             "| Backend | Action | Mask | Length | Seed | Status |", "|---|---|---|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['backend']} | {r['action']} | {r['mask']} | {r['length']} | {r['seed']} | [{r['status']}]({r['file']}) |")
    lines += ["", "## Planned coverage", "", "| Stage | Planned | Passed | Failed | Deferred or not run |", "|---|---:|---:|---:|---:|"]
    by_name={r["file"]:r for r in records}
    for stage in ("validation","compiler","benchmark","tails","profile"):
        expected=[case_id(c)+".json" for c in cases(stage)]
        states=[by_name.get(name,{}).get("status","not_run") for name in expected]
        lines.append(f"| {stage} | {len(expected)} | {states.count('passed')} | {states.count('failed')} | {sum(s not in ('passed','failed') for s in states)} |")
    lines += ["", "## Correctness", "", "Reference: independent FP32 softmax attention and analytic gradients; tolerances atol=rtol=0.005.", ""]
    for backend in ("inductor", "mojo", "mojo-rr"):
        checks = [v for r in records if r["case"]["backend"]==backend for c in r.get("correctness",[]) for v in c["checks"].values()]
        if checks:
            lines.append(f"- {backend}: {sum(v['close'] and v['finite'] for v in checks)}/{len(checks)} output/gradient checks passed; largest absolute error {max(v['max_abs'] for v in checks):.6g}.")
    failures = [r for r in records if r["status"] != "passed"]
    if failures:
        lines += ["", "## Failures and deferred work", ""]
        for r in failures:
            lines.append(f"- [{r['file']}]({r['file']}): {r.get('error_type',r['status'])}: {r.get('error','See case log.')[:800]}")
    lines += ["", "## Timing", "", "Only correctness-passing cases with timing records are included.", "",
              "| Backend | Mask | Length | Hq/Hkv | Reuse | Trials | Median of trial medians (ms) |", "|---|---|---:|---|---:|---:|---:|"]
    grouped = defaultdict(list)
    for r in rows:
        if r.get("e2e_median_ms") is not None:
            grouped[(r["backend"],r["mask"],r["length"],f"{r.get('q_heads',16)}/{r.get('kv_heads',8)}",r.get("reuse",1))].append(r["e2e_median_ms"])
    for key, values in sorted(grouped.items()):
        lines.append("| " + " | ".join(map(str, (*key,len(values),f"{statistics.median(values):.4f}"))) + " |")
    if not grouped:
        lines += ["", "No valid timing comparison is available yet; no speedup is claimed."]
    # Compare only matching seeds, geometry, and reuse counts. Partial runs must
    # never turn unmatched trials into a claimed backend speedup.
    timed = {}
    for r in records:
        if r["status"] != "passed" or "timing" not in r:
            continue
        c = r["case"]
        key = (c["mask"], c["length"], c.get("q_heads",16), c.get("kv_heads",8), c.get("reuse",1), c["seed"])
        timed.setdefault(key,{})[c["backend"]] = r
    comparisons = defaultdict(list)
    for key, backends in timed.items():
        for numerator, denominator, label in (("inductor","mojo","Inductor / Mojo"),
                                               ("mojo-rr","mojo","Round robin / Mojo")):
            if numerator in backends and denominator in backends:
                a = backends[numerator]["timing"]["e2e_ms_per_attention"]["median"]
                b = backends[denominator]["timing"]["e2e_ms_per_attention"]["median"]
                comparisons[(label,*key[:-1])].append({
                    "seed":key[-1],"ratio":a/b,"numerator_ms":a,"denominator_ms":b,
                    "numerator_device":backends[numerator].get("environment",{}).get("physical_device"),
                    "denominator_device":backends[denominator].get("environment",{}).get("physical_device"),
                    "numerator_file":backends[numerator]["file"],"denominator_file":backends[denominator]["file"]})
    lines += ["", "## Paired comparisons", "",
              "Ratios above 1 favor Mojo default. Only matching seeds are paired; fewer than three trials are preliminary. The round-robin ablation includes scheduling overhead as well as device execution.", "",
              "| Ratio | Mask | Length | Hq/Hkv | Reuse | Paired trials | Median ratio | Trial range |",
              "|---|---|---:|---|---:|---:|---:|---|"]
    comparison_records = []
    for key, values in sorted(comparisons.items()):
        label,mask,length,hq,hkv,reuse = key
        ratios = [v["ratio"] for v in values]
        lines.append(f"| {label} | {mask} | {length} | {hq}/{hkv} | {reuse} | {len(values)} | {statistics.median(ratios):.3f}× | {min(ratios):.3f}–{max(ratios):.3f}× |")
        comparison_records.append(dict(comparison=label,mask=mask,length=length,q_heads=hq,kv_heads=hkv,
                                       reuse=reuse,trials=values,median_ratio=statistics.median(ratios)))
    if not comparison_records:
        lines += ["", "No matched backend timing pair has completed yet. No cross-backend or scheduling-ablation speedup is established."]
    (args.directory/"comparisons.json").write_text(json.dumps(comparison_records,indent=2)+"\n")
    mismatched_devices = sum(v["numerator_device"] != v["denominator_device"]
                             for values in comparisons.values() for v in values)
    if mismatched_devices:
        lines += ["", f"{mismatched_devices} paired trial comparisons used different physical cards of the exposed device type. Device IDs and source records are in comparisons.json. Clocks were not locked; these ratios do not isolate software from operating-condition differences."]
    lines += ["", "## Component timings", "",
              "Median of trial medians for K=1, Hq/Hkv=16/8. Extra synchronization makes these diagnostic rather than additive end-to-end costs. Mojo plan diagnostics are already included in forward/backward.", "",
              "| Backend | Mask | Length | Trials | Mask (ms) | Forward (ms) | Backward (ms) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    components = defaultdict(list)
    for r in records:
        c = r["case"]
        if (r["status"] == "passed" and c.get("reuse",1) == 1 and c.get("q_heads",16) == 16
            and c.get("kv_heads",8) == 8 and "synchronized_components" in r.get("timing",{})):
            components[(c["backend"],c["mask"],c["length"])].append(r["timing"]["synchronized_components"])
    for key, values in sorted(components.items()):
        medians = [statistics.median(v[part]["median"] for v in values) for part in ("mask_ms","forward_ms","backward_ms")]
        lines.append("| " + " | ".join(map(str,(*key,len(values),*(f"{v:.4f}" for v in medians)))) + " |")
    lines += ["", "## Compilation observations", "",
              "Dynamo counters describe graph capture; Triton cache artifacts describe kernel variants. Neither is inferred from latency alone.", ""]
    for r in records:
        if r["case"]["action"] != "compile":
            continue
        lines.append(f"- {r['case']['backend']} / {r['case']['mode']}: " + "; ".join(
            f"phase {s['phase']}: graphs={s['state'].get('stats',{}).get('unique_graphs',0)}, Triton artifacts={len(s['state'].get('triton_metadata_files',[]))}"
            for s in r.get("compile_states",[])))
    lines += ["", "## Load balance", "",
              "JSON scheduling arrays are modeled block visits per logical persistent program, not physical per-core time. Partial and full blocks count equally. Inspect profiler evidence before attributing timing differences to imbalance.", ""]
    for r in records:
        sched = r.get("scheduling",{})
        if r["case"]["backend"]=="mojo" and sched:
            lines.append(f"- {r['case']['mask']} / length {r['case']['length']}: Q task list={sched.get('q_tasklist')}, dK/dV task list={sched.get('dkdv_tasklist')}; "
                         f"Q max/mean={sched['actual_q_schedule']['max_mean']:.3f}, dK/dV max/mean={sched['actual_dkdv_schedule']['max_mean']:.3f}.")
    (args.directory / "RESULTS.md").write_text("\n".join(lines) + "\n")
    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        candidates = [r for r in records if r["case"]["backend"]=="mojo" and r.get("scheduling")]
        if candidates:
            # Prefer a case where default scheduling actually changes assignment.
            r = max(candidates, key=lambda r: (r['scheduling'].get('q_tasklist',False)+r['scheduling'].get('dkdv_tasklist',False),r['case']['length']))
            s = r["scheduling"]
            fig, axes = plt.subplots(2,1,figsize=(10,6),layout="constrained")
            for ax, base, actual, name in zip(axes,("persistent_round_robin_q","persistent_round_robin_dkdv"),("actual_q_schedule","actual_dkdv_schedule"),("Forward / dQ","dK / dV")):
                x = list(range(s["cube_cores"]))
                ax.bar([i-.2 for i in x],s[base]["loads"],.4,label="Round robin")
                ax.bar([i+.2 for i in x],s[actual]["loads"],.4,label="Mojo default")
                ax.set(xlabel="Logical persistent program",ylabel="Modeled block visits",title=name)
                ax.legend()
            fig.suptitle(f"Modeled load — {r['case']['mask']}, L={r['case']['length']} (not hardware core timing)")
            fig.savefig(args.directory / "modeled_load.png",dpi=160)
            fig.savefig(args.directory / "modeled_load.pdf")
            plt.close(fig)
        if any(k[3] == "16/8" for k in grouped):
            masks=("causal","window","text_image","cross","video")
            fig,axes = plt.subplots(3,2,figsize=(12,10),layout="constrained",squeeze=False)
            for row,reuse in enumerate((1,4,16)):
                for col,length in enumerate((4096,16384)):
                    ax=axes[row][col]
                    for offset,backend in enumerate(("inductor","mojo","mojo-rr")):
                        points=[(i,grouped[(backend,mask,length,"16/8",reuse)])
                                for i,mask in enumerate(masks) if (backend,mask,length,"16/8",reuse) in grouped]
                        if points:
                            ys=[statistics.median(v) for _,v in points]
                            ax.errorbar([i+(offset-1)*.2 for i,_ in points],ys,label=backend,
                                        fmt="o",color=("#2479a8","#e08024","#388b65")[offset],
                                        yerr=([y-min(v) for y,(_,v) in zip(ys,points)],
                                              [max(v)-y for y,(_,v) in zip(ys,points)]),capsize=3)
                    ax.set(xticks=range(len(masks)),xticklabels=masks,yscale="log",
                           ylabel="ms / training attention",title=f"L={length}, reuse K={reuse}")
                    ax.tick_params(axis="x",rotation=25)
                    ax.legend(fontsize=8)
            primary = {k:v for k,v in grouped.items() if k[3] == "16/8"}
            trial_counts = [len(v) for v in primary.values()]
            trial_label = (str(min(trial_counts)) if min(trial_counts)==max(trial_counts)
                           else f"{min(trial_counts)}–{max(trial_counts)}")
            fig.suptitle(f"End-to-end latency (log scale): {len(primary)}/90 configurations, {trial_label}/3 trials\n"
                         "Markers: median of trial medians; whiskers: trial range")
            fig.savefig(args.directory / "latency.png",dpi=160)
            fig.savefig(args.directory / "latency.pdf")
            plt.close(fig)
        tails = {key:values for key,values in grouped.items() if key[3] == "1/1"}
        if tails:
            fig,ax = plt.subplots(figsize=(9,4.5),layout="constrained")
            for backend in ("inductor","mojo","mojo-rr"):
                points = sorted((key[2]//128,values) for key,values in tails.items() if key[0] == backend)
                if not points:
                    continue
                ys = [statistics.median(v) for _,v in points]
                ax.errorbar([x for x,_ in points],ys,marker="o",label=backend,capsize=3,
                            yerr=([y-min(v) for y,(_,v) in zip(ys,points)],
                                  [max(v)-y for y,(_,v) in zip(ys,points)]))
            ax.axvline(28,color="gray",linestyle="--",label="28 observed Cube cores")
            counts=[len(v) for v in tails.values()]
            count_label=str(min(counts)) if min(counts)==max(counts) else f"{min(counts)}–{max(counts)}"
            ax.set(xlabel="128-token sparse Q blocks (Hq/Hkv=1/1)",ylabel="ms / training attention",
                   xticks=(27,28,29,31,32,33),title="Whole-task tail experiment — dynamic window mask\n"
                   f"{count_label}/3 trials per point; median of trial medians, whiskers: range")
            ax.legend()
            fig.savefig(args.directory/"tails.png",dpi=160)
            fig.savefig(args.directory/"tails.pdf")
            plt.close(fig)
    print(f"Summarized {len(records)} cases in {args.directory}")


if __name__ == "__main__":
    main()
