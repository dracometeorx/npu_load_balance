"""Validate and summarize exported CPU/NPU traces without initializing an NPU."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def phase(name):
    if name == "triton_tem_fused_0" or name == "flex_attention_kernel":
        return "forward"
    if name == "triton_tem_fused_zeros_1":
        return "backward combined"
    if name.startswith("flex_attention_backward_dq_kernel"):
        return "backward dQ"
    if name.startswith("flex_attention_backward_dkdv_kernel"):
        return "backward dK/dV"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    results = []
    for case_path in sorted(args.directory.glob("backend-*_action-profile_*.json")):
        case = json.loads(case_path.read_text())
        if case["status"] != "passed":
            continue
        exports = list((args.directory/(case_path.stem+"_profile")).glob("*/ASCEND_PROFILER_OUTPUT/kernel_details.csv"))
        if len(exports) != 1:
            raise ValueError(f"Expected exactly one trace export for {case_path.name}; got {len(exports)}")
        directory = exports[0].parent
        kernels = list(csv.DictReader(exports[0].open()))
        operators = list(csv.DictReader((directory/"operator_details.csv").open()))
        expected = ("forward", "backward combined") if case["case"]["backend"] == "inductor" else (
            "forward", "backward dQ", "backward dK/dV")
        annotations = {}
        for label in ("dynamic_mask_build", "attention_training_step", "_get_or_build_load_balance_plan",
                      "_build_q_side_plan", "_build_dkdv_side_plan"):
            rows = [r for r in operators if r["Name"] == label]
            if rows:
                annotations[label] = {"count": len(rows),
                    "host_total_us": [float(r["Host Total Duration(us)"]) for r in rows],
                    "host_self_us": [float(r["Host Self Duration(us)"]) for r in rows]}
        for label in ("dynamic_mask_build", "attention_training_step"):
            if annotations.get(label, {}).get("count") != 3:
                raise ValueError(f"Missing captured steps: {case_path.name}: {label}")
        measured = {}
        for label in expected:
            rows = [r for r in kernels if phase(r["Name"]) == label]
            if len(rows) != 3:
                raise ValueError(f"Expected three {label} kernels in {case_path.name}; got {len(rows)}")
            if any(r["Device_id"] != case["environment"]["physical_device"] for r in rows):
                raise ValueError("Trace device does not match the guarded case")
            durations = [float(r["Duration(us)"]) for r in rows]
            if any(not math.isfinite(x) or x <= 0 for x in durations):
                raise ValueError("Invalid kernel duration")
            measured[label] = {"duration_us": durations, "raw_rows": rows}
            for key in ("aic_mac_ratio", "aiv_vec_ratio", "cube_utilization(%)"):
                measured[label][key] = [float(r[key]) for r in rows]
        results.append({"case_file":case_path.name, "case":case["case"],
            "physical_device":case["environment"]["physical_device"],
            "kernel_csv":str(exports[0].relative_to(args.directory)),
            "annotations":annotations, "kernels":measured})
    (args.directory/"trace_summary.json").write_text(json.dumps(results,indent=2)+"\n")
    lines = ["# Validated CPU/NPU trace exports", "",
        "Every listed case contains three mask-build annotations, three training-step annotations, and three invocations of each expected attention kernel. These cover three different metadata variants, not repeated samples of an identical mask. The profiler's stop-in-RECORD warning is retained in the logs; completeness is checked against the actual exported events.", "",
        "These instrumented kernel durations exclude mask preparation and host planning and must not replace synchronized end-to-end benchmark results. Host annotations are nested, and the training-step annotation ends before the final NPU synchronization; they cannot be summed to obtain end-to-end time.", "",
        "CANN defines aic_mac_ratio as the fraction of cycles executing Cube instructions. It is distinct from cube_utilization(%), whose documented formula uses total core cycles, frequency, core count, and task duration. Neither is a direct measurement of useful attention FLOPs relative to peak. [CANN 9.1 field definitions](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0067.html).", "",
        "| Backend | Mask | Device | Kernel phase | Median task (μs) | Range (μs) | Median aic_mac_ratio | Median aiv_vec_ratio |",
        "|---|---|---:|---|---:|---|---:|---:|"]
    for r in results:
        for name, data in r["kernels"].items():
            ds=data["duration_us"]
            lines.append(f"| {r['case']['backend']} | {r['case']['mask']} | {r['physical_device']} | [{name}]({r['kernel_csv']}) | {statistics.median(ds):.3f} | {min(ds):.3f}–{max(ds):.3f} | {statistics.median(data['aic_mac_ratio']):.3f} | {statistics.median(data['aiv_vec_ratio']):.3f} |")
    lines += ["", "## Host annotations", "",
              "Inclusive host durations include dispatch/waiting performed inside the annotation. Profiling adds substantial overhead. Nested planning annotations overlap; do not add these rows together.", "",
              "| Backend | Mask | Annotation | Calls | Median host total (μs) |", "|---|---|---|---:|---:|"]
    for r in results:
        for name, data in r["annotations"].items():
            lines.append(f"| {r['case']['backend']} | {r['case']['mask']} | {name} | {data['count']} | {statistics.median(data['host_total_us']):.3f} |")
    (args.directory/"TRACE_RESULTS.md").write_text("\n".join(lines)+"\n")
    print(f"Validated {len(results)} traces; all three metadata steps and expected attention kernels are present")


if __name__ == "__main__":
    main()
