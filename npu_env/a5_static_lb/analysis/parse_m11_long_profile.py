"""Offline parser for recovered M1.1 long-tier PipeUtilization and Occupancy artifacts."""
from __future__ import annotations

import csv
import json
import statistics
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[3]
LONG_PROFILE_DIR = ROOT / "npu_env" / "a5_static_lb" / "results" / "m11_long_profile"
SIM_JSON = Path(__file__).resolve().parent / "sim_m1_52k.json"
OUT_JSON = Path(__file__).resolve().parent / "m11_long_profile_parsed.json"

PEAK_TFLOPS_BF16 = 378.0
EXPECTED_HEALTHY_MHZ = 1650
SWA_TARGET_KERNELS = (
    "_swa_fwd_kernel",
    "_swa_bwd_preprocess",
    "_swa_bwd_dkdv_kernel",
    "_swa_bwd_dq_kernel",
)

LONG_CASES = [
    ("L16384_causal", 16384, 16, 8, 128, True, 0, 16384),
    ("L16384_window_W1024", 16384, 16, 8, 128, True, 0, 1024),
    ("L16384_sink_G4_W1024", 16384, 16, 8, 128, True, 4, 1024),
    ("L52000_causal", 52000, 16, 8, 128, True, 0, 52000),
    ("L52000_window_W1024", 52000, 16, 8, 128, True, 0, 1024),
    ("L52000_sink_G4_W1024", 52000, 16, 8, 128, True, 4, 1024),
]

SIM_CASE_MAP = {
    "L16384_causal": "L16384_causal",
    "L16384_window_W1024": "L16384_swa_w1024",
    "L16384_sink_G4_W1024": "L16384_swa_sink_g4_w1024",
    "L52000_causal": "L52000_causal",
    "L52000_window_W1024": "L52000_swa_w1024",
    "L52000_sink_G4_W1024": "L52000_swa_sink_g4_w1024",
}


def exact_valid_elements(
    length: int,
    is_causal: bool = True,
    global_window: Optional[int] = 0,
    local_window: Optional[int] = None,
) -> int:
    if length <= 0:
        return 0
    if not is_causal:
        return length * length
    g = 0 if global_window is None else max(0, min(int(global_window), length))
    if local_window is None:
        return g * (g + 1) // 2 + (length - g) * g
    w = max(0, int(local_window))
    if w >= length - 1:
        return length * (length + 1) // 2
    m = min(length, g + w + 1)
    return m * (m + 1) // 2 + (length - m) * (g + w + 1)


def compute_mfu(n_valid: int, q_heads: int, head_dim: int, mult: int, dur_us: Optional[float]) -> Optional[float]:
    if dur_us is None or dur_us <= 0:
        return None
    flops = float(mult) * float(q_heads) * float(n_valid) * float(head_dim)
    return flops / (dur_us * 1e-6) / (PEAK_TFLOPS_BF16 * 1e12)


def strip_mix_suffix(name: str) -> str:
    for suf in ("_mix_aic", "_mix_aiv"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def parse_kernel_details(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            raw_name = str(r.get("Name", "")).strip()
            base_name = strip_mix_suffix(raw_name)
            if not any(t == base_name or t in base_name for t in SWA_TARGET_KERNELS):
                continue

            def _flt(k: str) -> Optional[float]:
                v = r.get(k)
                if v is None or v == "" or v == "N/A":
                    return None
                return float(str(v).strip())

            def _int(k: str) -> Optional[int]:
                v = r.get(k)
                if v is None or v == "" or v == "N/A":
                    return None
                return int(float(str(v).strip()))

            rows.append({
                "step_id": str(r.get("Step Id", "")).strip(),
                "kernel": base_name,
                "raw_name": raw_name,
                "device_id": str(r.get("Device_id", "")).strip(),
                "start_us": _flt("Start Time(us)"),
                "duration_us": _flt("Duration(us)"),
                "wait_us": _flt("Wait Time(us)"),
                "block_num": _int("Block Num"),
                "mix_block_num": _int("Mix Block Num"),
                "aicore_time_us": _flt("aicore_time(us)"),
                "aic_total_cycles": _flt("aic_total_cycles"),
                "aiv_time_us": _flt("aiv_time(us)"),
                "aiv_total_cycles": _flt("aiv_total_cycles"),
                "aic_mac_ratio": _flt("aic_mac_ratio"),
                "aic_fixpipe_ratio": _flt("aic_fixpipe_ratio"),
                "aic_mte1_ratio": _flt("aic_mte1_ratio"),
                "aic_mte2_ratio": _flt("aic_mte2_ratio"),
                "aic_mte3_ratio": _flt("aic_mte3_ratio"),
                "aic_scalar_ratio": _flt("aic_scalar_ratio"),
                "aiv_vec_ratio": _flt("aiv_vec_ratio"),
                "aiv_mte2_ratio": _flt("aiv_mte2_ratio"),
                "aiv_mte3_ratio": _flt("aiv_mte3_ratio"),
                "aiv_scalar_ratio": _flt("aiv_scalar_ratio"),
                "cube_utilization_pct": _flt("cube_utilization(%)"),
            })
    rows.sort(key=lambda x: x["start_us"] if x["start_us"] is not None else 0.0)
    return rows


def decode_visualize_bin(path: Path) -> List[Dict[str, Any]]:
    data = path.read_bytes()
    offset = 0
    records = []
    while offset < len(data):
        if len(data) - offset < 12:
            raise ValueError(f"Truncated header at {offset} in {path}")
        size, tag, marker = struct.unpack_from("<QHH", data, offset)
        offset += 12
        if marker != 0x5A5A or size < 1 or size > len(data) - offset:
            raise ValueError(f"Unexpected framing at {offset - 12} in {path}")
        payload = data[offset : offset + size]
        json_bytes = payload.rstrip(b"\0")
        records.append({"tag": tag, "data": json.loads(json_bytes)})
        offset += size
    return records


def summarize_occupancy(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for rec in records:
        info = rec.get("data")
        if not isinstance(info, dict):
            continue
        detail = info.get("mix_block_detail", {})
        rows = detail.get("row")
        if not rows:
            continue
        raw_name = str(info.get("name", ""))
        base_name = strip_mix_suffix(raw_name)
        if base_name not in SWA_TARGET_KERNELS:
            continue
        cores = [tuple(map(float, r["value"])) for r in rows]
        cores.sort(key=lambda c: c[0])
        cube_us = [c[1] for c in cores]
        vec0_us = [c[2] for c in cores]
        vec1_us = [c[3] for c in cores]
        c_mean = statistics.mean(cube_us)
        c_max = max(cube_us)
        c_min = min(cube_us)
        c_cv = (statistics.pstdev(cube_us) / c_mean) if c_mean > 0 else 0.0
        v_max_per_core = [max(v0, v1) for v0, v1 in zip(vec0_us, vec1_us)]
        v_mean = statistics.mean(v_max_per_core)
        v_max = max(v_max_per_core)
        v_cv = (statistics.pstdev(v_max_per_core) / v_mean) if v_mean > 0 else 0.0
        active_thresh = max(2.0, 0.05 * c_max)
        active_work = sum(1 for x in cube_us if x > active_thresh)
        mhz = int(info.get("cur_freq", 0))
        task_us = float(info.get("duration", 0.0))
        eff_mhz = (EXPECTED_HEALTHY_MHZ * c_max / task_us) if (task_us > 0 and c_max > 0) else None
        out.append({
            "kernel": base_name,
            "raw_name": raw_name,
            "device_id": info.get("device_id"),
            "cur_freq_mhz": mhz,
            "effective_mhz": eff_mhz,
            "healthy_clock": (mhz == EXPECTED_HEALTHY_MHZ) and (eff_mhz is not None and eff_mhz >= 1625.0),
            "block_dim": int(info.get("block_dim", len(cores))),
            "task_us": task_us,
            "cube_min_us": c_min,
            "cube_mean_us": c_mean,
            "cube_max_us": c_max,
            "cube_max_over_mean": (c_max / c_mean) if c_mean > 0 else None,
            "cube_cv": c_cv,
            "vec_min_us": min(v_max_per_core),
            "vec_mean_us": v_mean,
            "vec_max_us": v_max,
            "vec_max_over_mean": (v_max / v_mean) if v_mean > 0 else None,
            "vec_cv": v_cv,
            "active_cores": active_work,
            "total_cores": len(cores),
            "cube_us_per_core": cube_us,
            "vec_max_us_per_core": v_max_per_core,
        })
    return out


def implied_aic_mhz(row: Dict[str, Any]) -> Optional[float]:
    cyc = row.get("aic_total_cycles")
    t = row.get("aicore_time_us")
    bn = row.get("block_num")
    if cyc and t and t > 0 and bn and bn > 0:
        return cyc / (t * min(bn, 28))
    return None


def main() -> int:
    sim_data = json.loads(SIM_JSON.read_text(encoding="utf-8")) if SIM_JSON.exists() else {}
    sim_by_id = {x["case_id"]: x for x in sim_data.get("target1_static", [])}

    pipe_results: Dict[str, Dict[str, Any]] = {}
    occ_results: Dict[str, Dict[str, Any]] = {}

    for case_id, length, qh, kvh, hd, is_causal, gw, lw in LONG_CASES:
        n_valid = exact_valid_elements(length, is_causal, gw, lw)
        for impl in ("swa_native", "swa_m11"):
            key = f"{case_id}|{impl}"
            case_occ_dir = LONG_PROFILE_DIR / "occupancy" / case_id / impl
            bins = sorted(case_occ_dir.rglob("visualize_data.bin")) if case_occ_dir.exists() else []
            if bins:
                occ_kernels: Dict[str, Any] = {}
                for b in bins:
                    recs = decode_visualize_bin(b)
                    for s in summarize_occupancy(recs):
                        occ_kernels[s["kernel"]] = s
                fwd_o = occ_kernels.get("_swa_fwd_kernel", {})
                dq_o = occ_kernels.get("_swa_bwd_dq_kernel", {})
                dkdv_o = occ_kernels.get("_swa_bwd_dkdv_kernel", {})
                f_task = fwd_o.get("task_us")
                dq_task = dq_o.get("task_us")
                dkdv_task = dkdv_o.get("task_us")
                bwd_task = (dq_task + dkdv_task) if (dq_task and dkdv_task) else None
                step_task = (f_task + bwd_task) if (f_task and bwd_task) else None
                f_cmax = fwd_o.get("cube_max_us")
                dq_cmax = dq_o.get("cube_max_us")
                dkdv_cmax = dkdv_o.get("cube_max_us")
                bwd_cmax = (dq_cmax + dkdv_cmax) if (dq_cmax and dkdv_cmax) else None
                step_cmax = (f_cmax + bwd_cmax) if (f_cmax and bwd_cmax) else None
                occ_results[key] = {
                    "status": "ok",
                    "num_bins": len(bins),
                    "kernels": occ_kernels,
                    "mfu_task_us": {
                        "fwd_mfu": compute_mfu(n_valid, qh, hd, 4, f_task),
                        "dq_mfu": compute_mfu(n_valid, qh, hd, 6, dq_task),
                        "dkdv_mfu": compute_mfu(n_valid, qh, hd, 8, dkdv_task),
                        "bwd_mfu": compute_mfu(n_valid, qh, hd, 14, bwd_task),
                        "step_mfu": compute_mfu(n_valid, qh, hd, 18, step_task),
                    },
                    "mfu_cube_max_1650eq": {
                        "fwd_mfu": compute_mfu(n_valid, qh, hd, 4, f_cmax),
                        "dq_mfu": compute_mfu(n_valid, qh, hd, 6, dq_cmax),
                        "dkdv_mfu": compute_mfu(n_valid, qh, hd, 8, dkdv_cmax),
                        "bwd_mfu": compute_mfu(n_valid, qh, hd, 14, bwd_cmax),
                        "step_mfu": compute_mfu(n_valid, qh, hd, 18, step_cmax),
                    },
                }
            elif case_occ_dir.exists():
                occ_results[key] = {"status": "incomplete_no_visualize_bin", "kernels": {}}
            else:
                occ_results[key] = {"status": "missing", "kernels": {}}

            case_pipe_dir = LONG_PROFILE_DIR / "pipe_utilization" / case_id / impl
            csvs = sorted(case_pipe_dir.rglob("kernel_details.csv"))
            if csvs:
                latest_csv = max(csvs, key=lambda p: p.stat().st_mtime)
                rows = parse_kernel_details(latest_csv)
                by_k: Dict[str, List[Dict[str, Any]]] = {}
                for r in rows:
                    by_k.setdefault(r["kernel"], []).append(r)

                k_sum: Dict[str, Any] = {}
                occ_k_map = occ_results[key].get("kernels", {})
                suf = case_id.split("_", 1)[1]
                sim_item = sim_by_id.get(SIM_CASE_MAP[case_id], {})

                for kname, krows in by_k.items():
                    active_rows = krows[-3:] if len(krows) > 3 else krows

                    def _avg(field: str, subset: List[Dict[str, Any]]) -> Optional[float]:
                        vals = [x[field] for x in subset if x[field] is not None]
                        return statistics.mean(vals) if vals else None

                    cyc_mhz_all = [implied_aic_mhz(x) for x in krows]
                    mm = occ_k_map.get(kname, {}).get("cube_max_over_mean")
                    if mm is None and kname != "_swa_bwd_preprocess":
                        if "L52000" in case_id and sim_item:
                            if kname == "_swa_bwd_dkdv_kernel":
                                mm = sim_item.get("schedules_dkdv", {}).get("m11_fixed_g0", {}).get("max_mean")
                            else:
                                # Fwd/dQ at 52K has 407 Q-blocks -> very small max/mean (~1.005); fallback to 16K occ
                                fb = occ_results.get(f"L16384_{suf}|{impl}", {}).get("kernels", {}).get(kname, {})
                                mm = fb.get("cube_max_over_mean")
                    corr_mhz = [round(m * mm, 1) if (m and mm) else None for m in cyc_mhz_all]
                    durs = [x["duration_us"] for x in active_rows]
                    clean_durs = [d for d, cm in zip(durs, corr_mhz[-len(durs):]) if d and cm and cm >= 1625.0]
                    clean_dur = statistics.mean(clean_durs) if clean_durs else None
                    cyc1650 = [
                        d * (cm / EXPECTED_HEALTHY_MHZ)
                        for d, cm in zip(durs, corr_mhz[-len(durs):])
                        if d and cm
                    ]
                    cyc1650_dur = statistics.mean(cyc1650) if cyc1650 else None

                    k_sum[kname] = {
                        "total_launches": len(krows),
                        "active_launches": len(active_rows),
                        "all_durations_us": [x["duration_us"] for x in krows],
                        "all_implied_mhz": [round(m, 1) if m else None for m in cyc_mhz_all],
                        "max_over_mean_used": mm,
                        "all_corr_mhz": corr_mhz,
                        "clean_launches": len(clean_durs),
                        "clean_duration_us": clean_dur,
                        "cyc1650_duration_us": cyc1650_dur,
                        "duration_us": _avg("duration_us", active_rows),
                        "aicore_time_us": _avg("aicore_time_us", active_rows),
                        "aiv_time_us": _avg("aiv_time_us", active_rows),
                        "block_num": active_rows[-1]["block_num"],
                        "mix_block_num": active_rows[-1]["mix_block_num"],
                        "aic_mac_ratio": _avg("aic_mac_ratio", active_rows),
                        "aic_fixpipe_ratio": _avg("aic_fixpipe_ratio", active_rows),
                        "aic_mte1_ratio": _avg("aic_mte1_ratio", active_rows),
                        "aic_mte2_ratio": _avg("aic_mte2_ratio", active_rows),
                        "aic_mte3_ratio": _avg("aic_mte3_ratio", active_rows),
                        "aic_scalar_ratio": _avg("aic_scalar_ratio", active_rows),
                        "aiv_vec_ratio": _avg("aiv_vec_ratio", active_rows),
                        "aiv_mte2_ratio": _avg("aiv_mte2_ratio", active_rows),
                        "aiv_mte3_ratio": _avg("aiv_mte3_ratio", active_rows),
                        "cube_utilization_pct": _avg("cube_utilization_pct", active_rows),
                    }

                def _sum_mfu(field: str) -> Dict[str, Optional[float]]:
                    f_u = k_sum.get("_swa_fwd_kernel", {}).get(field)
                    dq_u = k_sum.get("_swa_bwd_dq_kernel", {}).get(field)
                    dk_u = k_sum.get("_swa_bwd_dkdv_kernel", {}).get(field)
                    pr_u = k_sum.get("_swa_bwd_preprocess", {}).get("duration_us")
                    b_u = (dq_u + dk_u) if (dq_u and dk_u) else None
                    s_u = (f_u + b_u) if (f_u and b_u) else None
                    sp_u = (s_u + pr_u) if (s_u and pr_u) else None
                    return {
                        "n_valid_elements": n_valid,
                        "fwd_us": f_u,
                        "dq_us": dq_u,
                        "dkdv_us": dk_u,
                        "prep_us": pr_u,
                        "bwd_us": b_u,
                        "step_us": s_u,
                        "fwd_mfu": compute_mfu(n_valid, qh, hd, 4, f_u),
                        "dq_mfu": compute_mfu(n_valid, qh, hd, 6, dq_u),
                        "dkdv_mfu": compute_mfu(n_valid, qh, hd, 8, dk_u),
                        "bwd_mfu": compute_mfu(n_valid, qh, hd, 14, b_u),
                        "step_mfu": compute_mfu(n_valid, qh, hd, 18, s_u),
                        "step_incl_prep_mfu": compute_mfu(n_valid, qh, hd, 18, sp_u),
                    }

                pipe_results[key] = {
                    "csv_path": str(latest_csv.relative_to(ROOT)),
                    "kernels": k_sum,
                    "mfu_raw_pipe": _sum_mfu("duration_us"),
                    "mfu_clean_pipe": _sum_mfu("clean_duration_us"),
                    "mfu_cyc1650_pipe": _sum_mfu("cyc1650_duration_us"),
                }

    out = {"pipe_utilization": pipe_results, "occupancy": occ_results}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for k, v in pipe_results.items():
        r = v["mfu_raw_pipe"]
        c = v["mfu_clean_pipe"]
        y = v["mfu_cyc1650_pipe"]
        ks = v["kernels"]
        print(f"=== {k} ===")
        for kn, mkey in (("_swa_fwd_kernel", "fwd_mfu"), ("_swa_bwd_dq_kernel", "dq_mfu"), ("_swa_bwd_dkdv_kernel", "dkdv_mfu")):
            kd = ks[kn]
            c_dur = kd["clean_duration_us"]
            c_mfu = c[mkey]
            c_str = f"{c_dur:8.2f}({c_mfu * 100:5.2f}%)" if (c_dur and c_mfu) else "     NONE(  N/A)"
            y_dur = kd["cyc1650_duration_us"]
            y_mfu = y[mkey]
            y_str = f"{y_dur:8.2f}({y_mfu * 100:5.2f}%)" if (y_dur and y_mfu) else "     NONE(  N/A)"
            raw_dur = kd["duration_us"]
            raw_mfu = r[mkey]
            print(
                f"  {kn:21s}: raw={raw_dur:8.2f}({raw_mfu * 100:5.2f}%) "
                f"clean({kd['clean_launches']}/3)={c_str} cyc1650={y_str} | "
                f"mac={kd['aic_mac_ratio']:.3f} fix={kd['aic_fixpipe_ratio']:.3f} "
                f"mte2={kd['aic_mte2_ratio']:.3f} vec={kd['aiv_vec_ratio']:.3f} "
                f"cube%={kd['cube_utilization_pct']:.1f} corrMHz={kd['all_corr_mhz']}"
            )
        c_step = f"{c['step_mfu'] * 100:.2f}%" if c["step_mfu"] else "N/A"
        print(
            f"  STEP_MFU: raw={r['step_mfu'] * 100:.2f}% clean={c_step} "
            f"cyc1650={y['step_mfu'] * 100:.2f}% (incl_prep={y['step_incl_prep_mfu'] * 100:.2f}%, prep={r['prep_us']:.1f}us)"
        )
        occ = occ_results.get(k, {})
        if occ.get("status") == "ok":
            om = occ["mfu_task_us"]
            oc = occ["mfu_cube_max_1650eq"]
            print(f"  OCC: task_step_mfu={om['step_mfu'] * 100:.2f}% cmax_step_mfu={oc['step_mfu'] * 100:.2f}%")
            for kn, mkey in (("_swa_fwd_kernel", "fwd_mfu"), ("_swa_bwd_dq_kernel", "dq_mfu"), ("_swa_bwd_dkdv_kernel", "dkdv_mfu")):
                ok = occ["kernels"][kn]
                print(
                    f"    occ {kn:21s}: clk={ok['cur_freq_mhz']} eff={ok['effective_mhz']:.1f}MHz "
                    f"task={ok['task_us']:.2f}({om[mkey] * 100:.2f}%) "
                    f"cmax={ok['cube_max_us']:.2f}({oc[mkey] * 100:.2f}%) "
                    f"cmin={ok['cube_min_us']:.2f} cmean={ok['cube_mean_us']:.2f} "
                    f"mm={ok['cube_max_over_mean']:.3f} cv={ok['cube_cv']:.3f} act={ok['active_cores']}/28"
                )
        else:
            print(f"  OCC: {occ.get('status')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
