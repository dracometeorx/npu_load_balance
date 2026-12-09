"""Short-sequence BLOCK_M/BLOCK_N=64 dK/dV probe (with full multibuffer configs) on Ascend A5.

Compares 64x64 and 128x64 dK/dV (testing full multibuffer including L0C="no-limit"
and inter_cache_num/CV-balance knobs) against 128x128 baselines (swa_m11, swa_m12_unsplit,
and swa_m12_splitq) on L=512, 1024, 2048 (12Q/4KV) and L=4096 (16Q/8KV).
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_m11 as m11


CASES = [
    m11.CaseSpec("L512_12Q4KV", "short", 512, 12, 4, 128, "causal", 0, 512),
    m11.CaseSpec("L1024_12Q4KV", "short", 1024, 12, 4, 128, "causal", 0, 1024),
    m11.CaseSpec("L2048_12Q4KV", "short", 2048, 12, 4, 128, "causal", 0, 2048),
    m11.CaseSpec("L4096_16Q8KV", "short", 4096, 16, 8, 128, "causal", 0, 4096),
]


def build_variants(case: m11.CaseSpec, uf: bool) -> List[Tuple[str, Dict[str, Any]]]:
    variants: List[Tuple[str, Dict[str, Any]]] = [
        ("m11_128x128", {"kind": "m11"}),
        (
            "m12_128x128_mbT",
            {
                "kind": "m12_raw",
                "knobs": {
                    "BLOCK_M": 128,
                    "BLOCK_N": 128,
                    "multibuffer": True,
                    "unit_flag": uf,
                    "limit_auto_multi_buffer_of_local_buffer": "no-l0c",
                    "limit_auto_multi_buffer_buffer": "no-limit",
                    "hfusion_enable_multiple_consumer_fusion": True,
                    "intra_cache_num": 1,
                },
            },
        ),
    ]
    if case.length == 1024:
        variants.append(("m12_128x128_splitq", {"kind": "m12_splitq"}))

    variants.extend(
        [
            (
                "b64x64_mbF_nol0c",
                {
                    "kind": "m12_raw",
                    "knobs": {
                        "BLOCK_M": 64,
                        "BLOCK_N": 64,
                        "multibuffer": False,
                        "unit_flag": uf,
                        "limit_auto_multi_buffer_of_local_buffer": "no-l0c",
                        "limit_auto_multi_buffer_buffer": "no-limit",
                        "hfusion_enable_multiple_consumer_fusion": True,
                        "intra_cache_num": 1,
                    },
                },
            ),
            (
                "b64x64_mbT_nol0c",
                {
                    "kind": "m12_raw",
                    "knobs": {
                        "BLOCK_M": 64,
                        "BLOCK_N": 64,
                        "multibuffer": True,
                        "unit_flag": uf,
                        "limit_auto_multi_buffer_of_local_buffer": "no-l0c",
                        "limit_auto_multi_buffer_buffer": "no-limit",
                        "hfusion_enable_multiple_consumer_fusion": True,
                        "intra_cache_num": 1,
                    },
                },
            ),
            (
                "b64x64_full_mb",
                {
                    "kind": "m12_raw",
                    "knobs": {
                        "BLOCK_M": 64,
                        "BLOCK_N": 64,
                        "multibuffer": True,
                        "unit_flag": uf,
                        "limit_auto_multi_buffer_of_local_buffer": "no-limit",
                        "limit_auto_multi_buffer_buffer": "no-limit",
                        "hfusion_enable_multiple_consumer_fusion": True,
                        "intra_cache_num": 3,
                        "inter_cache_num": 2,
                    },
                },
            ),
            (
                "b64x64_full_mb_cv",
                {
                    "kind": "m12_raw",
                    "knobs": {
                        "BLOCK_M": 64,
                        "BLOCK_N": 64,
                        "multibuffer": True,
                        "unit_flag": uf,
                        "limit_auto_multi_buffer_only_for_local_buffer": False,
                        "limit_auto_multi_buffer_of_local_buffer": "no-limit",
                        "limit_auto_multi_buffer_buffer": "no-limit",
                        "set_workspace_multibuffer": 2,
                        "enable_hivm_auto_cv_balance": True,
                        "tile_mix_cube_loop": 2,
                        "tile_mix_vector_loop": 2,
                        "hfusion_enable_multiple_consumer_fusion": True,
                        "intra_cache_num": 3,
                        "inter_cache_num": 2,
                    },
                },
            ),
            (
                "b128x64_mbT_nol0c",
                {
                    "kind": "m12_raw",
                    "knobs": {
                        "BLOCK_M": 128,
                        "BLOCK_N": 64,
                        "multibuffer": True,
                        "unit_flag": uf,
                        "limit_auto_multi_buffer_of_local_buffer": "no-l0c",
                        "limit_auto_multi_buffer_buffer": "no-limit",
                        "hfusion_enable_multiple_consumer_fusion": True,
                        "intra_cache_num": 1,
                    },
                },
            ),
            (
                "b128x64_full_mb",
                {
                    "kind": "m12_raw",
                    "knobs": {
                        "BLOCK_M": 128,
                        "BLOCK_N": 64,
                        "multibuffer": True,
                        "unit_flag": uf,
                        "limit_auto_multi_buffer_of_local_buffer": "no-limit",
                        "limit_auto_multi_buffer_buffer": "no-limit",
                        "hfusion_enable_multiple_consumer_fusion": True,
                        "intra_cache_num": 3,
                        "inter_cache_num": 2,
                    },
                },
            ),
        ]
    )
    return variants


def prepare_dkdv_inputs(torch, case: m11.CaseSpec, swa_m11, swa_m12):
    runner = m11.CaseRunner(torch, case)
    o, lse, o_f32 = swa_m11.swa_fwd_impl(
        runner.q, runner.k, runner.v, runner.cu_q_lens, runner.cu_kv_lens,
        is_causal=True, local_window_size=case.local_window, global_window_size=0,
        softmax_scale=runner.scale, gqa_interleave=False, output_f32=True,
    )
    tot_q, num_q_heads, head_dim = runner.q.shape
    delta = torch.zeros((num_q_heads, tot_q), dtype=torch.float32, device=runner.q.device)
    o_c = o_f32.contiguous()
    do_c = runner.do.contiguous()
    num_vecs = swa_m11.get_num_cores("vector")
    swa_m12._swa_m12_bwd_preprocess[(num_vecs,)](
        delta, o_c, do_c, tot_q,
        delta.stride(0), delta.stride(1),
        o_c.stride(0), o_c.stride(1), o_c.stride(2),
        do_c.stride(0), do_c.stride(1), do_c.stride(2),
        num_q_heads, head_dim,
    )
    torch.npu.synchronize()
    return runner, o_c, lse, delta


def launch_dkdv_only(
    torch,
    runner: m11.CaseRunner,
    lse,
    delta,
    spec: Dict[str, Any],
    swa_m11,
    swa_m12,
    dk,
    dv,
    partial_dk=None,
    partial_dv=None,
):
    case = runner.case
    bsz = runner.cu_q_lens.shape[0] - 1
    _, num_q_heads, head_dim = runner.q.shape
    _, num_kv_heads, _ = runner.k.shape
    cube_num = swa_m11.get_num_cores("cube")
    grid = (cube_num,)

    kind = spec["kind"]
    if kind == "m11":
        causal_mask = swa_m11.get_mask_causal_with_window(128, 128, case.local_window, 0)
        uf = not swa_m11.is_910()
        swa_m11._swa_bwd_dkdv_kernel[grid](
            dk, dv, runner.do, delta, lse, runner.q, runner.k, runner.v,
            bsz, runner.cu_q_lens, runner.cu_kv_lens, runner.scale,
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
            runner.do.stride(0), runner.do.stride(1), runner.do.stride(2),
            delta.stride(0), delta.stride(1),
            lse.stride(0), lse.stride(1),
            runner.q.stride(0), runner.q.stride(1), runner.q.stride(2),
            runner.k.stride(0), runner.k.stride(1), runner.k.stride(2),
            runner.v.stride(0), runner.v.stride(1), runner.v.stride(2),
            causal_mask, causal_mask.shape[0], causal_mask.shape[1],
            True, 0, case.local_window, num_q_heads, num_kv_heads, False, head_dim, head_dim,
            limit_auto_multi_buffer_buffer="no-limit",
            hfusion_enable_multiple_consumer_fusion=True,
            unit_flag=uf,
            limit_auto_multi_buffer_of_local_buffer="no-l0c",
            intra_cache_num=1,
        )
        return ("_swa_bwd_dkdv_kernel",)

    if kind == "m12_splitq":
        causal_band = swa_m12.get_causal_tril_band(128, 128, device=runner.q.device)
        p_sb, p_sh, p_ss, p_sn, p_sd = (
            partial_dk.stride(0), partial_dk.stride(1), partial_dk.stride(2),
            partial_dk.stride(3), partial_dk.stride(4),
        )
        dkdv_kwargs = swa_m12._default_cv_launch_kwargs()
        dkdv_kwargs["intra_cache_num"] = 1
        dkdv_kwargs.pop("inter_cache_num", None)
        swa_m12._swa_m12_causal_dkdv_kernel[grid](
            dk, dv, partial_dk, partial_dv, runner.do, delta, lse, runner.q, runner.k, runner.v, causal_band,
            bsz, runner.cu_q_lens, runner.cu_kv_lens, runner.scale,
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
            p_sb, p_sh, p_ss, p_sn, p_sd,
            runner.do.stride(0), runner.do.stride(1), runner.do.stride(2),
            delta.stride(0), delta.stride(1),
            lse.stride(0), lse.stride(1),
            runner.q.stride(0), runner.q.stride(1), runner.q.stride(2),
            runner.k.stride(0), runner.k.stride(1), runner.k.stride(2),
            runner.v.stride(0), runner.v.stride(1), runner.v.stride(2),
            num_q_heads, num_kv_heads, False, head_dim, head_dim,
            True, swa_m12._DEFAULT_SPLIT_THRESH, swa_m12._MAX_SPLIT_COLS, False,
            **dkdv_kwargs,
        )
        num_vecs = swa_m11.get_num_cores("vector")
        swa_m12._swa_m12_reduce_dkdv[(num_vecs,)](
            dk, dv, partial_dk, partial_dv,
            bsz, runner.cu_q_lens, runner.cu_kv_lens,
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
            p_sb, p_sh, p_ss, p_sn, p_sd,
            num_kv_heads, head_dim, 128, 128, head_dim, cube_num,
            swa_m12._DEFAULT_SPLIT_THRESH, swa_m12._MAX_SPLIT_COLS,
        )
        return ("_swa_m12_causal_dkdv_kernel", "_swa_m12_reduce_dkdv")

    # m12_raw with custom BLOCK_M / BLOCK_N / multibuffer knobs
    knobs = dict(spec["knobs"])
    bm = knobs.pop("BLOCK_M")
    bn = knobs.pop("BLOCK_N")
    causal_band = swa_m12.get_causal_tril_band(bm, bn, device=runner.q.device)
    swa_m12._swa_m12_causal_dkdv_kernel_raw[grid](
        dk, dv, dk, dv, runner.do, delta, lse, runner.q, runner.k, runner.v, causal_band,
        bsz, runner.cu_q_lens, runner.cu_kv_lens, runner.scale,
        dk.stride(0), dk.stride(1), dk.stride(2),
        dv.stride(0), dv.stride(1), dv.stride(2),
        0, 0, 0, 0, 0,
        runner.do.stride(0), runner.do.stride(1), runner.do.stride(2),
        delta.stride(0), delta.stride(1),
        lse.stride(0), lse.stride(1),
        runner.q.stride(0), runner.q.stride(1), runner.q.stride(2),
        runner.k.stride(0), runner.k.stride(1), runner.k.stride(2),
        runner.v.stride(0), runner.v.stride(1), runner.v.stride(2),
        num_q_heads, num_kv_heads, False, head_dim, head_dim,
        bm, bn, False, swa_m12._DEFAULT_SPLIT_THRESH, swa_m12._MAX_SPLIT_COLS, False,
        **knobs,
    )
    return ("_swa_m12_causal_dkdv_kernel_raw",)


def run_occupancy_single(out_dir: Path, case_id: str, vname: str) -> Dict[str, Any]:
    if shutil.which("msprof") is None:
        return {"status": "skipped"}
    pmu_dir = out_dir / "occ" / case_id / vname
    if pmu_dir.exists():
        shutil.rmtree(pmu_dir)
    pmu_dir.mkdir(parents=True, exist_ok=True)
    app_cmd = shlex.join([
        sys.executable, str(Path(__file__).resolve()),
        "--mode", "_occ_one", "--case", case_id, "--variant", vname,
    ])
    cmd = [
        "msprof", "op", "--kernel-name=*_swa_*",
        "--aic-metrics=Occupancy", "--launch-count=8", "--warm-up=0",
        "--replay-mode=kernel", f"--output={pmu_dir}", f"--application={app_cmd}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"status": "error", "error": f"msprof rc={proc.returncode}"}
    bins = sorted(pmu_dir.rglob("visualize_data.bin"))
    if not bins:
        return {"status": "error", "error": "no visualize_data.bin"}
    targets = (
        "_swa_bwd_dkdv_kernel",
        "_swa_m12_causal_dkdv_kernel",
        "_swa_m12_causal_dkdv_kernel_raw",
    )
    for b in bins:
        for s in m11.summarize_occupancy_records(m11.decode_visualize_bin(b), target_kernels=targets):
            return {"status": "ok", **s}
    return {"status": "error", "error": "target kernel not found"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("run", "_occ_one"), default="run")
    parser.add_argument("--case", default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "b64_dkdv_probe")
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    import torch
    import torch_npu

    torch.set_num_threads(4)
    m11._ensure_paths()
    swa_m11 = importlib.import_module("swa_m11")
    swa_m12 = importlib.import_module("swa_m12_causal")
    uf = swa_m12._default_unit_flag()

    if args.mode == "_occ_one":
        case = [c for c in CASES if c.case_id == args.case][0]
        vmap = dict(build_variants(case, uf))
        spec = vmap[args.variant]
        runner, _, lse, delta = prepare_dkdv_inputs(torch, case, swa_m11, swa_m12)
        dk = torch.zeros_like(runner.k)
        dv = torch.zeros_like(runner.v)
        pdk = pdv = None
        if spec["kind"] == "m12_splitq":
            ns = (runner.k.shape[0] + 127) // 128 + swa_m12._MAX_SPLIT_COLS * (swa_m12._MAX_SPLIT_SLICES - 1)
            pdk = torch.empty((1, case.kv_heads, ns, 128, 128), dtype=torch.float32, device=runner.q.device)
            pdv = torch.empty((1, case.kv_heads, ns, 128, 128), dtype=torch.float32, device=runner.q.device)
        launch_dkdv_only(torch, runner, lse, delta, spec, swa_m11, swa_m12, dk, dv, pdk, pdv)
        torch.npu.synchronize()
        return 0

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    read_clock = m11.make_dsmi_clock()
    all_reports = []

    for case in CASES:
        if args.case and args.case not in case.case_id:
            continue
        print(f"\n==================== {case.case_id} (L={case.length}, {case.q_heads}Q/{case.kv_heads}KV) ====================", flush=True)
        runner, _, lse, delta = prepare_dkdv_inputs(torch, case, swa_m11, swa_m12)
        variants = build_variants(case, uf)
        ref_dk = ref_dv = None
        case_rows = []

        for vname, spec in variants:
            dk = torch.zeros_like(runner.k)
            dv = torch.zeros_like(runner.v)
            pdk = pdv = None
            if spec["kind"] == "m12_splitq":
                ns = (runner.k.shape[0] + 127) // 128 + swa_m12._MAX_SPLIT_COLS * (swa_m12._MAX_SPLIT_SLICES - 1)
                pdk = torch.empty((1, case.kv_heads, ns, 128, 128), dtype=torch.float32, device=runner.q.device)
                pdv = torch.empty((1, case.kv_heads, ns, 128, 128), dtype=torch.float32, device=runner.q.device)
            try:
                # 1) Compile + warmup + accuracy vs m11 baseline
                targets = launch_dkdv_only(torch, runner, lse, delta, spec, swa_m11, swa_m12, dk, dv, pdk, pdv)
                torch.npu.synchronize()
                dk_cpu, dv_cpu = dk.detach().cpu(), dv.detach().cpu()
                if ref_dk is None:
                    ref_dk, ref_dv = dk_cpu, dv_cpu
                    acc_dk = {"violations": 0, "max_abs": 0.0}
                    acc_dv = {"violations": 0, "max_abs": 0.0}
                else:
                    acc_dk = m11._tensor_diff_stats(torch, dk_cpu, ref_dk.float())
                    acc_dv = m11._tensor_diff_stats(torch, dv_cpu, ref_dv.float())

                # 2) Unprofiled synchronized wall-clock
                for _ in range(5):
                    launch_dkdv_only(torch, runner, lse, delta, spec, swa_m11, swa_m12, dk, dv, pdk, pdv)
                torch.npu.synchronize()
                wall_us = []
                clks = []
                for _ in range(args.iters):
                    c0 = read_clock()["current_mhz"] if read_clock else 1650
                    t0 = time.perf_counter_ns()
                    launch_dkdv_only(torch, runner, lse, delta, spec, swa_m11, swa_m12, dk, dv, pdk, pdv)
                    torch.npu.synchronize()
                    dt = (time.perf_counter_ns() - t0) / 1000.0
                    c1 = read_clock()["current_mhz"] if read_clock else 1650
                    clks.extend([c0, c1])
                    if c0 == m11.EXPECTED_HEALTHY_MHZ and c1 == m11.EXPECTED_HEALTHY_MHZ:
                        wall_us.append(dt)
                wall_med = statistics.median(wall_us) if wall_us else None

                # 3) PipeUtilization PMU (3 active steps)
                prof_dir = out_dir / "pipe" / case.case_id / vname
                if prof_dir.exists():
                    shutil.rmtree(prof_dir)
                prof_dir.mkdir(parents=True, exist_ok=True)
                exp_cfg = torch_npu.profiler._ExperimentalConfig(
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    l2_cache=False,
                )
                with torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.NPU],
                    schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=3, repeat=1, skip_first=0),
                    experimental_config=exp_cfg,
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(prof_dir)),
                ) as prof:
                    for _ in range(4):
                        launch_dkdv_only(torch, runner, lse, delta, spec, swa_m11, swa_m12, dk, dv, pdk, pdv)
                        torch.npu.synchronize()
                        prof.step()

                csvs = sorted(prof_dir.rglob("kernel_details.csv"))
                rows_p = m11.parse_pipe_utilization_csv(csvs[-1], targets) if csvs else []
                by_k: Dict[str, List[Dict[str, Any]]] = {}
                for r in rows_p:
                    by_k.setdefault(r["kernel"], []).append(r)
                main_k = targets[0]
                act = (by_k.get(main_k) or [])[-3:]
                dur_us = statistics.mean(x["duration_us"] for x in act) if act else None
                red_act = (by_k.get("_swa_m12_reduce_dkdv") or [])[-3:]
                red_us = statistics.mean(x["duration_us"] for x in red_act) if red_act else 0.0
                mac = statistics.mean(x["aic_mac_ratio"] for x in act if x["aic_mac_ratio"] is not None) if act else None
                fix = statistics.mean(x["aic_fixpipe_ratio"] for x in act if x["aic_fixpipe_ratio"] is not None) if act else None
                mte2 = statistics.mean(x["aic_mte2_ratio"] for x in act if x["aic_mte2_ratio"] is not None) if act else None
                vec = statistics.mean(x["aiv_vec_ratio"] for x in act if x["aiv_vec_ratio"] is not None) if act else None
                tot_dev = (dur_us + red_us) if dur_us is not None else None
                mfu = m11.compute_step_mfu(case, None, None, None, dkdv_us=tot_dev)["dkdv_mfu"] if tot_dev else None

                rec = {
                    "variant": vname,
                    "status": "ok",
                    "dk_viol": acc_dk["violations"],
                    "dk_max": acc_dk["max_abs"],
                    "dv_viol": acc_dv["violations"],
                    "dv_max": acc_dv["max_abs"],
                    "wall_med_us": wall_med,
                    "wall_n1650": len(wall_us),
                    "dev_us": dur_us,
                    "reduce_us": red_us,
                    "total_dev_us": tot_dev,
                    "dkdv_mfu": mfu,
                    "mac": mac,
                    "fix": fix,
                    "mte2": mte2,
                    "vec": vec,
                    "obs_mhz": sorted(set(clks)),
                }
                print(
                    f"  [OK ] {vname:20s} | dev={dur_us or 0:6.1f}us (+red={red_us:4.1f}us) | "
                    f"wall={wall_med or 0:6.1f}us | MFU={(mfu or 0)*100:5.2f}% | "
                    f"mac={mac or 0:.3f} fix={fix or 0:.3f} mte2={mte2 or 0:.3f} vec={vec or 0:.3f} | "
                    f"viol=({acc_dk['violations']},{acc_dv['violations']}) max=({acc_dk['max_abs']:.5f},{acc_dv['max_abs']:.5f})",
                    flush=True,
                )
            except Exception as exc:
                err_msg = str(exc).splitlines()[-1] if str(exc) else repr(exc)
                rec = {"variant": vname, "status": "error", "error": err_msg, "traceback": traceback.format_exc()[-1200:]}
                print(f"  [ERR] {vname:20s} | {err_msg}", flush=True)
            case_rows.append(rec)

        # 4) Run Occupancy on L512 & L1024 for baseline + best b64x64 + best b128x64
        occ_summary = {}
        if case.length in (512, 1024):
            occ_targets = ["m11_128x128", "m12_128x128_mbT"]
            if case.length == 1024:
                occ_targets.append("m12_128x128_splitq")
            for prefix in ("b64x64_", "b128x64_"):
                ok_cands = [r for r in case_rows if r["status"] == "ok" and r["variant"].startswith(prefix) and r.get("total_dev_us")]
                if ok_cands:
                    best = min(ok_cands, key=lambda r: r["total_dev_us"])
                    occ_targets.append(best["variant"])
            for vname in occ_targets:
                o = run_occupancy_single(out_dir, case.case_id, vname)
                occ_summary[vname] = o
                if o.get("status") == "ok":
                    print(
                        f"  [OCC] {vname:20s} | max/mean={o.get('cube_max_over_mean', 0):.3f} "
                        f"CV={o.get('cube_cv', 0):.3f} act={o.get('active_cores')}/28 "
                        f"cube_max={o.get('cube_max_us', 0):.1f}us freq={o.get('cur_freq_mhz')}MHz",
                        flush=True,
                    )

        all_reports.append({"case_id": case.case_id, "length": case.length, "rows": case_rows, "occupancy": occ_summary})
        del runner, lse, delta
        gc.collect()
        torch.npu.empty_cache()

    out_json = out_dir / "b64_dkdv_summary.json"
    out_json.write_text(json.dumps({"physical_card": m11.resolve_physical_card(), "cases": all_reports}, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
