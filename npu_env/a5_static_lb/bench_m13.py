"""Milestone M1.3 paired benchmark, accuracy check, and PMU profiler for SWA (+/- Sink).

Compares `swa_m11` against M1.3 routes:
  - G = 0: `swa_m13_s1` (28/28 dual-die Serpentine ZigZag + 3-seg full/partial)
  - G > 0 (G = 4, 16): `swa_m13_s1` (Split-Q), `swa_m13_s2_bn16` (Narrow-Sink BN=16),
    and `swa_m13_s2_bn32` (Narrow-Sink BN=32).

Covers:
  - short: L=1024 (12Q/4KV, W=256/204/170 x G=0/4/16), L=4096 (16Q/8KV, W=1024 x G=0/4/16)
  - long:  L=16384 & L=52000 (16Q/8KV, W=1024/2048 x G=0/4/16) with 3x128MiB L2 flush.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import importlib
import json
import os
from pathlib import Path
import pickle
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_m11 as m11

M13_TARGET_KERNELS = (
    "_swa_m13_fwd_kernel",
    "_swa_m13_bwd_preprocess",
    "_swa_m13_dkdv_kernel",
    "_swa_m13_dkdv_kernel_s2",
    "_swa_m13_reduce_s1_dkdv",
    "_swa_m13_reduce_s2_dkdv",
    "_swa_m13_dq_kernel",
)
ALL_M13_BENCH_KERNELS = m11.SWA_TARGET_KERNELS + M13_TARGET_KERNELS
DEFAULT_IMPLS = ("swa_m11", "swa_m13_s1", "swa_m13_s2_bn16", "swa_m13_s2_bn32")


def build_m13_cases(tier: str = "all", case_filter: Optional[str] = None) -> List[m11.CaseSpec]:
    short_cases: List[m11.CaseSpec] = []
    for w in (256, 204, 170):
        for g in (0, 4, 16):
            pat = "window" if g == 0 else "window_sink"
            cid = f"L1024_W{w}_G{g}"
            short_cases.append(m11.CaseSpec(cid, "short", 1024, 12, 4, 128, pat, g, w))
    for g in (0, 4, 16):
        pat = "window" if g == 0 else "window_sink"
        short_cases.append(m11.CaseSpec(f"L4096_W1024_G{g}", "short", 4096, 16, 8, 128, pat, g, 1024))

    long_cases: List[m11.CaseSpec] = []
    for length in (16384, 52000):
        for w in (1024, 2048):
            for g in (0, 4, 16):
                pat = "window" if g == 0 else "window_sink"
                long_cases.append(m11.CaseSpec(f"L{length}_W{w}_G{g}", "long", length, 16, 8, 128, pat, g, w))

    if tier == "short":
        cases = short_cases
    elif tier == "long":
        cases = long_cases
    elif tier == "all":
        cases = short_cases + long_cases
    else:
        raise ValueError(f"Unsupported tier: {tier}")

    if case_filter:
        tokens = [t.strip() for t in case_filter.split(",") if t.strip()]
        cases = [c for c in cases if any(t in c.case_id for t in tokens)]
    return cases


def resolve_variants(case: m11.CaseSpec, requested_impls: Sequence[str]) -> List[str]:
    """On G=0, s1 and s2 share the exact same 3-segment local SWA path, so collapse duplicates."""
    if case.global_window > 0:
        return list(requested_impls)
    out = []
    added_m13_g0 = False
    for imp in requested_impls:
        if imp.startswith("swa_m13"):
            if not added_m13_g0:
                out.append(imp)
                added_m13_g0 = True
        else:
            out.append(imp)
    return out


def _sink_mode_for_impl(impl_name: str) -> str:
    if impl_name == "swa_m13_s1":
        return "s1"
    if impl_name == "swa_m13_s2_bn16":
        return "s2_bn16"
    if impl_name == "swa_m13_s2_bn32":
        return "s2_bn32"
    raise ValueError(f"Unknown M1.3 impl: {impl_name}")


def load_m13_modules():
    m11._ensure_paths()
    return {
        "swa_m11": importlib.import_module("swa_m11"),
        "swa_m13": importlib.import_module("swa_m13_sink"),
    }


def run_variant_fwd(runner: m11.CaseRunner, impl_name: str, mods: Dict[str, Any]):
    if impl_name == "swa_m11":
        return mods["swa_m11"].swa_fwd_impl(
            runner.q, runner.k, runner.v, runner.cu_q_lens, runner.cu_kv_lens,
            is_causal=True, local_window_size=runner.case.local_window,
            global_window_size=runner.case.global_window,
            softmax_scale=runner.scale, gqa_interleave=False, output_f32=True,
        )
    return mods["swa_m13"].swa_m13_fwd_impl(
        runner.q, runner.k, runner.v, runner.cu_q_lens, runner.cu_kv_lens,
        is_causal=True, local_window_size=runner.case.local_window,
        global_window_size=runner.case.global_window,
        softmax_scale=runner.scale, gqa_interleave=False, output_f32=True,
        sink_mode=_sink_mode_for_impl(impl_name),
    )


def run_variant_bwd(runner: m11.CaseRunner, impl_name: str, mods: Dict[str, Any], o_f32, lse):
    if impl_name == "swa_m11":
        return mods["swa_m11"].swa_bwd_impl(
            runner.do, runner.q, runner.k, runner.v, o_f32, lse,
            runner.cu_q_lens, runner.cu_kv_lens,
            is_causal=True, local_window_size=runner.case.local_window,
            global_window_size=runner.case.global_window,
            softmax_scale=runner.scale, gqa_interleave=False,
        )
    return mods["swa_m13"].swa_m13_bwd_impl(
        runner.do, runner.q, runner.k, runner.v, o_f32, lse,
        runner.cu_q_lens, runner.cu_kv_lens,
        is_causal=True, local_window_size=runner.case.local_window,
        global_window_size=runner.case.global_window,
        softmax_scale=runner.scale, gqa_interleave=False,
        sink_mode=_sink_mode_for_impl(impl_name),
    )


def run_variant_step(torch, runner: m11.CaseRunner, impl_name: str, mods: Dict[str, Any], l2_bufs=None):
    o, lse, o_f32 = run_variant_fwd(runner, impl_name, mods)
    if l2_bufs is not None:
        m11.flush_l2(torch, l2_bufs)
    dq, dk, dv = run_variant_bwd(runner, impl_name, mods, o_f32, lse)
    return o, dq, dk, dv


# ---------------------------------------------------------------------------
# Mode: check
# ---------------------------------------------------------------------------

def run_check_mode(
    torch,
    cases: Sequence[m11.CaseSpec],
    mods: Dict[str, Any],
    requested_impls: Sequence[str],
    full_long_ref: bool,
) -> Dict[str, Any]:
    reports = []
    all_passed = True
    for case in cases:
        variants = resolve_variants(case, requested_impls)
        print(f"\n[CHECK] {case.case_id} (L={case.length}, Hq={case.q_heads}, Hkv={case.kv_heads}, G={case.global_window}, W={case.local_window}, variants={variants})", flush=True)
        runner = m11.CaseRunner(torch, case)
        use_full_ref = case.length <= 4096 or full_long_ref
        if use_full_ref:
            ref_mode = "full_cpu_fp32"
            ref_full = m11.chunked_swa_reference(
                torch, runner.q_cpu, runner.k_cpu, runner.v_cpu, runner.do_cpu,
                case.local_window, case.global_window,
            )
        else:
            ref_mode = "subset_cpu_fp32_plus_ab_diff"
            L = case.length
            q_slices = [(0, 256), (L // 2 - 128, L // 2 + 128), (L - 256, L)]
            if case.global_window == 0:
                kv_slices = [(0, 256), (L // 2 - 128, L // 2 + 128), (L - 256, L)]
            else:
                kv_slices = [(L // 2 - 128, L // 2 + 128), (L - 256, L)]
            ref_sub = m11.subset_swa_reference(
                torch, runner.q_cpu, runner.k_cpu, runner.v_cpu, runner.do_cpu,
                case.local_window, case.global_window, q_slices, kv_slices,
            )

        impl_res: Dict[str, Any] = {}
        first_outs: Dict[str, Tuple[Any, ...]] = {}
        for var in variants:
            a = [x.detach().cpu() for x in run_variant_step(torch, runner, var, mods)]
            b = [x.detach().cpu() for x in run_variant_step(torch, runner, var, mods)]
            first_outs[var] = tuple(a)
            tensor_checks: Dict[str, Any] = {}
            names = ("out", "dq", "dk", "dv")
            if use_full_ref:
                for tname, act, rep, ref_t in zip(names, a, b, ref_full):
                    stats = m11._tensor_diff_stats(torch, act, ref_t)
                    stats["repeat_equal"] = bool(torch.equal(act.view(torch.int16), rep.view(torch.int16)))
                    tensor_checks[tname] = stats
            else:
                for tname, act, rep in zip(names, a, b):
                    total_viol = 0
                    total_elems = 0
                    max_abs = 0.0
                    max_rel = 0.0
                    for beg, end, ref_slice in ref_sub[tname]:
                        s = m11._tensor_diff_stats(torch, act[beg:end], ref_slice)
                        total_viol += s["violations"]
                        total_elems += s["total_elements"]
                        max_abs = max(max_abs, s["max_abs"])
                        max_rel = max(max_rel, s["max_rel"])
                    tensor_checks[tname] = {
                        "violations": total_viol,
                        "total_elements": total_elems,
                        "max_abs": max_abs,
                        "max_rel": max_rel,
                        "repeat_equal": bool(torch.equal(act.view(torch.int16), rep.view(torch.int16))),
                    }

            passed = all(v["violations"] == 0 and v["repeat_equal"] for v in tensor_checks.values())
            all_passed = all_passed and passed
            impl_res[var] = {"passed": passed, "tensors": tensor_checks}
            print(
                f"  [{var:15s}] passed={passed} "
                + " ".join(f"{k}(viol={v['violations']},max={v['max_abs']:.5f},det={v['repeat_equal']})" for k, v in tensor_checks.items()),
                flush=True,
            )

        ab_diff: Dict[str, Any] = {}
        if "swa_m11" in first_outs:
            for var in variants:
                if var == "swa_m11":
                    continue
                pair_diff = {}
                for tname, x_ref, x_new in zip(("out", "dq", "dk", "dv"), first_outs["swa_m11"], first_outs[var]):
                    close = torch.isclose(x_ref.float(), x_new.float(), atol=0.005, rtol=0.005)
                    pair_diff[tname] = {
                        "bitwise_equal": bool(torch.equal(x_ref.view(torch.int16), x_new.view(torch.int16))),
                        "violations": int((~close).sum().item()),
                        "max_abs": float((x_ref.float() - x_new.float()).abs().max().item()),
                    }
                    if pair_diff[tname]["violations"] > 0:
                        all_passed = False
                ab_diff[f"swa_m11_vs_{var}"] = pair_diff

        reports.append({**asdict(case), "ref_mode": ref_mode, "impls": impl_res, "ab_diff": ab_diff})
        del runner
        gc.collect()
        torch.npu.empty_cache()

    return {"passed": all_passed, "cases": reports}


# ---------------------------------------------------------------------------
# Mode: bench
# ---------------------------------------------------------------------------

def run_bench_mode(
    torch,
    cases: Sequence[m11.CaseSpec],
    mods: Dict[str, Any],
    out_dir: Path,
    requested_impls: Sequence[str],
    warmup: int,
    iters: int,
    strict_clock: bool,
    cooldown: float = 0.25,
) -> Dict[str, Any]:
    audit_csv = out_dir / "active_clock.csv"
    sampler_proc = None
    if m11.make_dsmi_clock() is not None:
        sampler_proc = subprocess.Popen(
            [sys.executable, "-u", str(HERE / "bench_m11.py"), "--mode", "_clock_sampler", "--out", str(audit_csv)]
        )
        for _ in range(200):
            if sampler_proc.poll() is not None:
                sampler_proc = None
                break
            if audit_csv.exists() and audit_csv.stat().st_size > 100:
                break
            time.sleep(0.01)

    l2_bufs = m11.alloc_l2_flush_buffers(torch) if any(c.needs_l2_flush for c in cases) else None
    raw_rows: List[Dict[str, Any]] = []
    try:
        for idx, case in enumerate(cases):
            variants = resolve_variants(case, requested_impls)
            if idx % len(variants) > 0:
                rot = idx % len(variants)
                variants = variants[rot:] + variants[:rot]
            print(f"\n[BENCH] {case.case_id} (L={case.length}, l2_flush={case.needs_l2_flush}, variants={variants})", flush=True)
            runner = m11.CaseRunner(torch, case)
            c_warmup = min(warmup, 2) if case.length >= 16384 else warmup
            c_iters = min(iters, 10) if case.length >= 52000 else iters
            flush_bufs = l2_bufs if case.needs_l2_flush else None

            for var in variants:
                for _ in range(c_warmup):
                    run_variant_step(torch, runner, var, mods, flush_bufs)
                torch.npu.synchronize()

            for var in variants:
                samples = []
                for _ in range(c_iters):
                    if flush_bufs is not None:
                        m11.flush_l2(torch, flush_bufs)
                    else:
                        torch.npu.synchronize()
                    t_start_ns = time.time_ns()
                    t0 = time.perf_counter_ns()
                    o, lse, o_f32 = run_variant_fwd(runner, var, mods)
                    torch.npu.synchronize()
                    t1 = time.perf_counter_ns()

                    if flush_bufs is not None:
                        m11.flush_l2(torch, flush_bufs)

                    t2 = time.perf_counter_ns()
                    run_variant_bwd(runner, var, mods, o_f32, lse)
                    torch.npu.synchronize()
                    t3 = time.perf_counter_ns()
                    t_end_ns = time.time_ns()

                    fwd_us = (t1 - t0) / 1000.0
                    bwd_us = (t3 - t2) / 1000.0
                    samples.append({
                        "start_ns": t_start_ns, "end_ns": t_end_ns,
                        "fwd_us": fwd_us, "bwd_us": bwd_us, "step_us": fwd_us + bwd_us,
                    })
                    if case.length >= 16384 and cooldown > 0:
                        time.sleep(cooldown)
                raw_rows.append({"case": case, "impl": var, "samples": samples})
            del runner
            gc.collect()
            torch.npu.empty_cache()
    finally:
        if sampler_proc is not None:
            sampler_proc.terminate()
            sampler_proc.wait()

    readings: List[Dict[str, str]] = []
    stamps: List[int] = []
    if audit_csv.exists():
        with audit_csv.open(encoding="utf-8") as f:
            readings = list(csv.DictReader(f))
        stamps = [(int(v["begin_ns"]) + int(v["end_ns"])) // 2 for v in readings]

    summaries: List[Dict[str, Any]] = []
    for row in raw_rows:
        case = row["case"]
        samples = row["samples"]
        for s in samples:
            s["observed_mhz"] = m11.match_clock_samples(readings, stamps, s["start_ns"], s["end_ns"]) if readings else []
        ok = [s for s in samples if s["observed_mhz"] == [m11.EXPECTED_HEALTHY_MHZ]] if readings else (samples if not strict_clock else [])
        pool = ok if ok else ([] if strict_clock else samples)
        fwd_med = statistics.median(s["fwd_us"] for s in pool) if pool else None
        bwd_med = statistics.median(s["bwd_us"] for s in pool) if pool else None
        step_med = statistics.median(s["step_us"] for s in pool) if pool else None
        mfu = m11.compute_step_mfu(case, fwd_med, bwd_med, step_med)
        observed_set = sorted({m for s in samples for m in s["observed_mhz"]})
        rec = {
            **asdict(case),
            "impl": row["impl"],
            "physical_card": m11.resolve_physical_card(),
            "clock_audit_available": bool(readings),
            "observed_mhz": observed_set,
            "accepted_samples": len(ok),
            "total_samples": len(samples),
            "fwd_median_us": fwd_med,
            "bwd_median_us": bwd_med,
            "step_median_us": step_med,
            **mfu,
            "samples": samples,
        }
        summaries.append(rec)
        print(
            f"  [SUMMARY] {case.case_id} | {row['impl']:16s} | "
            f"fwd={fwd_med or 0:.1f}us bwd={bwd_med or 0:.1f}us step={step_med or 0:.1f}us | "
            f"MFU(fwd={(mfu['fwd_mfu'] or 0)*100:.2f}%, bwd={(mfu['bwd_mfu'] or 0)*100:.2f}%, step={(mfu['step_mfu'] or 0)*100:.2f}%) | "
            f"clock={observed_set} ({len(ok)}/{len(samples)} @1650MHz)",
            flush=True,
        )
    autotune_summary = _summarize_m13_autotune(mods)
    print("\n  [AUTOTUNE WINNERS]", json.dumps(autotune_summary, indent=2), flush=True)
    return {"cases": summaries, "autotune_configs": autotune_summary}


# ---------------------------------------------------------------------------
# Mode: profile
# ---------------------------------------------------------------------------

def _summarize_m13_autotune(mods: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mod_name, mod in mods.items():
        mod_out: Dict[str, Dict[str, Any]] = {}
        for kname in ALL_M13_BENCH_KERNELS:
            kobj = getattr(mod, kname, None)
            if kobj is not None and hasattr(kobj, "configs") and hasattr(kobj, "cache") and kobj.cache:
                mod_out[kname] = {
                    str(k): dict(getattr(cfg, "kwargs", {}))
                    for k, cfg in kobj.cache.items()
                }
        if mod_out:
            summary[mod_name] = mod_out
    return summary


def _export_m13_autotune(mods: Dict[str, Any], path: Path) -> None:
    caches: Dict[str, Dict[Any, Any]] = {}
    for mod_name, mod in mods.items():
        c = {}
        for kname in ALL_M13_BENCH_KERNELS:
            kobj = getattr(mod, kname, None)
            if kobj is not None and hasattr(kobj, "configs") and hasattr(kobj, "cache") and kobj.cache:
                c[kname] = dict(kobj.cache)
        caches[mod_name] = c
    with path.open("wb") as f:
        pickle.dump(caches, f)


def _import_m13_autotune(mods: Dict[str, Any], path: Path) -> None:
    if not path.exists():
        return
    with path.open("rb") as f:
        caches = pickle.load(f)
    for mod_name, c in caches.items():
        mod = mods.get(mod_name)
        if mod is None:
            continue
        for kname, entries in c.items():
            kobj = getattr(mod, kname, None)
            if kobj is not None and hasattr(kobj, "cache"):
                kobj.cache.update(entries)


def run_profile_mode(
    torch,
    cases: Sequence[m11.CaseSpec],
    mods: Dict[str, Any],
    out_dir: Path,
    requested_impls: Sequence[str],
    profile_kind: str,
    save_ttadapter: bool,
) -> Dict[str, Any]:
    import torch_npu

    l2_bufs = m11.alloc_l2_flush_buffers(torch) if any(c.needs_l2_flush for c in cases) else None
    read_clock = m11.make_dsmi_clock()
    pipe_res: Dict[Tuple[str, str], Dict[str, Any]] = {}

    if profile_kind in ("pipe", "both"):
        pipe_root = out_dir / "pipe_utilization"
        pipe_root.mkdir(parents=True, exist_ok=True)
        for case in cases:
            variants = resolve_variants(case, requested_impls)
            runner = m11.CaseRunner(torch, case)
            flush_bufs = l2_bufs if case.needs_l2_flush else None
            for var in variants:
                for _ in range(2):
                    run_variant_step(torch, runner, var, mods, flush_bufs)
            torch.npu.synchronize()

            for var in variants:
                prof_dir = pipe_root / case.case_id / var
                prof_dir.mkdir(parents=True, exist_ok=True)
                targets = m11.SWA_TARGET_KERNELS if var == "swa_m11" else M13_TARGET_KERNELS
                exp_cfg = torch_npu.profiler._ExperimentalConfig(
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    l2_cache=False,
                )
                clocks = []
                with torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                    record_shapes=True,
                    with_stack=False,
                    profile_memory=False,
                    schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=3, repeat=1, skip_first=0),
                    experimental_config=exp_cfg,
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(prof_dir)),
                ) as prof:
                    for step_idx in range(4):
                        if flush_bufs is not None:
                            m11.flush_l2(torch, flush_bufs)
                        if step_idx >= 1 and read_clock:
                            clocks.append(read_clock())
                        with torch.profiler.record_function(f"A5M13/{case.case_id}/{var}"):
                            run_variant_step(torch, runner, var, mods, flush_bufs)
                        torch.npu.synchronize()
                        if step_idx >= 1 and read_clock:
                            clocks.append(read_clock())
                        prof.step()

                csv_files = list(prof_dir.rglob("kernel_details.csv"))
                parsed_rows = m11.parse_pipe_utilization_csv(max(csv_files, key=lambda p: p.stat().st_mtime), targets) if csv_files else []
                by_k: Dict[str, List[Dict[str, Any]]] = {}
                for r in parsed_rows:
                    by_k.setdefault(r["kernel"], []).append(r)
                k_summary: Dict[str, Dict[str, Any]] = {}
                for kname, krows in by_k.items():
                    act = krows[-3:] if len(krows) > 3 else krows
                    def _avg(f):
                        vals = [x[f] for x in act if x[f] is not None]
                        return statistics.mean(vals) if vals else None
                    k_summary[kname] = {
                        "count": len(act),
                        "duration_us": _avg("duration_us"),
                        "aic_mac_ratio": _avg("aic_mac_ratio"),
                        "aic_fixpipe_ratio": _avg("aic_fixpipe_ratio"),
                        "aic_mte2_ratio": _avg("aic_mte2_ratio"),
                        "aiv_vec_ratio": _avg("aiv_vec_ratio"),
                        "block_num": act[-1]["block_num"],
                        "mix_block_num": act[-1]["mix_block_num"],
                    }

                fwd_k = "_swa_fwd_kernel" if var == "swa_m11" else "_swa_m13_fwd_kernel"
                dq_k = "_swa_bwd_dq_kernel" if var == "swa_m11" else "_swa_m13_dq_kernel"
                if var == "swa_m11":
                    dkdv_k = "_swa_bwd_dkdv_kernel"
                elif case.global_window > 0 and var.startswith("swa_m13_s2"):
                    dkdv_k = "_swa_m13_dkdv_kernel_s2"
                else:
                    dkdv_k = "_swa_m13_dkdv_kernel"
                fwd_us = k_summary.get(fwd_k, {}).get("duration_us")
                dq_us = k_summary.get(dq_k, {}).get("duration_us")
                dkdv_us = k_summary.get(dkdv_k, {}).get("duration_us")
                red_k = "_swa_m13_reduce_s1_dkdv" if var == "swa_m13_s1" else "_swa_m13_reduce_s2_dkdv"
                red_us = (k_summary.get(red_k, {}).get("duration_us") or 0.0) if var != "swa_m11" else 0.0
                bwd_us = (dq_us + dkdv_us + red_us) if (dq_us is not None and dkdv_us is not None) else None
                step_us = (fwd_us + bwd_us) if (fwd_us is not None and bwd_us is not None) else None
                mfu = m11.compute_step_mfu(case, fwd_us, bwd_us, step_us, dq_us=dq_us, dkdv_us=dkdv_us)
                obs_mhz = sorted({c["current_mhz"] for c in clocks if c["status"] == 0})
                pipe_res[(case.case_id, var)] = {
                    "kernels": k_summary, "mfu": mfu, "observed_mhz": obs_mhz,
                    "healthy_clock": (obs_mhz == [m11.EXPECTED_HEALTHY_MHZ]) if obs_mhz else None,
                }
                print(
                    f"  [PIPE] {case.case_id} | {var:16s} | "
                    f"fwd={fwd_us or 0:.1f}us dq={dq_us or 0:.1f}us dkdv={dkdv_us or 0:.1f}us red={red_us:.1f}us | "
                    f"dkdv(mac={k_summary.get(dkdv_k, {}).get('aic_mac_ratio')}, "
                    f"fix={k_summary.get(dkdv_k, {}).get('aic_fixpipe_ratio')}, "
                    f"mte2={k_summary.get(dkdv_k, {}).get('aic_mte2_ratio')}, "
                    f"vec={k_summary.get(dkdv_k, {}).get('aiv_vec_ratio')}) | "
                    f"MFU(fwd={(mfu['fwd_mfu'] or 0)*100:.2f}%, dkdv={(mfu['dkdv_mfu'] or 0)*100:.2f}%)",
                    flush=True,
                )
            del runner
            gc.collect()
            torch.npu.empty_cache()

    autotune_pkl = out_dir / "m13_autotune_cache.pkl"
    _export_m13_autotune(mods, autotune_pkl)
    autotune_summary = _summarize_m13_autotune(mods)
    print("\n  [AUTOTUNE WINNERS]", json.dumps(autotune_summary, indent=2), flush=True)

    occ_res: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if profile_kind in ("occupancy", "both") and shutil.which("msprof") is not None:
        for case in cases:
            for var in resolve_variants(case, requested_impls):
                pmu_dir = out_dir / "occupancy" / case.case_id / var
                pmu_dir.mkdir(parents=True, exist_ok=True)
                targets = m11.SWA_TARGET_KERNELS if var == "swa_m11" else M13_TARGET_KERNELS
                app_cmd = shlex.join([
                    sys.executable, str(Path(__file__).resolve()),
                    "--mode", "_occupancy_capture",
                    "--tier", case.tier, "--cases", case.case_id,
                    "--variant", var, "--autotune-cache", str(autotune_pkl),
                ])
                res = {"status": "error", "error": "unrun"}
                for replay in ("kernel", "application"):
                    run_dir = pmu_dir / replay
                    if run_dir.exists():
                        shutil.rmtree(run_dir)
                    run_dir.mkdir(parents=True, exist_ok=True)
                    cmd = [
                        "msprof", "op", "--kernel-name=*_swa_*",
                        "--aic-metrics=Occupancy", "--launch-count=12", "--warm-up=0",
                        f"--replay-mode={replay}", f"--output={run_dir}", f"--application={app_cmd}",
                    ]
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    (run_dir / "stdout.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
                    if proc.returncode != 0:
                        res = {"status": "error", "error": f"msprof exit={proc.returncode}"}
                        continue
                    bins = sorted(run_dir.rglob("visualize_data.bin"))
                    if not bins:
                        res = {"status": "error", "error": "no visualize_data.bin"}
                        continue
                    summaries = {}
                    for b in bins:
                        for s in m11.summarize_occupancy_records(m11.decode_visualize_bin(b), target_kernels=targets):
                            summaries[s["kernel"]] = s
                    if summaries:
                        res = {"status": "ok", "replay_mode": replay, "kernels": summaries}
                        break
                occ_res[(case.case_id, var)] = res
                if res["status"] == "ok":
                    fwd_k = "_swa_fwd_kernel" if var == "swa_m11" else "_swa_m13_fwd_kernel"
                    dq_k = "_swa_bwd_dq_kernel" if var == "swa_m11" else "_swa_m13_dq_kernel"
                    if var == "swa_m11":
                        dkdv_k = "_swa_bwd_dkdv_kernel"
                    elif case.global_window > 0 and var.startswith("swa_m13_s2"):
                        dkdv_k = "_swa_m13_dkdv_kernel_s2"
                    else:
                        dkdv_k = "_swa_m13_dkdv_kernel"
                    parts = []
                    for label, kk in (("fwd", fwd_k), ("dq", dq_k), ("dkdv", dkdv_k)):
                        kd = res["kernels"].get(kk, {})
                        if kd:
                            parts.append(
                                f"{label}(max/mean={kd.get('cube_max_over_mean', 0):.3f},CV={kd.get('cube_cv', 0):.3f},act={kd.get('active_cores')}/28)"
                            )
                    d = res["kernels"].get(dkdv_k, {}) or res["kernels"].get(fwd_k, {})
                    if parts:
                        print(f"  [OCC] {case.case_id} | {var:16s}: " + " | ".join(parts) + f" | freq={d.get('cur_freq_mhz')}MHz", flush=True)

    ttadapter_files: List[str] = []
    if save_ttadapter:
        cache_dir = Path(os.environ.get("TRITON_CACHE_DIR", ""))
        if cache_dir.is_dir():
            dst = out_dir / "ttadapter"
            dst.mkdir(parents=True, exist_ok=True)
            for p in cache_dir.rglob("*"):
                if p.is_file() and (p.suffix in (".ttir", ".ttadapter", ".llir") or "ttadapter" in p.name):
                    if "swa_m13" in str(p):
                        target = dst / f"{p.parent.name}_{p.name}"
                        shutil.copy2(p, target)
                        ttadapter_files.append(str(target))

    combined = []
    for case in cases:
        for var in resolve_variants(case, requested_impls):
            combined.append({
                **asdict(case), "impl": var, "physical_card": m11.resolve_physical_card(),
                "pipe": pipe_res.get((case.case_id, var)),
                "occupancy": occ_res.get((case.case_id, var)),
            })
    return {"cases": combined, "ttadapter_artifacts": ttadapter_files, "autotune_configs": autotune_summary}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("short", "long", "all"), default="short")
    parser.add_argument("--mode", choices=("check", "bench", "profile", "unit", "_occupancy_capture"), default="check")
    parser.add_argument("--impls", default=",".join(DEFAULT_IMPLS), help="Comma-separated: swa_m11,swa_m13_s1,swa_m13_s2_bn16,swa_m13_s2_bn32")
    parser.add_argument("--cases", default=None)
    parser.add_argument("--out", type=Path, default=HERE / "results" / f"m13_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--cooldown", type=float, default=0.5, help="Inter-iteration thermal cooldown (sec) on L>=16384")
    parser.add_argument("--profile-kind", choices=("pipe", "occupancy", "both"), default="both")
    parser.add_argument("--full-long-ref", action="store_true")
    parser.add_argument("--save-ttadapter", action="store_true")
    parser.add_argument("--no-strict-clock", action="store_true")
    parser.add_argument("--variant", default="swa_m13_s2_bn16", help=argparse.SUPPRESS)
    parser.add_argument("--autotune-cache", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.mode == "unit":
        short_c = build_m13_cases("short")
        long_c = build_m13_cases("long")
        assert len(short_c) == 12 and len(long_c) == 12 and len(build_m13_cases("all")) == 24
        assert resolve_variants(short_c[0], DEFAULT_IMPLS) == ["swa_m11", "swa_m13_s1"]
        assert resolve_variants(short_c[1], DEFAULT_IMPLS) == list(DEFAULT_IMPLS)
        print("bench_m13 unit checks passed.")
        return 0

    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(4)
    cases = build_m13_cases(args.tier, args.cases)
    mods = load_m13_modules()
    requested_impls = [x.strip() for x in args.impls.split(",") if x.strip()]

    if args.mode == "_occupancy_capture":
        _import_m13_autotune(mods, args.autotune_cache)
        runner = m11.CaseRunner(torch, cases[0])
        l2_bufs = m11.alloc_l2_flush_buffers(torch) if cases[0].needs_l2_flush else None
        run_variant_step(torch, runner, args.variant, mods, l2_bufs)
        torch.npu.synchronize()
        return 0

    out_dir = args.out.parent if args.out.suffix == ".json" else args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode, "tier": args.tier, "impls": requested_impls,
        "physical_card": m11.resolve_physical_card(),
    }
    try:
        if args.mode == "check":
            res = run_check_mode(torch, cases, mods, requested_impls, args.full_long_ref)
            payload = {**meta, **res}
            rc = 0 if res["passed"] else 1
        elif args.mode == "bench":
            res = run_bench_mode(
                torch, cases, mods, out_dir, requested_impls,
                args.warmup, args.iters, not args.no_strict_clock, cooldown=args.cooldown,
            )
            payload = {**meta, **res}
            rc = 0
        elif args.mode == "profile":
            res = run_profile_mode(torch, cases, mods, out_dir, requested_impls, args.profile_kind, args.save_ttadapter)
            payload = {**meta, **res}
            rc = 0
        else:
            raise ValueError(args.mode)
    except Exception:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        payload = {**meta, "passed": False, "traceback": tb}
        rc = 1

    out_json = args.out if args.out.suffix == ".json" else (out_dir / f"m13_{args.mode}_summary.json")
    m11.write_outputs(out_json, args.mode, payload)
    if args.mode == "bench" and payload.get("cases") and args.out.suffix != ".json":
        src_csv = out_dir / "m11_bench_summary.csv"
        dst_csv = out_dir / "m13_bench_summary.csv"
        if src_csv.exists():
            src_csv.replace(dst_csv)
    print(f"\nSaved M1.3 {args.mode} results to {args.out}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
