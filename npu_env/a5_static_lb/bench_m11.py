"""Milestone M1.1 paired benchmark, accuracy check, and PMU profiler for A5 SWA.

Compares unmodified native `mojo_opset` A5 `swa.py` against `swa_m11.py`
(and optionally `flex_attention.py` on L=1024/4096) on Ascend950PR_9579.

Notes on causal invocation with unmodified `swa.py`:
  Native `swa_fwd_impl` converts `global_window_size=None` to `0` before
  calling `_swa_fwd_kernel`, which causes `_swa_split_blocks` (checking
  `GLOBAL_WINDOW_SIZE is None and LOCAL_WINDOW_SIZE is None`) to process zero
  blocks when `local_window_size=None`. Passing `local_window_size=L` and
  `global_window_size=0` produces exact pure causal attention `(q >= k)` on
  both unmodified `swa.py` and `swa_m11.py` without modifying `mojo_opset/`.
"""
from __future__ import annotations

import argparse
import bisect
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MOJO_ROOT = ROOT / "mojo_opset"
PEAK_TFLOPS_BF16 = 378.0
EXPECTED_HEALTHY_MHZ = 1650
NUM_CUBE_CORES = 28
# 128 MiB per tensor -> 384 MiB total read+write traffic per vector add (>112/128 MiB L2)
L2_FLUSH_ELEMS = 32 * 1024 * 1024
L2_FLUSH_REPEATS = 3

SWA_TARGET_KERNELS = (
    "_swa_fwd_kernel",
    "_swa_bwd_preprocess",
    "_swa_bwd_dkdv_kernel",
    "_swa_bwd_dq_kernel",
)
FLEX_TARGET_KERNELS = (
    "flex_attention_kernel",
    "flex_attention_backward_dq_kernel",
    "flex_attention_backward_dkdv_kernel",
    "flex_attention_backward_dkdv_kernel_tasklist",
)


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    tier: str
    length: int
    q_heads: int
    kv_heads: int
    head_dim: int
    pattern: str  # "causal" | "window" | "window_sink"
    global_window: int
    local_window: int

    @property
    def is_causal(self) -> bool:
        return True

    @property
    def needs_l2_flush(self) -> bool:
        return self.length >= 16384


def build_cases(tier: str = "all", case_filter: Optional[str] = None) -> List[CaseSpec]:
    short_cases = [
        CaseSpec("L1024_causal", "short", 1024, 12, 4, 128, "causal", 0, 1024),
        CaseSpec("L1024_window_W256", "short", 1024, 12, 4, 128, "window", 0, 256),
        CaseSpec("L1024_window_W204", "short", 1024, 12, 4, 128, "window", 0, 204),
        CaseSpec("L1024_window_W170", "short", 1024, 12, 4, 128, "window", 0, 170),
        CaseSpec("L1024_sink_G4_W256", "short", 1024, 12, 4, 128, "window_sink", 4, 256),
        CaseSpec("L1024_sink_G4_W204", "short", 1024, 12, 4, 128, "window_sink", 4, 204),
        CaseSpec("L1024_sink_G4_W170", "short", 1024, 12, 4, 128, "window_sink", 4, 170),
        CaseSpec("L4096_causal", "short", 4096, 16, 8, 128, "causal", 0, 4096),
        CaseSpec("L4096_window_W1024", "short", 4096, 16, 8, 128, "window", 0, 1024),
        CaseSpec("L4096_sink_G4_W1024", "short", 4096, 16, 8, 128, "window_sink", 4, 1024),
    ]
    long_cases = [
        CaseSpec("L16384_causal", "long", 16384, 16, 8, 128, "causal", 0, 16384),
        CaseSpec("L16384_window_W1024", "long", 16384, 16, 8, 128, "window", 0, 1024),
        CaseSpec("L16384_sink_G4_W1024", "long", 16384, 16, 8, 128, "window_sink", 4, 1024),
        CaseSpec("L52000_causal", "long", 52000, 16, 8, 128, "causal", 0, 52000),
        CaseSpec("L52000_window_W1024", "long", 52000, 16, 8, 128, "window", 0, 1024),
        CaseSpec("L52000_sink_G4_W1024", "long", 52000, 16, 8, 128, "window_sink", 4, 1024),
    ]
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


def exact_valid_elements(
    length: int,
    is_causal: bool = True,
    global_window: Optional[int] = 0,
    local_window: Optional[int] = None,
) -> int:
    """Exact count of True entries in (q >= k) & ((k < G) | (q - k <= W))."""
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


def compute_mfu_from_duration(
    n_valid: int,
    q_heads: int,
    head_dim: int,
    hde_multiplier: int,
    duration_us: Optional[float],
    peak_tflops: float = PEAK_TFLOPS_BF16,
) -> Optional[float]:
    if duration_us is None or duration_us <= 0:
        return None
    flops = float(hde_multiplier) * float(q_heads) * float(n_valid) * float(head_dim)
    return flops / (duration_us * 1e-6) / (peak_tflops * 1e12)


def compute_step_mfu(
    case: CaseSpec,
    fwd_us: Optional[float],
    bwd_us: Optional[float],
    step_us: Optional[float],
    dq_us: Optional[float] = None,
    dkdv_us: Optional[float] = None,
) -> Dict[str, Any]:
    n_valid = exact_valid_elements(case.length, case.is_causal, case.global_window, case.local_window)
    base_hde = case.q_heads * n_valid * case.head_dim
    return {
        "n_valid_elements": n_valid,
        "fwd_flops_t": 4.0 * base_hde / 1e12,
        "dq_flops_t": 6.0 * base_hde / 1e12,
        "dkdv_flops_t": 8.0 * base_hde / 1e12,
        "bwd_flops_t": 14.0 * base_hde / 1e12,
        "step_flops_t": 18.0 * base_hde / 1e12,
        "fwd_mfu": compute_mfu_from_duration(n_valid, case.q_heads, case.head_dim, 4, fwd_us),
        "dq_mfu": compute_mfu_from_duration(n_valid, case.q_heads, case.head_dim, 6, dq_us),
        "dkdv_mfu": compute_mfu_from_duration(n_valid, case.q_heads, case.head_dim, 8, dkdv_us),
        "bwd_mfu": compute_mfu_from_duration(n_valid, case.q_heads, case.head_dim, 14, bwd_us),
        "step_mfu": compute_mfu_from_duration(n_valid, case.q_heads, case.head_dim, 18, step_us),
    }


def decode_visualize_bin(path: Path) -> List[Dict[str, Any]]:
    """Decode MindStudio msprof `visualize_data.bin` records."""
    data = path.read_bytes()
    offset = 0
    records = []
    while offset < len(data):
        if len(data) - offset < 12:
            raise ValueError(f"Truncated profiler header at {offset} in {path}")
        size, tag, marker = struct.unpack_from("<QHH", data, offset)
        offset += 12
        if marker != 0x5A5A or size < 1 or size > len(data) - offset:
            raise ValueError(f"Unexpected profiler framing at {offset - 12} in {path}")
        payload = data[offset : offset + size]
        json_bytes = payload.rstrip(b"\0")
        if size % 4 or len(payload) - len(json_bytes) > 3:
            raise ValueError(f"Unexpected JSON alignment padding in {path}")
        records.append({"tag": tag, "data": json.loads(json_bytes)})
        offset += size
    return records


def summarize_occupancy_records(
    records: Sequence[Dict[str, Any]],
    target_kernels: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Extract 28-core Cube/Vector occupancy metrics from decoded records."""
    summaries = []
    for rec in records:
        info = rec.get("data")
        if not isinstance(info, dict):
            continue
        detail = info.get("mix_block_detail", {})
        rows = detail.get("row")
        if not rows:
            continue
        raw_name = str(info.get("name", ""))
        base_name = raw_name.removesuffix("_mix_aic").removesuffix("_mix_aiv")
        if target_kernels and base_name not in target_kernels:
            continue
        head_name = detail.get("head_name", [])
        expected = ["Block ID", "Cube0 Duration (μs)", "Vector0 Duration (μs)", "Vector1 Duration (μs)"]
        if head_name != expected:
            raise ValueError(f"Unexpected occupancy columns: {head_name}")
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
        active_thresh = max(2.0, 0.05 * c_max)
        active_work = sum(1 for x in cube_us if x > active_thresh)
        active_nonzero = sum(1 for x in cube_us if x > 0.0)
        mhz = int(info.get("cur_freq", 0))
        summaries.append(
            {
                "kernel": base_name,
                "raw_name": raw_name,
                "device_id": info.get("device_id"),
                "cur_freq_mhz": mhz,
                "healthy_clock": mhz == EXPECTED_HEALTHY_MHZ,
                "block_dim": int(info.get("block_dim", len(cores))),
                "task_us": float(info.get("duration", 0.0)),
                "cube_min_us": c_min,
                "cube_mean_us": c_mean,
                "cube_max_us": c_max,
                "cube_max_over_mean": (c_max / c_mean) if c_mean > 0 else None,
                "cube_cv": c_cv,
                "vec_mean_us": v_mean,
                "vec_max_us": v_max,
                "vec_max_over_mean": (v_max / v_mean) if v_mean > 0 else None,
                "active_cores": active_work,
                "active_nonzero": active_nonzero,
                "total_cores": len(cores),
                "cube_us_per_core": cube_us,
            }
        )
    return summaries


def parse_pipe_utilization_csv(
    csv_path: Path,
    target_kernels: Sequence[str] = SWA_TARGET_KERNELS + FLEX_TARGET_KERNELS,
) -> List[Dict[str, Any]]:
    """Parse CANN 9.1 `kernel_details.csv` PipeUtilization rows."""
    rows: List[Dict[str, Any]] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            raw_name = str(r.get("Name", "")).strip()
            base_name = raw_name.removesuffix("_mix_aic").removesuffix("_mix_aiv")
            if not any(t == base_name or t in base_name for t in target_kernels):
                continue

            def _flt(key: str) -> Optional[float]:
                val = r.get(key)
                if val is None or val == "" or val == "N/A":
                    return None
                return float(str(val).strip())

            def _int(key: str) -> Optional[int]:
                val = r.get(key)
                if val is None or val == "" or val == "N/A":
                    return None
                return int(float(str(val).strip()))

            rows.append(
                {
                    "kernel": base_name,
                    "raw_name": raw_name,
                    "device_id": r.get("Device_id"),
                    "start_us": _flt("Start Time(us)"),
                    "duration_us": _flt("Duration(us)"),
                    "wait_us": _flt("Wait Time(us)"),
                    "block_num": _int("Block Num"),
                    "mix_block_num": _int("Mix Block Num"),
                    "aicore_time_us": _flt("aicore_time(us)"),
                    "aiv_time_us": _flt("aiv_time(us)"),
                    "aic_mac_ratio": _flt("aic_mac_ratio"),
                    "aic_fixpipe_ratio": _flt("aic_fixpipe_ratio"),
                    "aic_mte1_ratio": _flt("aic_mte1_ratio"),
                    "aic_mte2_ratio": _flt("aic_mte2_ratio"),
                    "aiv_vec_ratio": _flt("aiv_vec_ratio"),
                    "aiv_mte2_ratio": _flt("aiv_mte2_ratio"),
                    "cube_utilization_pct": _flt("cube_utilization(%)"),
                }
            )
    rows.sort(key=lambda x: x["start_us"] if x["start_us"] is not None else 0.0)
    return rows


# ---------------------------------------------------------------------------
# DSMI Active Clock Audit
# ---------------------------------------------------------------------------

def resolve_physical_card() -> Optional[int]:
    for key in ("NPU_PREFLIGHT_DEVICE", "ASCEND_RT_VISIBLE_DEVICES"):
        val = os.environ.get(key, "").strip()
        if val and val.isdigit():
            return int(val)
    return None


def make_dsmi_clock():
    import ctypes as c

    card = resolve_physical_card()
    dsmi_path = "/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so"
    if card is None or not os.path.exists(dsmi_path):
        return None

    class CoreClock(c.Structure):
        _fields_ = [("rated", c.c_uint), ("current", c.c_uint)]

    lib = c.CDLL(dsmi_path)
    logical = c.c_uint()
    rc = lib.dsmi_get_logicid_from_phyid(card, c.byref(logical))
    physical = c.c_uint()
    inv = lib.dsmi_get_phyid_from_logicid(logical, c.byref(physical))
    if rc or inv or physical.value != card:
        raise RuntimeError(f"DSMI mapping failed for card {card}: rc={rc}, inv={inv}, phy={physical.value}")

    def read_clock() -> Dict[str, Any]:
        freq = CoreClock()
        status = lib.dsmi_get_aicore_info(logical, c.byref(freq))
        return {
            "physical_card": card,
            "logical_driver_id": logical.value,
            "time_ns": time.time_ns(),
            "status": int(status),
            "rated_mhz": int(freq.rated),
            "current_mhz": int(freq.current),
        }

    return read_clock


def run_clock_sampler_loop(out_csv: Path) -> int:
    import signal

    read_clock = make_dsmi_clock()
    if read_clock is None:
        return 2
    running = True

    def stop(*_args):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with out_csv.open("w", buffering=1, newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("begin_ns", "end_ns", "physical_card", "status", "current_mhz"))
        while running:
            begin_ns = time.time_ns()
            r = read_clock()
            writer.writerow((begin_ns, r["time_ns"], r["physical_card"], r["status"], r["current_mhz"]))
            time.sleep(0.0005)
    return 0


def match_clock_samples(
    readings: Sequence[Dict[str, str]],
    stamps: Sequence[int],
    start_ns: int,
    end_ns: int,
) -> List[int]:
    if not readings:
        return []
    left = bisect.bisect_left(stamps, start_ns)
    right = bisect.bisect_right(stamps, end_ns)
    if left == right:
        if left == 0 or right == len(stamps):
            return []
        if start_ns - stamps[left - 1] > 4_000_000 or stamps[right] - end_ns > 4_000_000:
            return []
        left -= 1
        right += 1
    return sorted({int(v["current_mhz"]) if int(v["status"]) == 0 else -1 for v in readings[left:right]})


# ---------------------------------------------------------------------------
# CPU Reference Math (Torch)
# ---------------------------------------------------------------------------

def _window_mask_chunk(
    torch,
    q_start: int,
    q_end: int,
    k_indices,
    local_window: Optional[int],
    global_window: Optional[int],
):
    q_arange = torch.arange(q_start, q_end, device=k_indices.device)[:, None]
    k_row = k_indices[None, :]
    causal = q_arange >= k_row
    if local_window is None and (global_window is None or global_window <= 0):
        return causal
    local_mask = (q_arange <= k_row + local_window) if local_window is not None else False
    global_mask = (k_row < global_window) if (global_window is not None and global_window > 0) else False
    return causal & (local_mask | global_mask)


def _active_kv_slice(
    torch,
    q_start: int,
    q_end: int,
    kv_len: int,
    local_window: Optional[int],
    global_window: Optional[int],
):
    """Return sorted 1D tensor of active KV indices for query chunk [q_start, q_end)."""
    g = 0 if global_window is None else max(0, min(int(global_window), kv_len))
    if local_window is None or local_window >= q_end - 1:
        return torch.arange(0, min(kv_len, q_end), dtype=torch.long)
    local_beg = max(g, q_start - int(local_window))
    local_end = min(kv_len, q_end)
    if local_beg <= g:
        return torch.arange(0, local_end, dtype=torch.long)
    parts = []
    if g > 0:
        parts.append(torch.arange(0, g, dtype=torch.long))
    if local_beg < local_end:
        parts.append(torch.arange(local_beg, local_end, dtype=torch.long))
    return torch.cat(parts) if parts else torch.empty(0, dtype=torch.long)


def chunked_swa_reference(
    torch,
    q,  # [L, Hq, D]
    k,  # [L, Hkv, D]
    v,  # [L, Hkv, D]
    grad_out,  # [L, Hq, D]
    local_window: Optional[int],
    global_window: Optional[int],
    chunk_size: int = 256,
):
    """Exact CPU FP32 analytic forward+backward reference with active-KV slicing.

    Uses contiguous GQA grouping (gqa_interleave=False). Computes softmax and
    gradients in FP32, casting P and dS to BF16 before GEMM only? No — pure FP32
    analytic reference matching `flex_study/masks.py::chunked_reference`.
    """
    with torch.no_grad():
        qf = q.detach().cpu().float()
        kf = k.detach().cpu().float()
        vf = v.detach().cpu().float()
        dof = grad_out.detach().cpu().float()
        seq_len, hq, dim = qf.shape
        hkv = kf.shape[1]
        group = hq // hkv
        scale = dim ** -0.5

        ke = kf.repeat_interleave(group, dim=1)  # [L, Hq, D]
        ve = vf.repeat_interleave(group, dim=1)
        out = torch.empty_like(qf)
        dq = torch.empty_like(qf)
        dk_exp = torch.zeros_like(ke)
        dv_exp = torch.zeros_like(ve)

        for qb in range(0, seq_len, chunk_size):
            qe = min(qb + chunk_size, seq_len)
            kv_idx = _active_kv_slice(torch, qb, qe, seq_len, local_window, global_window)
            q_c = qf[qb:qe].permute(1, 0, 2)  # [Hq, C, D]
            do_c = dof[qb:qe].permute(1, 0, 2)
            k_c = ke[kv_idx].permute(1, 0, 2)  # [Hq, K_act, D]
            v_c = ve[kv_idx].permute(1, 0, 2)

            mask = _window_mask_chunk(torch, qb, qe, kv_idx, local_window, global_window)
            scores = torch.bmm(q_c, k_c.transpose(-1, -2)) * scale
            p = scores.masked_fill(~mask.unsqueeze(0), float("-inf")).softmax(-1)
            o_c = torch.bmm(p, v_c)
            out[qb:qe] = o_c.permute(1, 0, 2)

            dp = torch.bmm(do_c, v_c.transpose(-1, -2))
            delta = (p * dp).sum(dim=-1, keepdim=True)
            ds = p * (dp - delta) * scale
            dq[qb:qe] = torch.bmm(ds, k_c).permute(1, 0, 2)

            dv_c = torch.bmm(p.transpose(-1, -2), do_c).permute(1, 0, 2)
            dk_c = torch.bmm(ds.transpose(-1, -2), q_c).permute(1, 0, 2)
            dv_exp[kv_idx] += dv_c
            dk_exp[kv_idx] += dk_c

        dk = dk_exp.reshape(seq_len, hkv, group, dim).sum(dim=2)
        dv = dv_exp.reshape(seq_len, hkv, group, dim).sum(dim=2)
        return out, dq, dk, dv


def subset_swa_reference(
    torch,
    q,
    k,
    v,
    grad_out,
    local_window: Optional[int],
    global_window: Optional[int],
    q_slices: Sequence[Tuple[int, int]],
    kv_slices: Sequence[Tuple[int, int]],
    chunk_size: int = 256,
) -> Dict[str, List[Tuple[int, int, Any]]]:
    """Exact FP32 subset reference for long sequences (e.g. L=16K/52K).

    For each Q slice [qb, qe), computes exact `out[qb:qe]` and `dq[qb:qe]`
    against all active keys in [0, qe).
    For each KV slice [kb, ke), computes exact `dk[kb:ke]` and `dv[kb:ke]`
    across all queries that can attend to [kb, ke), computing each query's
    exact softmax probabilities over its full active key set.
    """
    with torch.no_grad():
        qf = q.detach().cpu().float()
        kf = k.detach().cpu().float()
        vf = v.detach().cpu().float()
        dof = grad_out.detach().cpu().float()
        seq_len, hq, dim = qf.shape
        hkv = kf.shape[1]
        group = hq // hkv
        scale = dim ** -0.5

        ke = kf.repeat_interleave(group, dim=1)
        ve = vf.repeat_interleave(group, dim=1)

        out_refs = []
        dq_refs = []
        for qb, qe in q_slices:
            kv_idx = _active_kv_slice(torch, qb, qe, seq_len, local_window, global_window)
            q_c = qf[qb:qe].permute(1, 0, 2)
            do_c = dof[qb:qe].permute(1, 0, 2)
            k_c = ke[kv_idx].permute(1, 0, 2)
            v_c = ve[kv_idx].permute(1, 0, 2)
            mask = _window_mask_chunk(torch, qb, qe, kv_idx, local_window, global_window)
            scores = torch.bmm(q_c, k_c.transpose(-1, -2)) * scale
            p = scores.masked_fill(~mask.unsqueeze(0), float("-inf")).softmax(-1)
            o_c = torch.bmm(p, v_c)
            dp = torch.bmm(do_c, v_c.transpose(-1, -2))
            delta = (p * dp).sum(dim=-1, keepdim=True)
            ds = p * (dp - delta) * scale
            dq_c = torch.bmm(ds, k_c)
            out_refs.append((qb, qe, o_c.permute(1, 0, 2)))
            dq_refs.append((qb, qe, dq_c.permute(1, 0, 2)))

        dk_refs = []
        dv_refs = []
        g = 0 if global_window is None else max(0, int(global_window))
        for kb, ke_idx in kv_slices:
            width = ke_idx - kb
            dk_acc = torch.zeros((width, hq, dim), dtype=torch.float32)
            dv_acc = torch.zeros((width, hq, dim), dtype=torch.float32)
            q_min = kb
            if kb < g or local_window is None or local_window >= seq_len - 1:
                q_max = seq_len
            else:
                q_max = min(seq_len, ke_idx + int(local_window))

            for qb in range(q_min, q_max, chunk_size):
                qe = min(qb + chunk_size, q_max)
                kv_idx = _active_kv_slice(torch, qb, qe, seq_len, local_window, global_window)
                # Ensure target_k columns present in kv_idx
                in_slice = (kv_idx >= kb) & (kv_idx < ke_idx)
                if not in_slice.any():
                    continue
                q_c = qf[qb:qe].permute(1, 0, 2)
                do_c = dof[qb:qe].permute(1, 0, 2)
                k_c = ke[kv_idx].permute(1, 0, 2)
                v_c = ve[kv_idx].permute(1, 0, 2)
                mask = _window_mask_chunk(torch, qb, qe, kv_idx, local_window, global_window)
                scores = torch.bmm(q_c, k_c.transpose(-1, -2)) * scale
                p = scores.masked_fill(~mask.unsqueeze(0), float("-inf")).softmax(-1)
                dp = torch.bmm(do_c, v_c.transpose(-1, -2))
                delta = (p * dp).sum(dim=-1, keepdim=True)
                ds = p * (dp - delta) * scale

                local_cols = kv_idx[in_slice] - kb
                p_sub = p[:, :, in_slice]
                ds_sub = ds[:, :, in_slice]
                dv_acc[local_cols] += torch.bmm(p_sub.transpose(-1, -2), do_c).permute(1, 0, 2)
                dk_acc[local_cols] += torch.bmm(ds_sub.transpose(-1, -2), q_c).permute(1, 0, 2)

            dk_refs.append((kb, ke_idx, dk_acc.reshape(width, hkv, group, dim).sum(dim=2)))
            dv_refs.append((kb, ke_idx, dv_acc.reshape(width, hkv, group, dim).sum(dim=2)))

        return {"out": out_refs, "dq": dq_refs, "dk": dk_refs, "dv": dv_refs}


# ---------------------------------------------------------------------------
# Backend Loaders & Runners
# ---------------------------------------------------------------------------

def _ensure_paths():
    for p in (str(HERE), str(MOJO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_impls(impl_names: Sequence[str]):
    _ensure_paths()
    impls: Dict[str, Any] = {}
    for name in impl_names:
        if name == "swa_native":
            impls[name] = importlib.import_module("mojo_opset.backends.ttx.kernels.npu.a5.swa")
        elif name == "swa_m11":
            impls[name] = importlib.import_module("swa_m11")
        elif name == "flex_native":
            impls[name] = importlib.import_module("mojo_opset.backends.ttx.kernels.npu.a5.flex_attention")
        else:
            raise ValueError(f"Unknown impl: {name}")
    return impls


class CaseRunner:
    def __init__(self, torch, case: CaseSpec, device: str = "npu:0", seed: int = 0):
        self.torch = torch
        self.case = case
        self.device = device
        gen = torch.Generator().manual_seed(seed)

        def sample(heads: int):
            return torch.randn(case.length, heads, case.head_dim, generator=gen).bfloat16()

        self.q_cpu = sample(case.q_heads)
        self.k_cpu = sample(case.kv_heads)
        self.v_cpu = sample(case.kv_heads)
        self.do_cpu = sample(case.q_heads) / math.sqrt(case.head_dim)

        self.q = self.q_cpu.to(device).contiguous()
        self.k = self.k_cpu.to(device).contiguous()
        self.v = self.v_cpu.to(device).contiguous()
        self.do = self.do_cpu.to(device).contiguous()
        self.cu_q_lens = torch.tensor([0, case.length], dtype=torch.int32, device=device)
        self.cu_kv_lens = torch.tensor([0, case.length], dtype=torch.int32, device=device)
        self.scale = 1.0 / math.sqrt(case.head_dim)

        # Precompute BHSD views for optional flex_attention baseline
        self.q_bhsd = self.q.transpose(0, 1).unsqueeze(0).contiguous()
        self.k_bhsd = self.k.transpose(0, 1).unsqueeze(0).contiguous()
        self.v_bhsd = self.v.transpose(0, 1).unsqueeze(0).contiguous()
        self.do_bhsd = self.do.transpose(0, 1).unsqueeze(0).contiguous()
        self._flex_bm_cache: Dict[int, Any] = {}

    def get_flex_block_mask(self, flex_mod):
        key = id(flex_mod)
        if key in self._flex_bm_cache:
            return self._flex_bm_cache[key]
        L = self.case.length
        G = self.case.global_window
        W = self.case.local_window
        if self.case.pattern == "causal":
            def rule(b, h, q, k):
                return q >= k
        elif self.case.pattern == "window":
            def rule(b, h, q, k):
                return (q >= k) & (q - k <= W)
        elif self.case.pattern == "window_sink":
            def rule(b, h, q, k):
                return (q >= k) & ((q - k <= W) | (k < G))
        else:
            raise ValueError(self.case.pattern)
        bm = flex_mod.create_block_mask_patched(
            rule, B=1, H=1, Q_LEN=L, KV_LEN=L, device=self.device, BLOCK_SIZE=128
        )
        self._flex_bm_cache[key] = bm
        return bm

    def run_fwd(self, impl_name: str, mod):
        if impl_name == "flex_native":
            bm = self.get_flex_block_mask(mod)
            o, lse = mod.flex_attention_fwd_impl(self.q_bhsd, self.k_bhsd, self.v_bhsd, bm, self.scale)
            return o, lse, o, bm
        o, lse, o_f32 = mod.swa_fwd_impl(
            self.q,
            self.k,
            self.v,
            self.cu_q_lens,
            self.cu_kv_lens,
            is_causal=True,
            local_window_size=self.case.local_window,
            global_window_size=self.case.global_window,
            softmax_scale=self.scale,
            gqa_interleave=False,
            output_f32=True,
        )
        return o, lse, o_f32, None

    def run_bwd(self, impl_name: str, mod, o_for_bwd, lse, bm=None):
        if impl_name == "flex_native":
            dq, dk, dv = mod.flex_attention_bwd_impl(
                self.do_bhsd, self.q_bhsd, self.k_bhsd, self.v_bhsd, o_for_bwd, lse, bm, self.scale
            )
            return dq, dk, dv
        return mod.swa_bwd_impl(
            self.do,
            self.q,
            self.k,
            self.v,
            o_for_bwd,
            lse,
            self.cu_q_lens,
            self.cu_kv_lens,
            is_causal=True,
            local_window_size=self.case.local_window,
            global_window_size=self.case.global_window,
            softmax_scale=self.scale,
            gqa_interleave=False,
        )

    def run_step(self, impl_name: str, mod, l2_bufs=None):
        o, lse, o_for_bwd, bm = self.run_fwd(impl_name, mod)
        if l2_bufs is not None:
            flush_l2(self.torch, l2_bufs)
        dq, dk, dv = self.run_bwd(impl_name, mod, o_for_bwd, lse, bm)
        if impl_name == "flex_native":
            o = o.squeeze(0).transpose(0, 1).contiguous()
            dq = dq.squeeze(0).transpose(0, 1).contiguous()
            dk = dk.squeeze(0).transpose(0, 1).contiguous()
            dv = dv.squeeze(0).transpose(0, 1).contiguous()
        return o, dq, dk, dv


def alloc_l2_flush_buffers(torch, device: str = "npu:0"):
    a = torch.ones(L2_FLUSH_ELEMS, dtype=torch.float32, device=device)
    b = torch.ones(L2_FLUSH_ELEMS, dtype=torch.float32, device=device)
    c = torch.empty(L2_FLUSH_ELEMS, dtype=torch.float32, device=device)
    torch.npu.synchronize()
    return (a, b, c)


def flush_l2(torch, bufs) -> None:
    a, b, c = bufs
    for _ in range(L2_FLUSH_REPEATS):
        torch.add(a, b, out=c)
    torch.npu.synchronize()


# ---------------------------------------------------------------------------
# Mode: check (Accuracy + Bitwise Determinism + Multi-Window Cache Check)
# ---------------------------------------------------------------------------

def _tensor_diff_stats(torch, actual_cpu, ref_fp32) -> Dict[str, Any]:
    diff = (actual_cpu.float() - ref_fp32).abs()
    good = torch.isclose(actual_cpu.float(), ref_fp32, atol=0.005, rtol=0.005)
    denom = ref_fp32.abs().clamp(min=1e-6)
    return {
        "violations": int((~good).sum().item()),
        "total_elements": int(actual_cpu.numel()),
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "max_rel": float((diff / denom).max().item()),
    }


def run_cache_sweep_check(torch, impls: Dict[str, Any], rounds: int = 4, run_kernels: bool = True) -> Dict[str, Any]:
    """Verify multi-window cache hit rate on W=256/204/170 x G=0/4."""
    windows = [(0, 256), (0, 204), (0, 170), (4, 256), (4, 204), (4, 170)]
    results: Dict[str, Any] = {}
    if run_kernels:
        runner = CaseRunner(torch, CaseSpec("L1024_sweep", "short", 1024, 12, 4, 128, "window", 0, 256))

    for impl_name in ("swa_native", "swa_m11"):
        if impl_name not in impls:
            continue
        mod = impls[impl_name]
        if hasattr(mod, "clear_mask_cache"):
            mod.clear_mask_cache()
        else:
            mod._COMPRESSED_MASK = None
            mod._GLOBAL_WINDOW_SIZE = None
            mod._LOCAL_WINDOW_SIZE = None

        round_times_us: List[float] = []
        native_hits = 0
        native_misses = 0
        for r in range(rounds):
            torch.npu.synchronize()
            t0 = time.perf_counter_ns()
            for gw, lw in windows:
                if impl_name == "swa_native":
                    hit = (
                        mod._GLOBAL_WINDOW_SIZE == gw
                        and mod._LOCAL_WINDOW_SIZE == lw
                        and mod._BLOCK_M == 128
                        and mod._BLOCK_N == 128
                        and mod._COMPRESSED_MASK is not None
                    )
                    if r > 0:
                        if hit:
                            native_hits += 1
                        else:
                            native_misses += 1
                if run_kernels:
                    mod.swa_fwd_impl(
                        runner.q, runner.k, runner.v, runner.cu_q_lens, runner.cu_kv_lens,
                        is_causal=True, local_window_size=lw, global_window_size=gw,
                        softmax_scale=runner.scale, gqa_interleave=False, output_f32=True,
                    )
                else:
                    mod.get_mask_causal_with_window(128, 128, lw, gw, device="npu")
            torch.npu.synchronize()
            round_times_us.append((time.perf_counter_ns() - t0) / 1000.0)
            if r == 0 and hasattr(mod, "get_mask_cache_stats"):
                cold_stats = mod.get_mask_cache_stats()

        if hasattr(mod, "get_mask_cache_stats"):
            end_stats = mod.get_mask_cache_stats()
            steady_hits = end_stats["hits"] - cold_stats["hits"]
            steady_misses = end_stats["misses"] - cold_stats["misses"]
            steady_total = steady_hits + steady_misses
            results[impl_name] = {
                "cold_stats": cold_stats,
                "final_stats": end_stats,
                "steady_hits": steady_hits,
                "steady_misses": steady_misses,
                "steady_hit_rate": (steady_hits / steady_total) if steady_total else 0.0,
                "round_times_us": round_times_us,
                "steady_median_round_us": statistics.median(round_times_us[1:]) if len(round_times_us) > 1 else round_times_us[0],
            }
        else:
            steady_total = native_hits + native_misses
            results[impl_name] = {
                "steady_hits": native_hits,
                "steady_misses": native_misses,
                "steady_hit_rate": (native_hits / steady_total) if steady_total else 0.0,
                "round_times_us": round_times_us,
                "steady_median_round_us": statistics.median(round_times_us[1:]) if len(round_times_us) > 1 else round_times_us[0],
            }
    return results


def run_check_mode(torch, cases: Sequence[CaseSpec], impls: Dict[str, Any], full_long_ref: bool) -> Dict[str, Any]:
    case_reports: List[Dict[str, Any]] = []
    all_passed = True

    for case in cases:
        print(f"\n[CHECK] {case.case_id} (L={case.length}, Hq={case.q_heads}, Hkv={case.kv_heads}, G={case.global_window}, W={case.local_window})", flush=True)
        runner = CaseRunner(torch, case)
        use_full_ref = case.length <= 4096 or (full_long_ref and case.pattern != "causal")
        if use_full_ref:
            ref_mode = "full_cpu_fp32"
            ref_full = chunked_swa_reference(
                torch, runner.q_cpu, runner.k_cpu, runner.v_cpu, runner.do_cpu,
                case.local_window, case.global_window,
            )
        else:
            ref_mode = "subset_cpu_fp32_plus_ab_diff"
            L = case.length
            q_slices = [(0, 256), (L // 2 - 128, L // 2 + 128), (L - 256, L)]
            if case.pattern == "causal":
                # Tail KV slice only attended by last <=1024 queries -> exact on CPU
                kv_slices = [(L - 1024, L)]
            elif case.pattern == "window":
                kv_slices = [(0, 256), (L // 2 - 128, L // 2 + 128), (L - 256, L)]
            else:
                # window_sink: non-sink KV slices are exact without scanning all 52K rows
                kv_slices = [(L // 2 - 128, L // 2 + 128), (L - 256, L)]
            ref_sub = subset_swa_reference(
                torch, runner.q_cpu, runner.k_cpu, runner.v_cpu, runner.do_cpu,
                case.local_window, case.global_window, q_slices, kv_slices,
            )

        impl_results: Dict[str, Any] = {}
        first_outputs: Dict[str, Tuple[Any, ...]] = {}
        for impl_name, mod in impls.items():
            if impl_name == "flex_native" and case.length > 4096:
                continue
            a = [x.detach().cpu() for x in runner.run_step(impl_name, mod)]
            b = [x.detach().cpu() for x in runner.run_step(impl_name, mod)]
            first_outputs[impl_name] = tuple(a)

            tensor_checks: Dict[str, Any] = {}
            names = ("out", "dq", "dk", "dv")
            if use_full_ref:
                for tname, act, rep, ref_t in zip(names, a, b, ref_full):
                    stats = _tensor_diff_stats(torch, act, ref_t)
                    stats["repeat_equal"] = bool(torch.equal(act.view(torch.int16), rep.view(torch.int16)))
                    tensor_checks[tname] = stats
            else:
                for tname, act, rep in zip(names, a, b):
                    total_viol = 0
                    total_elems = 0
                    max_abs = 0.0
                    max_rel = 0.0
                    for beg, end, ref_slice in ref_sub[tname]:
                        s = _tensor_diff_stats(torch, act[beg:end], ref_slice)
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
            impl_results[impl_name] = {"passed": passed, "tensors": tensor_checks}
            print(
                f"  [{impl_name}] passed={passed} "
                + " ".join(
                    f"{k}(viol={v['violations']},max={v['max_abs']:.5f},det={v['repeat_equal']})"
                    for k, v in tensor_checks.items()
                ),
                flush=True,
            )

        ab_diff: Dict[str, Any] = {}
        if "swa_native" in first_outputs and "swa_m11" in first_outputs:
            for tname, x_nat, x_m11 in zip(("out", "dq", "dk", "dv"), first_outputs["swa_native"], first_outputs["swa_m11"]):
                close = torch.isclose(x_nat.float(), x_m11.float(), atol=0.005, rtol=0.005)
                ab_diff[tname] = {
                    "bitwise_equal": bool(torch.equal(x_nat.view(torch.int16), x_m11.view(torch.int16))),
                    "violations": int((~close).sum().item()),
                    "max_abs": float((x_nat.float() - x_m11.float()).abs().max().item()),
                }

        case_reports.append(
            {
                **asdict(case),
                "ref_mode": ref_mode,
                "impls": impl_results,
                "ab_diff_native_vs_m11": ab_diff,
            }
        )
        del runner
        gc.collect()
        torch.npu.empty_cache()

    sweep = None
    if any(c.length == 1024 for c in cases):
        print("\n[CHECK] Multi-window mask cache sweep (L=1024, W=256/204/170 x G=0/4)...", flush=True)
        sweep = run_cache_sweep_check(torch, impls, rounds=4, run_kernels=True)
        for name, s in sweep.items():
            print(
                f"  [{name}] steady_hits={s['steady_hits']} steady_misses={s['steady_misses']} "
                f"hit_rate={s['steady_hit_rate']*100:.1f}% steady_round_us={s['steady_median_round_us']:.1f}",
                flush=True,
            )
        if "swa_m11" in sweep and sweep["swa_m11"]["steady_hit_rate"] < 1.0:
            all_passed = False

    return {"passed": all_passed, "cases": case_reports, "cache_sweep": sweep}


# ---------------------------------------------------------------------------
# Mode: bench (Synchronized Wall Clock + 1650 MHz Audit, No Profiler)
# ---------------------------------------------------------------------------

def run_bench_mode(
    torch,
    cases: Sequence[CaseSpec],
    impls: Dict[str, Any],
    out_dir: Path,
    warmup: int,
    iters: int,
    strict_clock: bool,
) -> Dict[str, Any]:
    audit_csv = out_dir / "active_clock.csv"
    sampler_proc = None
    if make_dsmi_clock() is not None:
        sampler_proc = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--mode", "_clock_sampler", "--out", str(audit_csv)]
        )
        for _ in range(200):
            if sampler_proc.poll() is not None:
                sampler_proc = None
                break
            if audit_csv.exists() and audit_csv.stat().st_size > 100:
                break
            time.sleep(0.01)

    l2_bufs = None
    if any(c.needs_l2_flush for c in cases):
        l2_bufs = alloc_l2_flush_buffers(torch)

    raw_rows: List[Dict[str, Any]] = []
    try:
        for idx, case in enumerate(cases):
            print(f"\n[BENCH] {case.case_id} (L={case.length}, Hq={case.q_heads}, Hkv={case.kv_heads}, G={case.global_window}, W={case.local_window}, l2_flush={case.needs_l2_flush})", flush=True)
            runner = CaseRunner(torch, case)
            case_impls = [k for k in impls if not (k == "flex_native" and case.length > 4096)]
            # Rotate order slightly across cases to avoid ordering bias
            if idx % 2 == 1 and len(case_impls) > 1:
                case_impls = case_impls[1:] + case_impls[:1]

            c_warmup = min(warmup, 2) if case.length >= 16384 else warmup
            c_iters = min(iters, 10) if case.length >= 52000 else iters
            flush_bufs = l2_bufs if case.needs_l2_flush else None

            # Warmup all impls first so Triton compilation / autotune finishes cleanly
            for impl_name in case_impls:
                mod = impls[impl_name]
                for _ in range(c_warmup):
                    runner.run_step(impl_name, mod, flush_bufs)
                torch.npu.synchronize()

            for impl_name in case_impls:
                mod = impls[impl_name]
                samples = []
                for _ in range(c_iters):
                    if flush_bufs is not None:
                        flush_l2(torch, flush_bufs)
                    else:
                        torch.npu.synchronize()
                    t_start_ns = time.time_ns()
                    t0 = time.perf_counter_ns()
                    o, lse, o_for_bwd, bm = runner.run_fwd(impl_name, mod)
                    torch.npu.synchronize()
                    t1 = time.perf_counter_ns()

                    if flush_bufs is not None:
                        flush_l2(torch, flush_bufs)

                    t2 = time.perf_counter_ns()
                    runner.run_bwd(impl_name, mod, o_for_bwd, lse, bm)
                    torch.npu.synchronize()
                    t3 = time.perf_counter_ns()
                    t_end_ns = time.time_ns()

                    fwd_us = (t1 - t0) / 1000.0
                    bwd_us = (t3 - t2) / 1000.0
                    samples.append(
                        {
                            "start_ns": t_start_ns,
                            "end_ns": t_end_ns,
                            "fwd_us": fwd_us,
                            "bwd_us": bwd_us,
                            "step_us": fwd_us + bwd_us,
                        }
                    )
                raw_rows.append({"case": case, "impl": impl_name, "samples": samples})
            del runner
            gc.collect()
            torch.npu.empty_cache()

        sweep = None
        if any(c.length == 1024 for c in cases):
            sweep = run_cache_sweep_check(torch, impls, rounds=6, run_kernels=True)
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
            s["observed_mhz"] = match_clock_samples(readings, stamps, s["start_ns"], s["end_ns"]) if readings else []
        if readings:
            ok = [s for s in samples if s["observed_mhz"] == [EXPECTED_HEALTHY_MHZ]]
            clock_available = True
        else:
            ok = samples if not strict_clock else []
            clock_available = False

        pool = ok if ok else ([] if strict_clock else samples)
        fwd_med = statistics.median(s["fwd_us"] for s in pool) if pool else None
        bwd_med = statistics.median(s["bwd_us"] for s in pool) if pool else None
        step_med = statistics.median(s["step_us"] for s in pool) if pool else None
        mfu = compute_step_mfu(case, fwd_med, bwd_med, step_med)
        observed_set = sorted({m for s in samples for m in s["observed_mhz"]})

        rec = {
            **asdict(case),
            "impl": row["impl"],
            "physical_card": resolve_physical_card(),
            "clock_audit_available": clock_available,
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
            f"  [SUMMARY] {case.case_id} | {row['impl']:10s} | "
            f"fwd={fwd_med or 0:.1f}us bwd={bwd_med or 0:.1f}us step={step_med or 0:.1f}us | "
            f"MFU(fwd={(mfu['fwd_mfu'] or 0)*100:.2f}%, bwd={(mfu['bwd_mfu'] or 0)*100:.2f}%, step={(mfu['step_mfu'] or 0)*100:.2f}%) | "
            f"clock={observed_set} ({len(ok)}/{len(samples)} @1650MHz)",
            flush=True,
        )

    return {"cases": summaries, "cache_sweep": sweep}


# ---------------------------------------------------------------------------
# Mode: profile (CANN 9.1 PipeUtilization + Occupancy PMU)
# ---------------------------------------------------------------------------

def _export_autotune_caches(impls: Dict[str, Any], path: Path) -> None:
    caches: Dict[str, Dict[Any, Any]] = {}
    for impl_name, mod in impls.items():
        if impl_name == "flex_native":
            continue
        impl_cache = {}
        for kname in SWA_TARGET_KERNELS:
            kobj = getattr(mod, kname, None)
            if kobj is not None and hasattr(kobj, "cache") and kobj.cache:
                impl_cache[kname] = dict(kobj.cache)
        caches[impl_name] = impl_cache
    with path.open("wb") as f:
        pickle.dump(caches, f)


def _import_autotune_caches(impls: Dict[str, Any], path: Path) -> None:
    if not path.exists():
        return
    with path.open("rb") as f:
        caches = pickle.load(f)
    for impl_name, impl_cache in caches.items():
        mod = impls.get(impl_name)
        if mod is None:
            continue
        for kname, entries in impl_cache.items():
            kobj = getattr(mod, kname, None)
            if kobj is not None and hasattr(kobj, "cache"):
                kobj.cache.update(entries)


def _run_pipe_utilization(
    torch,
    cases: Sequence[CaseSpec],
    impls: Dict[str, Any],
    out_dir: Path,
    l2_bufs,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    import torch_npu
    from triton.runtime.jit import JITFunction

    pipe_root = out_dir / "pipe_utilization"
    pipe_root.mkdir(parents=True, exist_ok=True)
    read_clock = make_dsmi_clock()
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for case in cases:
        runner = CaseRunner(torch, case)
        flush_bufs = l2_bufs if case.needs_l2_flush else None
        case_impls = [k for k in impls if not (k == "flex_native" and case.length > 4096)]

        # Pre-warm Triton compilation & autotune outside profiler
        for impl_name in case_impls:
            for _ in range(2):
                runner.run_step(impl_name, impls[impl_name], flush_bufs)
        torch.npu.synchronize()

        for impl_name in case_impls:
            mod = impls[impl_name]
            prof_dir = pipe_root / case.case_id / impl_name
            prof_dir.mkdir(parents=True, exist_ok=True)
            targets = set(FLEX_TARGET_KERNELS if impl_name == "flex_native" else SWA_TARGET_KERNELS)
            launched: List[str] = []
            orig_run = JITFunction.run

            def hooked_run(kernel, *args, **kwargs):
                kname = kernel.fn.__name__
                if kname in targets:
                    launched.append(kname)
                return orig_run(kernel, *args, **kwargs)

            exp_cfg = torch_npu.profiler._ExperimentalConfig(
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                l2_cache=False,
            )
            clocks = []
            JITFunction.run = hooked_run
            try:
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
                            flush_l2(torch, flush_bufs)
                        if step_idx >= 1 and read_clock is not None:
                            clocks.append(read_clock())
                        with torch.profiler.record_function(f"A5M11/{case.case_id}/{impl_name}"):
                            runner.run_step(impl_name, mod, flush_bufs)
                        torch.npu.synchronize()
                        if step_idx >= 1 and read_clock is not None:
                            clocks.append(read_clock())
                        prof.step()
            finally:
                JITFunction.run = orig_run

            csv_files = list(prof_dir.rglob("kernel_details.csv"))
            parsed_rows: List[Dict[str, Any]] = []
            if csv_files:
                latest_csv = max(csv_files, key=lambda p: p.stat().st_mtime)
                parsed_rows = parse_pipe_utilization_csv(latest_csv, tuple(targets))

            # Aggregate active steps per kernel (skip warmup if >1 launch group present)
            by_kernel: Dict[str, List[Dict[str, Any]]] = {}
            for r in parsed_rows:
                by_kernel.setdefault(r["kernel"], []).append(r)
            kernel_summary: Dict[str, Dict[str, Any]] = {}
            for kname, krows in by_kernel.items():
                # Take the last up-to-3 active launches if warmup was included
                active_rows = krows[-3:] if len(krows) > 3 else krows

                def _avg(field: str) -> Optional[float]:
                    vals = [x[field] for x in active_rows if x[field] is not None]
                    return statistics.mean(vals) if vals else None

                kernel_summary[kname] = {
                    "count": len(active_rows),
                    "duration_us": _avg("duration_us"),
                    "aicore_time_us": _avg("aicore_time_us"),
                    "aiv_time_us": _avg("aiv_time_us"),
                    "block_num": active_rows[-1]["block_num"],
                    "mix_block_num": active_rows[-1]["mix_block_num"],
                    "aic_mac_ratio": _avg("aic_mac_ratio"),
                    "aic_fixpipe_ratio": _avg("aic_fixpipe_ratio"),
                    "aic_mte2_ratio": _avg("aic_mte2_ratio"),
                    "aiv_vec_ratio": _avg("aiv_vec_ratio"),
                    "cube_utilization_pct": _avg("cube_utilization_pct"),
                }

            fwd_k = "flex_attention_kernel" if impl_name == "flex_native" else "_swa_fwd_kernel"
            dq_k = "flex_attention_backward_dq_kernel" if impl_name == "flex_native" else "_swa_bwd_dq_kernel"
            dkdv_k = (
                "flex_attention_backward_dkdv_kernel_tasklist"
                if (impl_name == "flex_native" and "flex_attention_backward_dkdv_kernel_tasklist" in kernel_summary)
                else ("flex_attention_backward_dkdv_kernel" if impl_name == "flex_native" else "_swa_bwd_dkdv_kernel")
            )
            fwd_us = kernel_summary.get(fwd_k, {}).get("duration_us")
            dq_us = kernel_summary.get(dq_k, {}).get("duration_us")
            dkdv_us = kernel_summary.get(dkdv_k, {}).get("duration_us")
            bwd_us = (dq_us + dkdv_us) if (dq_us is not None and dkdv_us is not None) else None
            step_us = (fwd_us + bwd_us) if (fwd_us is not None and bwd_us is not None) else None
            mfu = compute_step_mfu(case, fwd_us, bwd_us, step_us, dq_us=dq_us, dkdv_us=dkdv_us)
            obs_mhz = sorted({c["current_mhz"] for c in clocks if c["status"] == 0})

            results[(case.case_id, impl_name)] = {
                "kernels": kernel_summary,
                "mfu": mfu,
                "observed_mhz": obs_mhz,
                "healthy_clock": (obs_mhz == [EXPECTED_HEALTHY_MHZ]) if obs_mhz else None,
            }
            print(
                f"  [PIPE] {case.case_id} | {impl_name:10s} | "
                f"fwd={fwd_us or 0:.1f}us dq={dq_us or 0:.1f}us dkdv={dkdv_us or 0:.1f}us | "
                f"dkdv(mac={kernel_summary.get(dkdv_k, {}).get('aic_mac_ratio')}, "
                f"fix={kernel_summary.get(dkdv_k, {}).get('aic_fixpipe_ratio')}, "
                f"mte2={kernel_summary.get(dkdv_k, {}).get('aic_mte2_ratio')}, "
                f"vec={kernel_summary.get(dkdv_k, {}).get('aiv_vec_ratio')}) | "
                f"MFU(fwd={(mfu['fwd_mfu'] or 0)*100:.2f}%, dkdv={(mfu['dkdv_mfu'] or 0)*100:.2f}%)",
                flush=True,
            )

        del runner
        gc.collect()
        torch.npu.empty_cache()
    return results


def _run_occupancy_capture_single(
    torch,
    case: CaseSpec,
    impl_name: str,
    autotune_pkl: Path,
) -> int:
    impls = load_impls([impl_name])
    _import_autotune_caches(impls, autotune_pkl)
    runner = CaseRunner(torch, case)
    l2_bufs = alloc_l2_flush_buffers(torch) if case.needs_l2_flush else None
    runner.run_step(impl_name, impls[impl_name], l2_bufs)
    torch.npu.synchronize()
    return 0


def _collect_occupancy_for_pair(
    case: CaseSpec,
    impl_name: str,
    out_dir: Path,
    autotune_pkl: Path,
) -> Dict[str, Any]:
    pmu_dir = out_dir / "occupancy" / case.case_id / impl_name
    pmu_dir.mkdir(parents=True, exist_ok=True)
    kernel_filter = "*flex_attention*" if impl_name == "flex_native" else "*_swa_*"
    targets = FLEX_TARGET_KERNELS if impl_name == "flex_native" else SWA_TARGET_KERNELS

    app_cmd = shlex.join([
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode", "_occupancy_capture",
        "--cases", case.case_id,
        "--tier", case.tier,
        "--impls", impl_name,
        "--autotune-cache", str(autotune_pkl),
    ])

    last_err = None
    for replay in ("kernel", "application"):
        run_dir = pmu_dir / replay
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "msprof", "op",
            f"--kernel-name={kernel_filter}",
            "--aic-metrics=Occupancy",
            "--launch-count=12",
            "--warm-up=0",
            f"--replay-mode={replay}",
            f"--output={run_dir}",
            f"--application={app_cmd}",
        ]
        (run_dir / "command.txt").write_text(shlex.join(cmd) + "\n", encoding="utf-8")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        (run_dir / "stdout.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            last_err = f"msprof exit={proc.returncode}"
            continue
        bins = sorted(run_dir.rglob("visualize_data.bin"))
        if not bins:
            last_err = "no visualize_data.bin generated"
            continue
        summaries: Dict[str, Dict[str, Any]] = {}
        for b in bins:
            recs = decode_visualize_bin(b)
            for s in summarize_occupancy_records(recs, target_kernels=targets):
                summaries[s["kernel"]] = s
        if summaries:
            return {"status": "ok", "replay_mode": replay, "kernels": summaries}
        last_err = "no matching kernel occupancy records in visualize_data.bin"

    return {"status": "error", "error": last_err}


def run_profile_mode(
    torch,
    cases: Sequence[CaseSpec],
    impls: Dict[str, Any],
    out_dir: Path,
    profile_kind: str,
) -> Dict[str, Any]:
    l2_bufs = alloc_l2_flush_buffers(torch) if any(c.needs_l2_flush for c in cases) else None
    pipe_res: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if profile_kind in ("pipe", "both"):
        pipe_res = _run_pipe_utilization(torch, cases, impls, out_dir, l2_bufs)
    elif cases:
        # Populate Triton Autotuner.cache before spawning msprof occupancy captures
        runner = CaseRunner(torch, cases[0])
        for impl_name, mod in impls.items():
            if impl_name != "flex_native":
                runner.run_step(impl_name, mod, None)
        torch.npu.synchronize()
        del runner
        gc.collect()
        torch.npu.empty_cache()

    autotune_pkl = out_dir / "autotune_cache.pkl"
    _export_autotune_caches(impls, autotune_pkl)

    occ_res: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if profile_kind in ("occupancy", "both"):
        if shutil.which("msprof") is None:
            print("[OCC] msprof binary not found in PATH; skipping Occupancy collection.", flush=True)
        else:
            for case in cases:
                for impl_name in impls:
                    if impl_name == "flex_native" and case.length > 4096:
                        continue
                    print(f"  [OCC] Collecting Occupancy for {case.case_id} | {impl_name}...", flush=True)
                    res = _collect_occupancy_for_pair(case, impl_name, out_dir, autotune_pkl)
                    occ_res[(case.case_id, impl_name)] = res
                    if res["status"] == "ok":
                        dkdv = res["kernels"].get("_swa_bwd_dkdv_kernel") or res["kernels"].get("flex_attention_backward_dkdv_kernel_tasklist") or {}
                        if dkdv:
                            print(
                                f"    dkdv: max/mean={dkdv.get('cube_max_over_mean', 0):.3f}, "
                                f"CV={dkdv.get('cube_cv', 0):.3f}, active={dkdv.get('active_cores')}/{dkdv.get('total_cores')}, "
                                f"freq={dkdv.get('cur_freq_mhz')}MHz",
                                flush=True,
                            )
                    else:
                        print(f"    [WARN] Occupancy failed: {res.get('error')}", flush=True)

    combined = []
    for case in cases:
        for impl_name in impls:
            if impl_name == "flex_native" and case.length > 4096:
                continue
            combined.append(
                {
                    **asdict(case),
                    "impl": impl_name,
                    "physical_card": resolve_physical_card(),
                    "pipe": pipe_res.get((case.case_id, impl_name)),
                    "occupancy": occ_res.get((case.case_id, impl_name)),
                }
            )
    return {"cases": combined}


# ---------------------------------------------------------------------------
# Mode: unit (Fast Local CPU-Only Unit Tests)
# ---------------------------------------------------------------------------

def run_unit_mode() -> int:
    """Fast CPU-only unit test of mask math, MFU formulas, occupancy/CSV parsers, and LRU cache."""
    # 1. Analytical valid element counts vs explicit O(L^2) brute force
    test_shapes = [
        (1, True, 0, None),
        (16, True, 0, 16),
        (33, True, 0, 7),
        (33, True, 4, 7),
        (64, True, 4, 3),
        (64, True, 16, 20),
        (64, True, 4, None),
        (17, False, 0, 5),
        (1024, True, 0, 256),
        (1024, True, 4, 256),
        (52000, True, 4, 1024),
    ]
    for L, causal, g, w in test_shapes:
        analytic = exact_valid_elements(L, causal, g, w)
        if L <= 128:
            brute = 0
            for q in range(L):
                for k in range(L):
                    if not causal:
                        ok = True
                    else:
                        ok = (q >= k) and ((k < g) or (w is not None and q - k <= w))
                    if ok:
                        brute += 1
            assert analytic == brute, f"Mismatch for {(L, causal, g, w)}: {analytic} vs {brute}"
        else:
            assert 0 < analytic <= L * L

    # 2. MFU formula sanity check (378 TFLOPS peak, 4/6/8 HDE)
    c = CaseSpec("L1024_causal", "short", 1024, 12, 4, 128, "causal", 0, 1024)
    mfu = compute_step_mfu(c, fwd_us=100.0, bwd_us=200.0, step_us=300.0, dq_us=80.0, dkdv_us=120.0)
    expected_n = 1024 * 1025 // 2
    assert mfu["n_valid_elements"] == expected_n
    assert abs(mfu["fwd_mfu"] - (4 * 12 * expected_n * 128 / 1e-4 / 378e12)) < 1e-12
    assert abs(mfu["dq_mfu"] - (6 * 12 * expected_n * 128 / 80e-6 / 378e12)) < 1e-12
    assert abs(mfu["dkdv_mfu"] - (8 * 12 * expected_n * 128 / 120e-6 / 378e12)) < 1e-12

    # 3. Occupancy summary parser sanity check
    fake_rows = [{"value": [str(i), str(100.0 if i < 16 else 0.5), "90.0", "90.0"]} for i in range(28)]
    occ = summarize_occupancy_records([{
        "tag": 1,
        "data": {
            "name": "_swa_bwd_dkdv_kernel_mix_aic",
            "device_id": 0,
            "cur_freq": 1650,
            "block_dim": 28,
            "duration": 102.0,
            "mix_block_detail": {
                "head_name": ["Block ID", "Cube0 Duration (μs)", "Vector0 Duration (μs)", "Vector1 Duration (μs)"],
                "row": fake_rows,
            },
        },
    }])
    assert len(occ) == 1
    assert occ[0]["active_cores"] == 16
    assert occ[0]["healthy_clock"] is True
    assert occ[0]["cube_max_over_mean"] > 1.5

    # 4. Torch-backed reference math + swa_m11 LRU cache test (when torch is installed)
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        import torch
        gen = torch.Generator().manual_seed(7)
        L, Hq, Hkv, D = 64, 6, 2, 32
        q = torch.randn(L, Hq, D, generator=gen).bfloat16()
        k = torch.randn(L, Hkv, D, generator=gen).bfloat16()
        v = torch.randn(L, Hkv, D, generator=gen).bfloat16()
        do = torch.randn(L, Hq, D, generator=gen).bfloat16() / math.sqrt(D)
        for g, w in ((0, 64), (0, 17), (4, 17)):
            full = chunked_swa_reference(torch, q, k, v, do, w, g, chunk_size=16)
            sub = subset_swa_reference(torch, q, k, v, do, w, g, [(0, 16), (48, 64)], [(48, 64)], chunk_size=16)
            for idx_t, name in enumerate(("out", "dq", "dk", "dv")):
                for beg, end, sl in sub[name]:
                    assert torch.allclose(full[idx_t][beg:end], sl, atol=1e-5, rtol=1e-5), f"{name} mismatch"

    print("bench_m11 unit checks passed (has_torch=%s)." % has_torch)
    return 0


# ---------------------------------------------------------------------------
# CSV Summary Export & Main
# ---------------------------------------------------------------------------

def write_outputs(out_arg: Path, mode: str, payload: Dict[str, Any]) -> None:
    if out_arg.suffix == ".json":
        json_path = out_arg
        out_dir = out_arg.parent
    else:
        out_dir = out_arg
        json_path = out_dir / f"m11_{mode}_summary.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = json_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(json_path)

    if mode == "bench" and payload.get("cases"):
        csv_path = out_dir / "m11_bench_summary.csv"
        fieldnames = [
            "case_id", "tier", "length", "q_heads", "kv_heads", "pattern",
            "global_window", "local_window", "impl", "physical_card",
            "observed_mhz", "accepted_samples", "total_samples",
            "fwd_median_us", "bwd_median_us", "step_median_us",
            "n_valid_elements", "fwd_mfu", "bwd_mfu", "step_mfu",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in payload["cases"]:
                writer.writerow({k: row.get(k) for k in fieldnames})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("short", "long", "all"), default="short")
    parser.add_argument("--mode", choices=("check", "bench", "profile", "unit", "_clock_sampler", "_occupancy_capture"), default="check")
    parser.add_argument("--out", type=Path, default=HERE / "results" / f"m11_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--impls", default="swa_native,swa_m11", help="Comma-separated: swa_native,swa_m11,flex_native")
    parser.add_argument("--include-flex", action="store_true", help="Also run native flex_attention.py on L<=4096")
    parser.add_argument("--cases", default=None, help="Optional comma-separated substring filter on case_id")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--profile-kind", choices=("pipe", "occupancy", "both"), default="both")
    parser.add_argument("--full-long-ref", action="store_true", help="Run full active-KV CPU FP32 ref for windowed L>=16384")
    parser.add_argument("--no-strict-clock", action="store_true", help="Allow samples if DSMI clock audit is unavailable")
    parser.add_argument("--autotune-cache", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.mode == "unit":
        return run_unit_mode()
    if args.mode == "_clock_sampler":
        return run_clock_sampler_loop(args.out)

    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(4)
    cases = build_cases(args.tier, args.cases)
    if not cases:
        raise ValueError(f"No cases matched tier={args.tier} filter={args.cases}")

    if args.mode == "_occupancy_capture":
        impl_name = args.impls.split(",")[0].strip()
        return _run_occupancy_capture_single(torch, cases[0], impl_name, args.autotune_cache)

    impl_names = [x.strip() for x in args.impls.split(",") if x.strip()]
    if args.include_flex and "flex_native" not in impl_names:
        impl_names.append("flex_native")
    impls = load_impls(impl_names)

    out_dir = args.out.parent if args.out.suffix == ".json" else args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "tier": args.tier,
        "impls": impl_names,
        "physical_card": resolve_physical_card(),
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    }
    try:
        if args.mode == "check":
            res = run_check_mode(torch, cases, impls, full_long_ref=args.full_long_ref)
            payload = {**meta, **res}
            exit_code = 0 if res["passed"] else 1
        elif args.mode == "bench":
            res = run_bench_mode(
                torch, cases, impls, out_dir,
                warmup=args.warmup, iters=args.iters, strict_clock=not args.no_strict_clock,
            )
            payload = {**meta, **res}
            exit_code = 0
        elif args.mode == "profile":
            res = run_profile_mode(torch, cases, impls, out_dir, profile_kind=args.profile_kind)
            payload = {**meta, **res}
            exit_code = 0
        else:
            raise ValueError(args.mode)
    except Exception:
        payload = {**meta, "passed": False, "traceback": traceback.format_exc()}
        exit_code = 1

    write_outputs(args.out, args.mode, payload)
    print(f"\nSaved M1.1 {args.mode} results to {args.out}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
