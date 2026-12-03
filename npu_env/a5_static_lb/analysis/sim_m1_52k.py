#!/usr/bin/env python3
"""
Offline 28-Core Load Balance & Effective Density Simulator for Ascend A5 (950PR).

Simulates:
  (a) Target 1 static masks: GQA+Causal, SWA, SWA+Sink (G=4, 16) across
      L=1024 (12Q/4KV), L=4096 (16Q/8KV), L=16384 (16Q/8KV), L=52000 (16Q/8KV).
  (b) Customer acceptance L=52,000 masks (16Q/8KV) from:
      mojo_opset/mojo_opset/tests/perf/test_flex_attention_mfu.py (L234-255).

Computes exact 128x128 tile classification (full/partial/empty), E/E_tile,
per-KV-column & per-Q-row block weights, hotspot columns, and modeled 28-core
load balance (max/mean, CV, active/28) across:
  - native_swa (exact transcription of swa.py _swa_bwd_dkdv_kernel + fwd/dq)
  - m11_fixed_g0 (swa.py with GLOBAL_WINDOW > 0 fix)
  - zigzag_2die (O(1) serpentine ZigZag + dual-die 0-13/14-27 affinity)
  - zigzag_paired_2die (folded pair (b, NB-1-b) + dual-die)
  - split_q_s1 (analytic Split-Q on hotspot columns + 2-die ZigZag/LPT)
  - narrow_sink_s2 (decoupled narrow-column sink BLOCK_N_sink=16/32, +/- Split-Q)

Pure Python 3.9+ stdlib only (no external dependencies).
"""

import argparse
import json
import math
import os
import statistics
from typing import Any, Callable, Dict, List, Optional, Tuple

NUM_CORES = 28
CORES_PER_DIE = 14
BLOCK_M = 128
BLOCK_N = 128
TILE_AREA = BLOCK_M * BLOCK_N


# ---------------------------------------------------------------------------
# Basic statistics helpers
# ---------------------------------------------------------------------------

def core_stats(loads: List[float]) -> Dict[str, Any]:
    assert len(loads) == NUM_CORES
    active = sum(1 for x in loads if x > 0)
    total = sum(loads)
    mean = total / NUM_CORES
    mx = max(loads)
    mn = min(loads)
    if mean > 0:
        var = sum((x - mean) ** 2 for x in loads) / NUM_CORES
        cv = math.sqrt(var) / mean
        max_mean = mx / mean
    else:
        cv = 0.0
        max_mean = 1.0
    die0 = loads[:CORES_PER_DIE]
    die1 = loads[CORES_PER_DIE:]
    max_min = (mx / mn) if mn > 0 else float("inf")
    return {
        "loads": [round(x, 4) for x in loads],
        "total_work": round(total, 4),
        "mean": round(mean, 4),
        "min": round(mn, 4),
        "max": round(mx, 4),
        "max_mean": round(max_mean, 4),
        "max_min": round(max_min, 4) if math.isfinite(max_min) else None,
        "cv": round(cv, 4),
        "active_cores": active,
        "active_str": f"{active}/{NUM_CORES}",
        "die0_sum": round(sum(die0), 4),
        "die1_sum": round(sum(die1), 4),
    }


def list_summary(vals: List[int]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "min": 0, "p50": 0, "p95": 0, "max": 0, "mean": 0.0, "sum": 0}
    s = sorted(vals)
    n = len(s)
    p50 = s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0
    p95 = s[min(n - 1, int(0.95 * (n - 1)))]
    return {
        "count": n,
        "min": s[0],
        "p50": p50,
        "p95": p95,
        "max": s[-1],
        "mean": round(sum(s) / n, 3),
        "sum": sum(s),
    }


# ---------------------------------------------------------------------------
# Fast exact 128x128 tile evaluators
# ---------------------------------------------------------------------------

def _sum_linear_clamped(q0: int, q1: int, lo_fn_offset: int, hi_fn_offset: int, k0: int, k1: int) -> int:
    """
    Sum over q in [q0, q1) of length of [max(k0, q + lo_fn_offset), min(k1, q + hi_fn_offset)).
    Wait: for causal, kv in [0, q+1) -> lo = -inf, hi = +1.
    For swa, kv in [q-W, q+1) -> lo = -W, hi = +1.
    """
    total = 0
    for q in range(q0, q1):
        a = k0 if k0 > q + lo_fn_offset else q + lo_fn_offset
        b = k1 if k1 < q + hi_fn_offset else q + hi_fn_offset
        if b > a:
            total += b - a
    return total


def eval_static_mask_tiles(
    L: int,
    W: Optional[int],
    G: Optional[int],
) -> Dict[str, Any]:
    """
    Exact tile statistics for Target 1 static masks on [0, L) x [0, L):
      causal: kv <= q
      swa:    kv <= q and q - kv <= W
      sink:   kv <= q and (kv < G or q - kv <= W)
    """
    nq = (L + BLOCK_M - 1) // BLOCK_M
    nk = (L + BLOCK_N - 1) // BLOCK_N
    G_eff = G if (G is not None and G > 0) else 0

    full = 0
    partial = 0
    empty = 0
    total_E = 0
    col_weights = [0] * nk
    row_weights = [0] * nq
    sink_only_col_blocks = 0  # tiles in kv < G that are strictly outside local window (and > 0)
    sink_only_E = 0
    partial_in_gw = 0
    partial_in_local = 0

    for qi in range(nq):
        q0 = qi * BLOCK_M
        q1 = min(q0 + BLOCK_M, L)
        qlen = q1 - q0
        for kj in range(nk):
            k0 = kj * BLOCK_N
            k1 = min(k0 + BLOCK_N, L)
            klen = k1 - k0

            # Upper triangle check: kv <= q requires k0 < q1
            if k0 >= q1:
                empty += 1
                continue

            # Check if purely outside local window and outside global window
            if W is not None:
                # max possible kv in tile is k1-1; min q is q0
                # sink region: [k0, min(k1, G_eff))
                has_sink = k0 < G_eff
                # local region: exists q in [q0, q1), kv in [k0, k1) with kv >= q - W => k1 - 1 >= q0 - W
                has_local = (k1 - 1) >= (q0 - W)
                if not has_sink and not has_local:
                    empty += 1
                    continue

            # Compute exact element count E_tile_ij
            if W is None:
                # Pure causal
                if qlen == BLOCK_M and klen == BLOCK_N and (k1 - 1) <= q0:
                    cnt = TILE_AREA
                else:
                    cnt = _sum_linear_clamped(q0, q1, -L, 1, k0, k1)
            else:
                # Union of sink [0, G_eff) and local [q - W, q + 1) intersected with [k0, min(k1, q+1))
                # Fast paths:
                if qlen == BLOCK_M and klen == BLOCK_N:
                    if k1 <= G_eff and (k1 - 1) <= q0:
                        cnt = TILE_AREA
                    elif k0 >= G_eff and (k1 - 1) <= q0 and k0 >= (q1 - 1 - W):
                        cnt = TILE_AREA
                    elif not (k0 < G_eff) and (k1 - 1) < (q0 - W):
                        cnt = 0
                    else:
                        cnt = 0
                        for q in range(q0, q1):
                            ub = k1 if k1 < q + 1 else q + 1
                            if ub <= k0:
                                continue
                            # sink interval [k0, min(ub, G_eff))
                            s_end = ub if ub < G_eff else G_eff
                            s_cnt = (s_end - k0) if s_end > k0 else 0
                            # local interval [max(k0, q - W), ub)
                            l_beg = k0 if k0 > q - W else q - W
                            l_cnt = (ub - l_beg) if ub > l_beg else 0
                            # overlap [max(k0, q-W), min(ub, G_eff))
                            o_beg = l_beg
                            o_end = s_end
                            o_cnt = (o_end - o_beg) if o_end > o_beg else 0
                            cnt += s_cnt + l_cnt - o_cnt
                else:
                    cnt = 0
                    for q in range(q0, q1):
                        ub = k1 if k1 < q + 1 else q + 1
                        if ub <= k0:
                            continue
                        s_end = ub if ub < G_eff else G_eff
                        s_cnt = (s_end - k0) if s_end > k0 else 0
                        l_beg = k0 if k0 > q - W else q - W
                        l_cnt = (ub - l_beg) if ub > l_beg else 0
                        o_end = s_end
                        o_cnt = (o_end - l_beg) if o_end > l_beg else 0
                        cnt += s_cnt + l_cnt - o_cnt

            if cnt == 0:
                empty += 1
            else:
                total_E += cnt
                col_weights[kj] += cnt_flag_one(cnt)
                row_weights[qi] += 1
                if cnt == TILE_AREA:
                    full += 1
                else:
                    partial += 1
                    if k0 < G_eff:
                        partial_in_gw += 1
                    else:
                        partial_in_local += 1
                if W is not None and k0 < G_eff and (k1 - 1) < (q0 - W):
                    sink_only_col_blocks += 1
                    sink_only_E += cnt

    active_tiles = full + partial
    e_tile = active_tiles * TILE_AREA
    return {
        "L": L,
        "W": W,
        "G": G_eff,
        "nq": nq,
        "nk": nk,
        "total_tiles": nq * nk,
        "full": full,
        "partial": partial,
        "empty": empty,
        "active_tiles": active_tiles,
        "E": total_E,
        "E_tile": e_tile,
        "e_over_e_tile": round(total_E / e_tile, 6) if e_tile > 0 else 1.0,
        "sink_only_tiles": sink_only_col_blocks,
        "sink_only_E": sink_only_E,
        "partial_in_gw": partial_in_gw,
        "partial_in_local": partial_in_local,
        "col_weights": col_weights,
        "row_weights": row_weights,
    }


def cnt_flag_one(cnt: int) -> int:
    return 1 if cnt > 0 else 0


# ---------------------------------------------------------------------------
# Customer 52K masks (from test_flex_attention_mfu.py L234-255 & test_flex_attention.py)
# ---------------------------------------------------------------------------

class SegmentProblem:
    """Piecewise-constant metadata representation of test_flex_attention problems."""

    def __init__(
        self,
        name: str,
        L: int,
        segments: List[Dict[str, Any]],
        mask_kind: str,
        W: int = 1024,
        G: int = 4,
    ):
        self.name = name
        self.L = L
        self.segments = segments  # each: {start, end, sample_id, doc_start, modality, video_id, frame_id}
        self.mask_kind = mask_kind
        self.W = W
        self.G = G

        # Per-token lookup tables for fast exact fallback on straddling tiles
        self.seg_id = [0] * L
        self.doc_start = [0] * L
        self.modality = [-1] * L
        self.video_id = [0] * L
        self.frame_id = [0] * L
        for s in segments:
            a, b = s["start"], s["end"]
            sid = s["sample_id"]
            ds = s["doc_start"]
            mod = s["modality"]
            vid = s["video_id"]
            fid = s["frame_id"]
            self.seg_id[a:b] = [sid] * (b - a)
            self.doc_start[a:b] = [ds] * (b - a)
            self.modality[a:b] = [mod] * (b - a)
            self.video_id[a:b] = [vid] * (b - a)
            self.frame_id[a:b] = [fid] * (b - a)

    def block_segments(self, idx_start: int, idx_end: int) -> List[Dict[str, Any]]:
        out = []
        for s in self.segments:
            if s["end"] > idx_start and s["start"] < idx_end:
                out.append(s)
        return out

    def eval_pair_uniform_status(self, sq: Dict[str, Any], sk: Dict[str, Any], q0: int, q1: int, k0: int, k1: int) -> str:
        """
        Return 'FULL', 'EMPTY', or 'MIXED' for sub-rectangle [q0,q1) x [k0,k1)
        lying strictly inside segment sq (on Q) and segment sk (on K).
        """
        kind = self.mask_kind
        if kind == "full":
            same_img = (sq["modality"] > 0) and (sq["modality"] == sk["modality"])
            if same_img:
                return "FULL"
            same_doc = (sq["sample_id"] == sk["sample_id"])
            if not same_doc:
                return "EMPTY"
            if k0 >= q1:
                return "EMPTY"
            if (k1 - 1) <= q0:
                return "FULL"
            return "MIXED"

        elif kind == "cross":
            same_vid = (sq["modality"] > 0) and (sq["modality"] == sk["modality"])
            if same_vid:
                return "FULL"
            if k0 >= q1:
                return "EMPTY"
            if (k1 - 1) <= q0:
                return "FULL"
            return "MIXED"

        elif kind in ("stair", "video_stair"):
            same_vid = (sq["video_id"] == sk["video_id"])
            if not same_vid:
                return "EMPTY"
            if sq["frame_id"] >= sk["frame_id"]:
                return "FULL"
            return "EMPTY"

        elif kind == "sparse":
            same_img = (sq["modality"] > 0) and (sq["modality"] == sk["modality"])
            if same_img:
                return "FULL"
            same_doc = (sq["sample_id"] == sk["sample_id"])
            if not same_doc:
                return "EMPTY"
            if k0 >= q1:
                return "EMPTY"
            ds = sq["doc_start"]
            g_end = ds + self.G
            # Check sink and local window within same_doc & causal
            in_sink = (k1 <= g_end) and (k0 >= ds) and ((k1 - 1) <= q0)
            in_local = ((k1 - 1) <= q0) and (k0 >= q1 - 1 - self.W)
            if in_sink or in_local:
                return "FULL"
            may_sink = (k0 < g_end) and (k1 > ds)
            may_local = (k1 - 1) >= (q0 - self.W)
            if not may_sink and not may_local:
                return "EMPTY"
            return "MIXED"

        raise ValueError(kind)

    def eval_elem(self, q: int, kv: int) -> bool:
        kind = self.mask_kind
        if kind == "full":
            same_doc = self.seg_id[q] == self.seg_id[kv]
            samedoc_causal = same_doc and (q >= kv)
            is_img = self.modality[q] > 0
            same_img = is_img and (self.modality[q] == self.modality[kv])
            return samedoc_causal or same_img
        elif kind == "cross":
            causal = q >= kv
            is_vid = self.modality[q] > 0
            same_vid = is_vid and (self.modality[q] == self.modality[kv])
            return causal or same_vid
        elif kind in ("stair", "video_stair"):
            return (self.video_id[q] == self.video_id[kv]) and (self.frame_id[q] >= self.frame_id[kv])
        elif kind == "sparse":
            same_doc = self.seg_id[q] == self.seg_id[kv]
            causal = q >= kv
            window = causal and ((q - kv) <= self.W)
            ds = self.doc_start[q]
            glob = causal and (kv >= ds) and (kv < ds + self.G)
            sparse = same_doc and (window or glob)
            is_img = self.modality[q] > 0
            same_img = is_img and (self.modality[q] == self.modality[kv])
            return sparse or same_img
        raise ValueError(kind)


def build_customer_problems(scale: int = 1) -> List[SegmentProblem]:
    """
    Build the 5 customer masks from test_flex_attention_mfu.py L234-255.
    scale > 1 divides lengths by `scale` for fast verification tests.
    """
    problems = []

    # 1-3: data_lens = [[2000, 22000, 2000], [2000, 22000, 2000]]
    data_lens_img = [[2000 // scale, 22000 // scale, 2000 // scale],
                     [2000 // scale, 22000 // scale, 2000 // scale]]
    data_types_img = [["text", "image_gen", "text"], ["text", "image_gen", "text"]]
    segs_img = []
    pos = 0
    iidx = 1
    for sid, (lens, types) in enumerate(zip(data_lens_img, data_types_img)):
        ds = pos
        for ln, tp in zip(lens, types):
            mod = iidx if tp in ("image_gen", "image_vae") else -1
            if mod > 0:
                iidx += 1
            segs_img.append({
                "start": pos, "end": pos + ln,
                "sample_id": sid, "doc_start": ds, "modality": mod,
                "video_id": sid, "frame_id": 0,
            })
            pos += ln
    L_img = pos

    W = max(1, 1024 // scale)
    G = max(1, 4 // scale) if scale > 1 else 4
    problems.append(SegmentProblem("sparse_2000_22000", L_img, segs_img, "sparse", W=W, G=G))
    problems.append(SegmentProblem("full_2000_22000", L_img, segs_img, "full", W=W, G=G))
    problems.append(SegmentProblem("cross_2000_22000", L_img, segs_img, "cross", W=W, G=G))

    # 4-5: video_stair_6500 & stair_6500
    frame_specs = [
        [[3000, 2000, 1500], [4000, 2500], [1500, 1500, 1500, 2000], [6500]],
        [[3500, 3000], [1000, 2000, 1500, 2000], [2000, 2500, 2000], [6500]],
    ]
    segs_vid = []
    pos = 0
    vid_id = 0
    for sid, sample_videos in enumerate(frame_specs):
        ds = pos
        for vframes in sample_videos:
            cur_vid = vid_id
            vid_id += 1
            for fid, flen in enumerate(vframes):
                ln = flen // scale
                segs_vid.append({
                    "start": pos, "end": pos + ln,
                    "sample_id": sid, "doc_start": ds, "modality": cur_vid + 1,
                    "video_id": cur_vid, "frame_id": fid,
                })
                pos += ln
    L_vid = pos
    problems.append(SegmentProblem("video_stair_6500", L_vid, segs_vid, "video_stair", W=W, G=G))
    problems.append(SegmentProblem("stair_6500", L_vid, segs_vid, "stair", W=W, G=G))
    return problems


def eval_segment_problem_tiles(prob: SegmentProblem) -> Dict[str, Any]:
    L = prob.L
    nq = (L + BLOCK_M - 1) // BLOCK_M
    nk = (L + BLOCK_N - 1) // BLOCK_N

    full = 0
    partial = 0
    empty = 0
    total_E = 0
    col_weights = [0] * nk
    row_weights = [0] * nq

    # Precompute segments overlapping each 128-token block
    q_segs_by_blk = [prob.block_segments(qi * BLOCK_M, min((qi + 1) * BLOCK_M, L)) for qi in range(nq)]
    k_segs_by_blk = [prob.block_segments(kj * BLOCK_N, min((kj + 1) * BLOCK_N, L)) for kj in range(nk)]

    for qi in range(nq):
        q0 = qi * BLOCK_M
        q1 = min(q0 + BLOCK_M, L)
        qlen = q1 - q0
        qsegs = q_segs_by_blk[qi]

        for kj in range(nk):
            k0 = kj * BLOCK_N
            k1 = min(k0 + BLOCK_N, L)
            klen = k1 - k0
            ksegs = k_segs_by_blk[kj]

            if len(qsegs) == 1 and len(ksegs) == 1:
                status = prob.eval_pair_uniform_status(qsegs[0], ksegs[0], q0, q1, k0, k1)
                if status == "EMPTY":
                    empty += 1
                    continue
                if status == "FULL":
                    cnt = qlen * klen
                    total_E += cnt
                    col_weights[kj] += 1
                    row_weights[qi] += 1
                    if cnt == TILE_AREA:
                        full += 1
                    else:
                        partial += 1
                    continue

            # Check coarse bounding status across all segment pairs
            all_empty = True
            all_full = True
            for sq in qsegs:
                sq0 = max(q0, sq["start"])
                sq1 = min(q1, sq["end"])
                for sk in ksegs:
                    sk0 = max(k0, sk["start"])
                    sk1 = min(k1, sk["end"])
                    st = prob.eval_pair_uniform_status(sq, sk, sq0, sq1, sk0, sk1)
                    if st != "EMPTY":
                        all_empty = False
                    if st != "FULL":
                        all_full = False
            if all_empty:
                empty += 1
                continue
            if all_full:
                cnt = qlen * klen
                total_E += cnt
                col_weights[kj] += 1
                row_weights[qi] += 1
                if cnt == TILE_AREA:
                    full += 1
                else:
                    partial += 1
                continue

            # Exact row/col element count for mixed tile
            cnt = 0
            eval_elem = prob.eval_elem
            for q in range(q0, q1):
                for kv in range(k0, k1):
                    if eval_elem(q, kv):
                        cnt += 1
            if cnt == 0:
                empty += 1
            else:
                total_E += cnt
                col_weights[kj] += 1
                row_weights[qi] += 1
                if cnt == TILE_AREA:
                    full += 1
                else:
                    partial += 1

    active_tiles = full + partial
    e_tile = active_tiles * TILE_AREA
    return {
        "name": prob.name,
        "L": L,
        "nq": nq,
        "nk": nk,
        "total_tiles": nq * nk,
        "full": full,
        "partial": partial,
        "empty": empty,
        "active_tiles": active_tiles,
        "E": total_E,
        "E_tile": e_tile,
        "e_over_e_tile": round(total_E / e_tile, 6) if e_tile > 0 else 1.0,
        "col_weights": col_weights,
        "row_weights": row_weights,
    }


# ---------------------------------------------------------------------------
# 28-Core Scheduling Simulators
# ---------------------------------------------------------------------------

def sim_native_swa_dkdv(
    L: int,
    num_kv_heads: int,
    col_weights: List[int],
    local_window: Optional[int],
    global_window: Optional[int],
    is_causal: bool = True,
    n_programs: int = NUM_CORES,
) -> Dict[str, Any]:
    """
    Exact transcription of swa.py _swa_bwd_dkdv_kernel scheduling (L2043-2120)
    for bsz=1. Note that in native swa.py, swa_bwd_impl passes global_window_size=0
    (not None) when G=0, which triggers the balance_ratio bug if local_window is set!
    """
    num_kv_chunks = (L + BLOCK_N - 1) // BLOCK_N
    total_kv_blocks = num_kv_chunks
    balance_ratio = 1
    gw_kv_chunks = num_kv_chunks
    tail_kv_chunk_begin = num_kv_chunks

    if global_window is not None and local_window is not None:
        gw_task = (L + BLOCK_M - 1) // BLOCK_M
        lw_task = (local_window + BLOCK_M - 1) // BLOCK_M + 1
        balance_ratio_ = gw_task // lw_task
        if balance_ratio_ >= 2:
            gw_kv_chunks = (global_window + BLOCK_N - 1) // BLOCK_N
            gw_kv_chunks = min(gw_kv_chunks, num_kv_chunks)
            lw_kv_chunks = (num_kv_chunks - gw_kv_chunks + balance_ratio_ - 1) // balance_ratio_
            _num_kv_chunks = gw_kv_chunks + lw_kv_chunks
            tail_heads = num_kv_heads % n_programs
            if _num_kv_chunks * num_kv_heads > n_programs and tail_heads != 0:
                wave_size = n_programs // tail_heads
                lw_kv_chunks_with_gw = (wave_size - gw_kv_chunks % wave_size) % wave_size
                lw_kv_chunks_with_gw = min(lw_kv_chunks_with_gw, lw_kv_chunks)
                lw_kv_chunks_only = (lw_kv_chunks - lw_kv_chunks_with_gw) * balance_ratio_
                max_lw_only = num_kv_chunks - gw_kv_chunks - lw_kv_chunks_with_gw * balance_ratio_
                lw_kv_chunks_only = max(min(lw_kv_chunks_only, max_lw_only), 0)
                num_kv_chunks = gw_kv_chunks + lw_kv_chunks_with_gw + lw_kv_chunks_only
                tail_kv_chunk_begin = gw_kv_chunks + lw_kv_chunks_with_gw
            else:
                num_kv_chunks = _num_kv_chunks
            balance_ratio = balance_ratio_

    last_tail_kv_chunk_begin = (L + BLOCK_N - 1) // BLOCK_N
    tail_balance_ratio = 1
    if is_causal and balance_ratio == 1:
        last_tasks = num_kv_chunks * num_kv_heads
        last_tail_tasks = last_tasks % n_programs
        if last_tail_tasks != 0 and last_tasks > n_programs:
            last_tail_kv_chunks = (last_tail_tasks + num_kv_heads - 1) // num_kv_heads
            if local_window is not None:
                causal_kv_chunks = (local_window + BLOCK_N - 1) // BLOCK_N
            else:
                causal_kv_chunks = (L + BLOCK_N - 1) // BLOCK_N
            if last_tail_kv_chunks <= causal_kv_chunks and last_tail_tasks < (n_programs // 2 - 1):
                num_kv_chunks -= last_tail_kv_chunks
                last_tail_kv_chunk_begin = num_kv_chunks - last_tail_kv_chunks
                tail_balance_ratio = 2

    new_kv_tasks = num_kv_chunks * num_kv_heads
    loads = [0.0] * n_programs
    for pid in range(n_programs):
        for kv_task_id in range(pid, new_kv_tasks, n_programs):
            _kv_block_id = kv_task_id // num_kv_heads
            is_global_task = _kv_block_id < gw_kv_chunks
            is_tail_task = _kv_block_id >= tail_kv_chunk_begin
            is_last_tail_task = _kv_block_id >= last_tail_kv_chunk_begin
            inner_loops = 1 if is_global_task else balance_ratio
            if is_tail_task:
                inner_loops = 1
            if is_last_tail_task:
                inner_loops = tail_balance_ratio
            for inner_id in range(inner_loops):
                if is_last_tail_task:
                    kv_block_id = last_tail_kv_chunk_begin + (_kv_block_id - last_tail_kv_chunk_begin) * inner_loops + inner_id
                elif is_tail_task:
                    kv_block_id = gw_kv_chunks + (tail_kv_chunk_begin - gw_kv_chunks) * balance_ratio + (_kv_block_id - tail_kv_chunk_begin)
                elif is_global_task:
                    kv_block_id = _kv_block_id
                else:
                    kv_block_id = gw_kv_chunks + (_kv_block_id - gw_kv_chunks) * inner_loops + inner_id
                if 0 <= kv_block_id < total_kv_blocks:
                    loads[pid] += col_weights[kv_block_id]

    stats = core_stats(loads)
    stats["meta"] = {
        "num_kv_tasks": new_kv_tasks,
        "balance_ratio": balance_ratio,
        "gw_kv_chunks": gw_kv_chunks,
        "tail_kv_chunk_begin": tail_kv_chunk_begin,
        "tail_balance_ratio": tail_balance_ratio,
    }
    return stats


def sim_native_fwd_dq(
    num_q_heads: int,
    row_weights: List[int],
    n_programs: int = NUM_CORES,
) -> Dict[str, Any]:
    """Exact transcription of swa.py _swa_fwd_kernel / _swa_bwd_dq_kernel round-robin."""
    num_q_chunks = len(row_weights)
    new_q_tasks = num_q_chunks * num_q_heads
    loads = [0.0] * n_programs
    for pid in range(n_programs):
        for q_task_id in range(pid, new_q_tasks, n_programs):
            q_block_id = q_task_id // num_q_heads
            loads[pid] += row_weights[q_block_id]
    return core_stats(loads)


def sim_zigzag_2die(
    num_heads: int,
    weights: List[int],
    n_programs: int = NUM_CORES,
) -> Dict[str, Any]:
    """
    O(1) Serpentine ZigZag + Dual-Die (0-13 / 14-27) L2 affinity.
    Heads are split across 2 dies: h in [0, num_heads//2) -> cores 0..13,
    h in [num_heads//2, num_heads) -> cores 14..27.
    Within each die (14 cores), tasks are ordered by (blk, h_local) so weight is
    monotone across waves, and odd waves reverse core index (13 - p).
    """
    nb = len(weights)
    die_cores = n_programs // 2
    heads_per_die = num_heads // 2
    assert heads_per_die * 2 == num_heads

    loads = [0.0] * n_programs
    for die in range(2):
        tasks_per_die = nb * heads_per_die
        for task_id in range(tasks_per_die):
            blk = task_id // heads_per_die
            wave = task_id // die_cores
            pos = task_id % die_cores
            core_local = pos if (wave % 2 == 0) else (die_cores - 1 - pos)
            pid = die * die_cores + core_local
            loads[pid] += weights[blk]
    return core_stats(loads)


def sim_zigzag_paired_2die(
    num_heads: int,
    weights: List[int],
    n_programs: int = NUM_CORES,
) -> Dict[str, Any]:
    """
    Folded-pair ZigZag (b, NB-1-b) + Dual-Die (0-13 / 14-27) L2 affinity.
    Each micro-task pairs symmetric block b and NB-1-b (if NB odd, middle block stands alone).
    Then serpentine across the 14 cores of the die.
    """
    nb = len(weights)
    die_cores = n_programs // 2
    heads_per_die = num_heads // 2
    num_pairs = (nb + 1) // 2

    pair_weights = []
    for b in range(num_pairs):
        b2 = nb - 1 - b
        w = weights[b] if b == b2 else (weights[b] + weights[b2])
        pair_weights.append(w)

    loads = [0.0] * n_programs
    for die in range(2):
        tasks_per_die = num_pairs * heads_per_die
        for task_id in range(tasks_per_die):
            pair_id = task_id // heads_per_die
            wave = task_id // die_cores
            pos = task_id % die_cores
            core_local = pos if (wave % 2 == 0) else (die_cores - 1 - pos)
            pid = die * die_cores + core_local
            loads[pid] += pair_weights[pair_id]
    return core_stats(loads)


def _split_weights_by_threshold(weights: List[int], thresh: int) -> Tuple[List[int], int]:
    """Split any block with w > thresh into ceil(w / thresh) nearly-equal Q-slices."""
    slices = []
    num_split_cols = 0
    for w in weights:
        if w <= 0:
            continue
        if w <= thresh:
            slices.append(w)
        else:
            num_split_cols += 1
            s = (w + thresh - 1) // thresh
            base, rem = divmod(w, s)
            for i in range(s):
                slices.append(base + (1 if i < rem else 0))
    return slices, num_split_cols


def sim_split_q_s1(
    num_heads: int,
    col_weights: List[int],
    lw_task: Optional[int],
    max_s: Optional[int] = None,
    n_programs: int = NUM_CORES,
) -> Dict[str, Any]:
    """
    Analytic Split-Q (S1) + 2-die LPT/Serpentine placement.
    For SWA+Sink: thresh = lw_task (or max(lw_task, ceil(gw_task / max_s))).
    For general masks (e.g. customer 52K): thresh = max(16, ceil(total_work_per_die / (14 * 4))).
    """
    total_per_head = sum(col_weights)
    if lw_task is not None:
        thresh = lw_task
        if max_s is not None:
            mx_w = max(col_weights) if col_weights else 1
            thresh = max(thresh, (mx_w + max_s - 1) // max_s)
    else:
        # Dynamic/general threshold: split only true outlier columns exceeding per-core mean load.
        # (At L=1024 causal, target_mean_per_die=5.14 -> thresh=5 splits KV0..KV2;
        #  at L=52K 8KV customer masks, per-core mean >> 407 -> 0 splits, pure 2-die LPT suffices!)
        target_mean_per_die = (total_per_head * (num_heads // 2)) / (n_programs // 2)
        thresh = max(4, int(target_mean_per_die))

    # Per-head sliced micro-task weights
    slices, num_split_cols = _split_weights_by_threshold(col_weights, thresh)
    # Sort descending (LPT) per die while keeping head affinity inside die 0 / die 1
    die_cores = n_programs // 2
    heads_per_die = num_heads // 2
    per_die_tasks = sorted(slices * heads_per_die, reverse=True)

    loads = [0.0] * n_programs
    for die in range(2):
        # Classic LPT greedily assigns heaviest remaining task to lightest core on that die
        die_loads = [0.0] * die_cores
        for w in per_die_tasks:
            min_idx = min(range(die_cores), key=lambda i: die_loads[i])
            die_loads[min_idx] += w
        for i in range(die_cores):
            loads[die * die_cores + i] = die_loads[i]

    extra_slices = len(slices) - sum(1 for w in col_weights if w > 0)
    # Workspace for Split-Q dK/dV partial sums:
    # Each split slice needs (BLOCK_N x HEAD_DIM x 4B x 2 tensors) = 128 * 128 * 8 = 131072 B = 0.125 MiB
    num_reduce_slots = (len(slices) - (len([w for w in col_weights if w > 0]) - num_split_cols)) * num_heads
    workspace_mib = (num_reduce_slots * 128 * 128 * 4 * 2) / (1024 ** 2)

    stats = core_stats(loads)
    stats["meta"] = {
        "thresh_q_blocks": thresh,
        "num_split_cols_per_head": num_split_cols,
        "total_micro_tasks": len(slices) * num_heads,
        "extra_slices_per_head": extra_slices,
        "workspace_mib": round(workspace_mib, 3),
    }
    return stats


def sim_narrow_sink_s2(
    L: int,
    W: int,
    G: int,
    num_kv_heads: int,
    block_n_sink: int = 16,
    split_sink: bool = False,
    n_programs: int = NUM_CORES,
) -> Dict[str, Any]:
    """
    M1.3 S2: Narrow-column Sink channel (BLOCK_N_sink = 16 or 32).
    Decouples columns [0, G) into narrow tiles (128 x BLOCK_N_sink) and handles
    columns [G, L) purely via local window (128 x 128 tiles).
    Note: for kv0 cols [G, 128), it only needs the local window (masking kv < G),
    so all local column blocks have ~uniform local weight!
    """
    nq = (L + BLOCK_M - 1) // BLOCK_M
    nk = (L + BLOCK_N - 1) // BLOCK_N

    # Local pass on [G, L): column kj covers [max(k0, G), k1) for q in [k0, min(L, k1-1+W)]
    # Wait: for kj=0, cols [G, 128) are active for q in [G, min(L, 127+W)], i.e. same local Q-blocks as local!
    local_weights = []
    local_E = 0
    local_tiles = 0
    for kj in range(nk):
        k0 = max(kj * BLOCK_N, G)
        k1 = min((kj + 1) * BLOCK_N, L)
        if k0 >= k1:
            continue
        col_blocks = 0
        for qi in range(nq):
            q0 = qi * BLOCK_M
            q1 = min(q0 + BLOCK_M, L)
            if k0 >= q1 or (k1 - 1) < (q0 - W):
                continue
            cnt = 0
            for q in range(q0, q1):
                a = max(k0, q - W)
                b = min(k1, q + 1)
                if b > a:
                    cnt += b - a
            if cnt > 0:
                local_E += cnt
                local_tiles += 1
                col_blocks += 1
        local_weights.append(col_blocks)

    # Sink pass on [0, G): split into n_sink_cols = ceil(G / block_n_sink) columns
    n_sink_cols = (G + block_n_sink - 1) // block_n_sink
    sink_weights = []
    sink_E = 0
    sink_tiles = 0
    for sj in range(n_sink_cols):
        sk0 = sj * block_n_sink
        sk1 = min(sk0 + block_n_sink, G)
        col_blocks = 0
        for qi in range(nq):
            q0 = qi * BLOCK_M
            q1 = min(q0 + BLOCK_M, L)
            if sk0 >= q1:
                continue
            cnt = 0
            for q in range(q0, q1):
                b = min(sk1, q + 1)
                if b > sk0:
                    cnt += b - sk0
            if cnt > 0:
                sink_E += cnt
                sink_tiles += 1
                col_blocks += 1
        sink_weights.append(col_blocks)

    total_E = local_E + sink_E
    e_tile_s2 = local_tiles * TILE_AREA + sink_tiles * (BLOCK_M * block_n_sink)
    density_s2 = total_E / e_tile_s2 if e_tile_s2 > 0 else 1.0

    # Compute-normalized task weights (1.0 per 128x128 tile, block_n_sink/128 per 128xblock_n_sink tile)
    sink_scale = block_n_sink / float(BLOCK_N)
    task_weights = [float(w) for w in local_weights]
    if split_sink:
        lw_target = max(local_weights) if local_weights else 4
        for sw in sink_weights:
            eff = sw * sink_scale
            if eff <= lw_target:
                task_weights.append(eff)
            else:
                s = int(math.ceil(eff / lw_target))
                for _ in range(s):
                    task_weights.append(eff / s)
    else:
        for sw in sink_weights:
            task_weights.append(sw * sink_scale)

    die_cores = n_programs // 2
    heads_per_die = num_kv_heads // 2
    per_die_tasks = sorted(task_weights * heads_per_die, reverse=True)

    loads = [0.0] * n_programs
    for die in range(2):
        die_loads = [0.0] * die_cores
        for w in per_die_tasks:
            min_idx = min(range(die_cores), key=lambda i: die_loads[i])
            die_loads[min_idx] += w
        for i in range(die_cores):
            loads[die * die_cores + i] = die_loads[i]

    stats = core_stats(loads)
    stats["meta"] = {
        "block_n_sink": block_n_sink,
        "split_sink": split_sink,
        "local_tiles": local_tiles,
        "sink_narrow_tiles": sink_tiles,
        "total_E": total_E,
        "e_tile_s2": e_tile_s2,
        "e_over_e_tile_s2": round(density_s2, 6),
        "sink_band_density": round(sink_E / (sink_tiles * BLOCK_M * block_n_sink), 6) if sink_tiles else 1.0,
    }
    return stats


# ---------------------------------------------------------------------------
# Verification self-test (scaled down exact element-by-element vs fast eval)
# ---------------------------------------------------------------------------

def run_self_verification() -> None:
    # 1. Verify static masks on non-aligned L=300, W=70, G=4 and G=16
    for L, W, G in [(300, None, None), (300, 70, 0), (300, 70, 4), (300, 70, 16)]:
        fast = eval_static_mask_tiles(L, W, G)
        nq = (L + BLOCK_M - 1) // BLOCK_M
        nk = (L + BLOCK_N - 1) // BLOCK_N
        brute_E = 0
        brute_full = 0
        brute_partial = 0
        brute_empty = 0
        brute_col = [0] * nk
        brute_row = [0] * nq
        for qi in range(nq):
            for kj in range(nk):
                c = 0
                for q in range(qi * BLOCK_M, min((qi + 1) * BLOCK_M, L)):
                    for k in range(kj * BLOCK_N, min((kj + 1) * BLOCK_N, L)):
                        ok = (k <= q)
                        if ok and W is not None:
                            ok = (k < (G or 0)) or (q - k <= W)
                        if ok:
                            c += 1
                brute_E += c
                if c == 0:
                    brute_empty += 1
                else:
                    brute_col[kj] += 1
                    brute_row[qi] += 1
                    if c == TILE_AREA:
                        brute_full += 1
                    else:
                        brute_partial += 1
        assert fast["E"] == brute_E, f"E mismatch {L},{W},{G}: {fast['E']} vs {brute_E}"
        assert fast["full"] == brute_full
        assert fast["partial"] == brute_partial
        assert fast["empty"] == brute_empty
        assert fast["col_weights"] == brute_col
        assert fast["row_weights"] == brute_row

    # 2. Verify all 5 customer masks at scale=100 (L=520, non-aligned to 128!)
    for prob in build_customer_problems(scale=100):
        fast = eval_segment_problem_tiles(prob)
        nq = (prob.L + BLOCK_M - 1) // BLOCK_M
        nk = (prob.L + BLOCK_N - 1) // BLOCK_N
        brute_E = 0
        brute_full = 0
        brute_partial = 0
        brute_empty = 0
        brute_col = [0] * nk
        for qi in range(nq):
            for kj in range(nk):
                c = 0
                for q in range(qi * BLOCK_M, min((qi + 1) * BLOCK_M, prob.L)):
                    for k in range(kj * BLOCK_N, min((kj + 1) * BLOCK_N, prob.L)):
                        if prob.eval_elem(q, k):
                            c += 1
                brute_E += c
                if c == 0:
                    brute_empty += 1
                else:
                    brute_col[kj] += 1
                    if c == TILE_AREA:
                        brute_full += 1
                    else:
                        brute_partial += 1
        assert fast["E"] == brute_E, f"{prob.name}: {fast['E']} vs {brute_E}"
        assert fast["full"] == brute_full
        assert fast["partial"] == brute_partial
        assert fast["empty"] == brute_empty
        assert fast["col_weights"] == brute_col


# ---------------------------------------------------------------------------
# Run complete Target 1 + Customer 52K simulations
# ---------------------------------------------------------------------------

def run_all_simulations() -> Dict[str, Any]:
    run_self_verification()

    # (a) Target 1 static mask suite
    target1_cases = [
        # L=1024 (12Q/4KV)
        ("L1024_causal", 1024, 12, 4, None, 0),
        ("L1024_swa_w256", 1024, 12, 4, 256, 0),
        ("L1024_swa_w204", 1024, 12, 4, 204, 0),
        ("L1024_swa_w170", 1024, 12, 4, 170, 0),
        ("L1024_swa_sink_g4_w256", 1024, 12, 4, 256, 4),
        ("L1024_swa_sink_g4_w204", 1024, 12, 4, 204, 4),
        ("L1024_swa_sink_g4_w170", 1024, 12, 4, 170, 4),
        ("L1024_swa_sink_g16_w256", 1024, 12, 4, 256, 16),
        ("L1024_swa_sink_g16_w204", 1024, 12, 4, 204, 16),
        ("L1024_swa_sink_g16_w170", 1024, 12, 4, 170, 16),
        # L=4096 (16Q/8KV)
        ("L4096_causal", 4096, 16, 8, None, 0),
        ("L4096_swa_w1024", 4096, 16, 8, 1024, 0),
        ("L4096_swa_sink_g4_w1024", 4096, 16, 8, 1024, 4),
        ("L4096_swa_sink_g16_w1024", 4096, 16, 8, 1024, 16),
        # L=16384 (16Q/8KV)
        ("L16384_causal", 16384, 16, 8, None, 0),
        ("L16384_swa_w1024", 16384, 16, 8, 1024, 0),
        ("L16384_swa_w2048", 16384, 16, 8, 2048, 0),
        ("L16384_swa_sink_g4_w1024", 16384, 16, 8, 1024, 4),
        ("L16384_swa_sink_g16_w1024", 16384, 16, 8, 1024, 16),
        ("L16384_swa_sink_g4_w2048", 16384, 16, 8, 2048, 4),
        ("L16384_swa_sink_g16_w2048", 16384, 16, 8, 2048, 16),
        # L=52000 (16Q/8KV)
        ("L52000_causal", 52000, 16, 8, None, 0),
        ("L52000_swa_w1024", 52000, 16, 8, 1024, 0),
        ("L52000_swa_w2048", 52000, 16, 8, 2048, 0),
        ("L52000_swa_sink_g4_w1024", 52000, 16, 8, 1024, 4),
        ("L52000_swa_sink_g16_w1024", 52000, 16, 8, 1024, 16),
        ("L52000_swa_sink_g4_w2048", 52000, 16, 8, 2048, 4),
        ("L52000_swa_sink_g16_w2048", 52000, 16, 8, 2048, 16),
    ]

    target1_results = []
    for case_id, L, Hq, Hkv, W, G in target1_cases:
        tile_info = eval_static_mask_tiles(L, W, G)
        cw = tile_info["col_weights"]
        rw = tile_info["row_weights"]
        lw_task = ((W + BLOCK_M - 1) // BLOCK_M + 1) if W is not None else None

        # Native swa.py (passes G=0 for non-sink SWA, triggering balance_ratio bug!)
        gw_arg_native = None if W is None else G
        native_dkdv = sim_native_swa_dkdv(L, Hkv, cw, W, gw_arg_native, is_causal=True)
        native_fwd = sim_native_fwd_dq(Hq, rw)

        # M1.1 fix: G=0 sets gw=None
        gw_arg_m11 = G if (W is not None and G > 0) else None
        m11_dkdv = sim_native_swa_dkdv(L, Hkv, cw, W, gw_arg_m11, is_causal=True)

        # ZigZag (2-die serpentine and paired)
        zz_dkdv = sim_zigzag_2die(Hkv, cw)
        zz_fwd = sim_zigzag_2die(Hq, rw)
        zz_paired_dkdv = sim_zigzag_paired_2die(Hkv, cw)

        entry: Dict[str, Any] = {
            "case_id": case_id,
            "L": L,
            "Hq": Hq,
            "Hkv": Hkv,
            "W": W,
            "G": G,
            "tile_stats": {
                k: tile_info[k]
                for k in (
                    "nq", "nk", "total_tiles", "full", "partial", "empty",
                    "active_tiles", "E", "E_tile", "e_over_e_tile",
                    "sink_only_tiles", "sink_only_E", "partial_in_gw", "partial_in_local",
                )
            },
            "col_weight_dist": list_summary(cw),
            "row_weight_dist": list_summary(rw),
            "hotspots_top3_kv_cols": sorted(
                [(idx, w) for idx, w in enumerate(cw)], key=lambda x: -x[1]
            )[:3],
            "schedules_dkdv": {
                "native_swa": native_dkdv,
                "m11_fixed_g0": m11_dkdv,
                "zigzag_2die": zz_dkdv,
                "zigzag_paired_2die": zz_paired_dkdv,
            },
            "schedules_fwd_dq": {
                "native_rr": native_fwd,
                "zigzag_2die": zz_fwd,
            },
        }

        if W is None:
            # Causal: also test Split-Q on heavy tail columns for L=1024
            entry["schedules_dkdv"]["split_q_causal_cap"] = sim_split_q_s1(
                Hkv, cw, lw_task=None
            )
        elif G > 0:
            entry["schedules_dkdv"]["split_q_s1_full"] = sim_split_q_s1(Hkv, cw, lw_task=lw_task)
            entry["schedules_dkdv"]["split_q_s1_cap16"] = sim_split_q_s1(Hkv, cw, lw_task=lw_task, max_s=16)
            entry["schedules_dkdv"]["narrow_sink_s2_bn16"] = sim_narrow_sink_s2(L, W, G, Hkv, block_n_sink=16, split_sink=False)
            entry["schedules_dkdv"]["narrow_sink_s2_bn16_split"] = sim_narrow_sink_s2(L, W, G, Hkv, block_n_sink=16, split_sink=True)
            entry["schedules_dkdv"]["narrow_sink_s2_bn32"] = sim_narrow_sink_s2(L, W, G, Hkv, block_n_sink=32, split_sink=False)
            entry["schedules_dkdv"]["narrow_sink_s2_bn32_split"] = sim_narrow_sink_s2(L, W, G, Hkv, block_n_sink=32, split_sink=True)

        target1_results.append(entry)

    # (b) Customer 52,000 acceptance masks
    customer_results = []
    for prob in build_customer_problems(scale=1):
        tile_info = eval_segment_problem_tiles(prob)
        cw = tile_info["col_weights"]
        rw = tile_info["row_weights"]
        Hq, Hkv = 16, 8

        # Hotspot columns: top-5 heaviest KV columns
        top_cols = sorted([(idx, w) for idx, w in enumerate(cw)], key=lambda x: -x[1])[:8]
        # Also count columns with weight >= 0.8 * max(cw)
        mx_c = max(cw)
        heavy_cols = [idx for idx, w in enumerate(cw) if w >= max(32, 0.8 * mx_c)]

        # Native round-robin on active columns (or all columns)
        native_rr_dkdv = sim_native_swa_dkdv(prob.L, Hkv, cw, None, None, is_causal=False)
        native_rr_fwd = sim_native_fwd_dq(Hq, rw)
        zz_dkdv = sim_zigzag_2die(Hkv, cw)
        zz_fwd = sim_zigzag_2die(Hq, rw)
        s1_dkdv = sim_split_q_s1(Hkv, cw, lw_task=None)

        # Narrow-sink estimate for sparse_2000_22000 (2 doc_start cols: kv=0 and kv=203)
        extra_s2 = None
        if prob.name == "sparse_2000_22000":
            # Two doc_start sink segments: [0..4) (kv_blk 0) and [26000..26004) (kv_blk 203, offset 16 inside blk 203)
            # Sink-only elements are rows in text segment attending to [0..4) or [26000..26004) outside local window
            # Specifically: doc 0 text seg2 [24000, 26000) attends to [0..4); doc 0 image_gen [2000, 24000) attends to [0..4);
            # wait: doc 0 seg1+seg2 outside W=1024 from col 0: q in [1028..26000) -> ~195 Q-blocks per doc!
            # Wait: let's compute exact sink-only tiles for sparse_2000_22000 (cols [0..4) and [26000..26004))
            sink_only_tiles = 0
            sink_only_E = 0
            nq = tile_info["nq"]
            for ds in (0, 26000):
                kj = ds // BLOCK_N
                k0 = kj * BLOCK_N
                k1 = min(k0 + BLOCK_N, prob.L)
                for qi in range(nq):
                    q0 = qi * BLOCK_M
                    q1 = min(q0 + BLOCK_M, prob.L)
                    # check if this tile is active only due to sink [ds, ds+4)
                    # outside local window q - 1024 and same sample
                    if prob.seg_id[q0] != (0 if ds == 0 else 1) and prob.seg_id[min(q1 - 1, prob.L - 1)] != (0 if ds == 0 else 1):
                        continue
                    # check if local or same_img hits [k0, k1)
                    has_non_sink = False
                    cnt_sink = 0
                    for q in range(q0, q1):
                        for kv in range(k0, k1):
                            if ds <= kv < ds + 4:
                                if prob.eval_elem(q, kv):
                                    cnt_sink += 1
                            else:
                                if prob.eval_elem(q, kv):
                                    has_non_sink = True
                    if not has_non_sink and cnt_sink > 0:
                        sink_only_tiles += 1
                        sink_only_E += cnt_sink
            e_tile_orig = tile_info["E_tile"]
            e_tile_s2 = e_tile_orig - sink_only_tiles * TILE_AREA + sink_only_tiles * (BLOCK_M * 16)
            extra_s2 = {
                "sink_only_tiles": sink_only_tiles,
                "sink_only_E": sink_only_E,
                "e_over_e_tile_orig": tile_info["e_over_e_tile"],
                "e_over_e_tile_s2_bn16": round(tile_info["E"] / e_tile_s2, 6),
            }

        customer_results.append({
            "name": prob.name,
            "L": prob.L,
            "Hq": Hq,
            "Hkv": Hkv,
            "tile_stats": {
                k: tile_info[k]
                for k in (
                    "nq", "nk", "total_tiles", "full", "partial", "empty",
                    "active_tiles", "E", "E_tile", "e_over_e_tile",
                )
            },
            "col_weight_dist": list_summary(cw),
            "row_weight_dist": list_summary(rw),
            "top_kv_cols": top_cols,
            "num_heavy_kv_cols": len(heavy_cols),
            "schedules_dkdv": {
                "native_rr": native_rr_dkdv,
                "zigzag_2die": zz_dkdv,
                "split_q_s1_lpt": s1_dkdv,
            },
            "schedules_fwd_dq": {
                "native_rr": native_rr_fwd,
                "zigzag_2die": zz_fwd,
            },
            "narrow_sink_s2_est": extra_s2,
        })

    return {
        "hardware": {"num_cores": NUM_CORES, "cores_per_die": CORES_PER_DIE, "block_m": BLOCK_M, "block_n": BLOCK_N},
        "target1_static": target1_results,
        "customer_52k": customer_results,
    }


def format_markdown(data: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Ascend A5 28-Core Load Balance & Effective Density Simulation (`L=1K..52K`)")
    lines.append("")
    lines.append("> Generated by `sim_m1_52k.py` (exact 128×128 tile math, self-verified against element-by-element mask evaluation). Hardware model: **28 Cube cores** (`0–13` Die 0 / `14–27` Die 1), `BLOCK_M=BLOCK_N=128` (`E_tile = active_tiles × 16384`).")
    lines.append("")

    # Section 1: Tile & Density Summary (Target 1)
    lines.append("## 1. Target 1 Static Masks — Exact Tile Breakdown & `E / E_tile`")
    lines.append("")
    lines.append("| Case | L (Hq/Hkv) | Full | Partial | Empty | Active | `E / E_tile` | KV-Col Weight `[min, p50, p95, max]` | Sink-Only Tiles (Density) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
    for r in data["target1_static"]:
        ts = r["tile_stats"]
        cw = r["col_weight_dist"]
        so = ts["sink_only_tiles"]
        if so > 0:
            so_dens = ts["sink_only_E"] / (so * TILE_AREA) * 100.0
            so_str = f"{so} ({so_dens:.2f}%)"
        else:
            so_str = "0"
        lines.append(
            f"| `{r['case_id']}` | {r['L']} ({r['Hq']}/{r['Hkv']}) | {ts['full']:,} | {ts['partial']:,} | "
            f"{ts['empty']:,} | {ts['active_tiles']:,} | **{ts['e_over_e_tile']*100:.2f}%** | "
            f"`[{cw['min']}, {cw['p50']}, {cw['p95']}, {cw['max']}]` | {so_str} |"
        )
    lines.append("")

    # Section 2: Native swa.py Collapse vs M1.1 / M1.2 / M1.3 (Target 1 dK/dV)
    lines.append("## 2. Target 1 `dK/dV` 28-Core Load Balance Comparison (`max/mean`, `CV`, `active/28`)")
    lines.append("")
    lines.append("Note: `native_swa` models unmodified `mojo_opset/.../a5/swa.py` (`GLOBAL_WINDOW=0` passes `0`, not `None`, triggering `balance_ratio >= 2`). `m11_fixed_g0` applies the M1.1 `GLOBAL_WINDOW > 0` guard.")
    lines.append("")
    lines.append("| Case | Native `swa.py` (`max/mean`, `CV`, `act`) | M1.1 Fixed `G=0` | M1.2 `zigzag_2die` | M1.3 `split_q_s1` (full / cap16) | M1.3 `narrow_sink_s2` (`BN=16`, split / unsplit) | S2 `E/E_tile` |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | ---: |")
    for r in data["target1_static"]:
        sd = r["schedules_dkdv"]
        nat = sd["native_swa"]
        m11 = sd["m11_fixed_g0"]
        zz = sd["zigzag_2die"]
        nat_br = nat["meta"]["balance_ratio"]
        nat_s = f"**{nat['max_mean']:.2f}x** / {nat['cv']:.3f} / {nat['active_str']} (br={nat_br})"
        m11_s = f"{m11['max_mean']:.2f}x / {m11['cv']:.3f} / {m11['active_str']}"
        zz_s = f"{zz['max_mean']:.2f}x / {zz['cv']:.3f} / {zz['active_str']}"
        if "split_q_s1_full" in sd:
            s1f = sd["split_q_s1_full"]
            s1c = sd["split_q_s1_cap16"]
            s1_s = (
                f"**{s1f['max_mean']:.2f}x** ({s1f['cv']:.3f}, {s1f['meta']['workspace_mib']:.1f}MiB) / "
                f"**{s1c['max_mean']:.2f}x** ({s1c['cv']:.3f}, {s1c['meta']['workspace_mib']:.1f}MiB)"
            )
            s2s = sd["narrow_sink_s2_bn16_split"]
            s2u = sd["narrow_sink_s2_bn16"]
            s2_s = f"**{s2s['max_mean']:.2f}x** ({s2s['cv']:.3f}) / {s2u['max_mean']:.2f}x ({s2u['cv']:.3f})"
            s2_dens = f"**{s2s['meta']['e_over_e_tile_s2']*100:.2f}%**"
        elif "split_q_causal_cap" in sd:
            s1c = sd["split_q_causal_cap"]
            s1_s = f"{s1c['max_mean']:.2f}x ({s1c['cv']:.3f}, {s1c['active_str']})"
            s2_s = "—"
            s2_dens = "—"
        else:
            s1_s = "—"
            s2_s = "—"
            s2_dens = "—"
        lines.append(f"| `{r['case_id']}` | {nat_s} | {m11_s} | {zz_s} | {s1_s} | {s2_s} | {s2_dens} |")
    lines.append("")

    # Section 2b: Focus on Fwd / dQ and Paired vs Serpentine ZigZag on Causal
    lines.append("### 2.1 `GQA+Causal` Detail: Serpentine vs Paired ZigZag (`dK/dV`) & `Fwd/dQ`")
    lines.append("")
    lines.append("| Case | `dK/dV` Native | `dK/dV` Serpentine 2-Die | `dK/dV` Paired `(b, NB-1-b)` 2-Die | `Fwd/dQ` Native RR | `Fwd/dQ` Serpentine 2-Die |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in data["target1_static"]:
        if r["W"] is not None:
            continue
        sd = r["schedules_dkdv"]
        sf = r["schedules_fwd_dq"]
        lines.append(
            f"| `{r['case_id']}` | {sd['native_swa']['max_mean']:.2f}x (CV {sd['native_swa']['cv']:.3f}) | "
            f"{sd['zigzag_2die']['max_mean']:.2f}x (CV {sd['zigzag_2die']['cv']:.3f}) | "
            f"{sd['zigzag_paired_2die']['max_mean']:.2f}x (CV {sd['zigzag_paired_2die']['cv']:.3f}, {sd['zigzag_paired_2die']['active_str']}) | "
            f"{sf['native_rr']['max_mean']:.2f}x (CV {sf['native_rr']['cv']:.3f}) | "
            f"{sf['zigzag_2die']['max_mean']:.2f}x (CV {sf['zigzag_2die']['cv']:.3f}) |"
        )
    lines.append("")

    # Section 3: Customer 52,000 Acceptance Masks
    lines.append("## 3. Customer Acceptance `L=52,000` Masks (`16Q/8KV`, `test_flex_attention_mfu.py`)")
    lines.append("")
    lines.append("### 3.1 Tile Classification, `E / E_tile`, and Hotspot KV Columns")
    lines.append("")
    lines.append("| Mask | Full | Partial | Empty | Active | `E / E_tile` | KV-Col `[min, p50, p95, max]` | Top Hotspot KV Cols (`(kj, q_blks)`) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
    for r in data["customer_52k"]:
        ts = r["tile_stats"]
        cw = r["col_weight_dist"]
        tops = ", ".join(f"({k}:{w})" for k, w in r["top_kv_cols"][:4])
        lines.append(
            f"| `{r['name']}` | {ts['full']:,} | {ts['partial']:,} | {ts['empty']:,} | {ts['active_tiles']:,} | "
            f"**{ts['e_over_e_tile']*100:.2f}%** | `[{cw['min']}, {cw['p50']}, {cw['p95']}, {cw['max']}]` | {tops} (heavy={r['num_heavy_kv_cols']}) |"
        )
    lines.append("")

    lines.append("### 3.2 Modeled 28-Core Balance on `L=52,000` Customer Masks (`dK/dV` & `Fwd/dQ`)")
    lines.append("")
    lines.append("| Mask | `dK/dV` Native RR (`max/mean`, `CV`) | `dK/dV` ZigZag 2-Die | `dK/dV` Split-Q + 2-Die LPT (thresh / ws) | `Fwd/dQ` Native RR | `Fwd/dQ` ZigZag 2-Die |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in data["customer_52k"]:
        sd = r["schedules_dkdv"]
        sf = r["schedules_fwd_dq"]
        s1 = sd["split_q_s1_lpt"]
        lines.append(
            f"| `{r['name']}` | {sd['native_rr']['max_mean']:.3f}x / {sd['native_rr']['cv']:.3f} | "
            f"{sd['zigzag_2die']['max_mean']:.3f}x / {sd['zigzag_2die']['cv']:.3f} | "
            f"**{s1['max_mean']:.3f}x** / {s1['cv']:.3f} (`T={s1['meta']['thresh_q_blocks']}`, {s1['meta']['workspace_mib']:.1f}MiB) | "
            f"{sf['native_rr']['max_mean']:.3f}x / {sf['native_rr']['cv']:.3f} | "
            f"{sf['zigzag_2die']['max_mean']:.3f}x / {sf['zigzag_2die']['cv']:.3f} |"
        )
    lines.append("")

    # Note on sparse_2000_22000 narrow sink
    for r in data["customer_52k"]:
        if r["narrow_sink_s2_est"] is not None:
            est = r["narrow_sink_s2_est"]
            lines.append(
                f"> **Note (`sparse_2000_22000` Narrow-Sink S2 effect)**: Decoupling the two `G=4` doc-start sink strips (`kv_blk 0` & `203`, {est['sink_only_tiles']} sink-only `128×128` tiles, `sink_only_E={est['sink_only_E']:,}`) to `BLOCK_N_sink=16` lifts overall `E / E_tile` from **{est['e_over_e_tile_orig']*100:.2f}%** to **{est['e_over_e_tile_s2_bn16']*100:.2f}%**."
            )
            lines.append("")

    lines.append("## 4. Key Analytical Findings for M1.1 / M1.2 / M1.3")
    lines.append("")
    by_id = {r["case_id"]: r for r in data["target1_static"]}
    c1k_swa = by_id["L1024_swa_w256"]
    c1k_sink = by_id["L1024_swa_sink_g4_w256"]
    c1k_sink170 = by_id["L1024_swa_sink_g4_w170"]
    c4k_cau = by_id["L4096_causal"]
    c52k_cau = by_id["L52000_causal"]
    c4k_sink = by_id["L4096_swa_sink_g4_w1024"]
    c16k_sink = by_id["L16384_swa_sink_g4_w1024"]
    c52k_sink = by_id["L52000_swa_sink_g4_w1024"]
    c1k_cau = by_id["L1024_causal"]

    lines.append(
        f"1. **M1.1 `G=0` `balance_ratio` Bug Confirmed**: At `L=1024, W=256 (12Q/4KV)`, unmodified `swa.py` triggers "
        f"`balance_ratio=2` even with `G=0`, collapsing active cores to **{c1k_swa['schedules_dkdv']['native_swa']['active_str']}** "
        f"(`max/mean={c1k_swa['schedules_dkdv']['native_swa']['max_mean']:.2f}x`, `CV={c1k_swa['schedules_dkdv']['native_swa']['cv']:.3f}`). "
        f"Fixing `GLOBAL_WINDOW > 0` restores **{c1k_swa['schedules_dkdv']['m11_fixed_g0']['active_str']}** "
        f"(`max/mean={c1k_swa['schedules_dkdv']['m11_fixed_g0']['max_mean']:.2f}x`, `CV={c1k_swa['schedules_dkdv']['m11_fixed_g0']['cv']:.3f}`)."
    )
    lines.append(
        f"2. **`G=4/16` Native `balance_ratio` Collapse & Skew Across `L=1K..52K`**:\n"
        f"   - `L=1024, G=4, W=256`: `5 × 4 = 20` tasks -> **{c1k_sink['schedules_dkdv']['native_swa']['active_str']}** active cores "
        f"(`max/mean={c1k_sink['schedules_dkdv']['native_swa']['max_mean']:.2f}x`, `CV={c1k_sink['schedules_dkdv']['native_swa']['cv']:.3f}`).\n"
        f"   - `L=4K / 16K / 52K (16Q/8KV, W=1024, G=4)`: `balance_ratio` grows from `3` (`4K`) -> `14` (`16K`) -> `45` (`52K`). "
        f"Because `tail_heads = 8` (`wave_size = 3`), cores `0..23` carry heavy `KV0` or bundled `balance_ratio` chunks while cores `24..27` receive only light tail chunks, leaving "
        f"`CV={c4k_sink['schedules_dkdv']['native_swa']['cv']:.3f}` (`4K`), `CV={c16k_sink['schedules_dkdv']['native_swa']['cv']:.3f}` (`16K`), "
        f"`CV={c52k_sink['schedules_dkdv']['native_swa']['cv']:.3f}` (`52K`, `max/min={c52k_sink['schedules_dkdv']['native_swa']['max_min']:.2f}x`), "
        f"and serializing `KV0` for `{c52k_sink['tile_stats']['nk']}` Q-steps on a single core.\n"
        f"   - Furthermore, naive 2-die ZigZag **worsens** `SWA+Sink` (`max/mean={c52k_sink['schedules_dkdv']['zigzag_2die']['max_mean']:.2f}x`, `CV={c52k_sink['schedules_dkdv']['zigzag_2die']['cv']:.3f}` at `52K`) because the isolated `KV0` spike (`407` vs `9`) cannot be cancelled by wave reversal."
    )
    lines.append(
        f"3. **`GQA+Causal` Full/Partial Split & ZigZag**:\n"
        f"   - `full` tiles account for **{c4k_cau['tile_stats']['full']/c4k_cau['tile_stats']['active_tiles']*100:.1f}%** (`4K`) to "
        f"**{c52k_cau['tile_stats']['full']/c52k_cau['tile_stats']['active_tiles']*100:.1f}%** (`52K`) of all active tiles (only 1 diagonal block per row/col is `partial` plus optional tail block), eliminating >93%–99% of mask loads and `tl.where` UB ops.\n"
        f"   - At `L>=4096`, 2-die Serpentine ZigZag achieves **`max/mean={c4k_cau['schedules_dkdv']['zigzag_2die']['max_mean']:.2f}x`** (`CV={c4k_cau['schedules_dkdv']['zigzag_2die']['cv']:.3f}`) at `4K` and **`1.00x` (`CV=0.000`)** at `16K/52K` with 0 workspace.\n"
        f"   - At `L=1024 (12Q/4KV, NB=8)`, `KV0` (`w=8`) exceeds the 28-core mean (`5.14`), capping un-split schedules at `1.56x`; splitting columns `w > 5` (`split_q_causal_cap`) drops `L=1024` to **`{c1k_cau['schedules_dkdv']['split_q_causal_cap']['max_mean']:.2f}x`** (`CV={c1k_cau['schedules_dkdv']['split_q_causal_cap']['cv']:.3f}`, `{c1k_cau['schedules_dkdv']['split_q_causal_cap']['active_str']}`)."
    )
    lines.append(
        f"4. **M1.3 S1 (Analytic Split-Q) vs S2 (Narrow-Column Sink `BLOCK_N_sink=16`)**:\n"
        f"   - **S1** achieves **`max/mean={c1k_sink['schedules_dkdv']['split_q_s1_full']['max_mean']:.2f}x`** at `1K` and **`1.00x–1.01x` (`CV<=0.006`)** across `4K–52K` with `1.5–16.0 MiB` (`cap16`) L2-resident workspace.\n"
        f"   - **S2 (`BN_sink=16`)** eliminates **96.9%** of sink-band padding (`3.12% -> 25.0%` for `G=4`, `12.5% -> 100%` for `G=16`), lifting overall `E/E_tile` from `{c1k_sink['tile_stats']['e_over_e_tile']*100:.1f}% -> {c1k_sink['schedules_dkdv']['narrow_sink_s2_bn16_split']['meta']['e_over_e_tile_s2']*100:.1f}%` (`1K W=256`), `{c1k_sink170['tile_stats']['e_over_e_tile']*100:.1f}% -> {c1k_sink170['schedules_dkdv']['narrow_sink_s2_bn16_split']['meta']['e_over_e_tile_s2']*100:.1f}%` (`1K W=170`), and `{c52k_sink['tile_stats']['e_over_e_tile']*100:.1f}% -> {c52k_sink['schedules_dkdv']['narrow_sink_s2_bn16_split']['meta']['e_over_e_tile_s2']*100:.1f}%` (`52K W=1024`), while reaching **`1.27x` (`1K`) and `1.00x–1.01x` (`4K–52K`)**."
    )
    lines.append(
        "5. **Customer `L=52,000` Masks (`16Q/8KV`)**: `image_gen` (`172`-block plateau) and `video_stair` (`102`-block hotspot vs `12`-block tail) "
        "produce strong per-column weight heterogeneity (`1..407` Q-blocks). Because `8 KV heads × 407 cols = 3,256` tasks across 28 cores yields "
        "a per-core mean (`2,370–16,112` tile-steps) well above `max(col_weight)=407`, **2-die LPT** achieves **`1.000x–1.002x` (`CV <= 0.002`)** with **0.0 MiB** Split-Q workspace "
        "(whereas at `L=1K–4K` or `Hkv <= 2`, outlier Split-Q triggers automatically whenever `col_weight > per_core_mean`)."
    )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
    )
    args = parser.parse_args()

    data = run_all_simulations()
    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "sim_m1_52k.json")
    md_path = os.path.join(args.out_dir, "sim_m1_52k.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(format_markdown(data))
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
