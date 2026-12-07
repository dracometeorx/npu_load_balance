"""Milestone M1.2: GQA + Causal full-pipeline A5 kernels (Fwd / dQ / dK-dV).

Built from native `mojo_opset/.../a5/swa.py` (128x128 on-chip accumulation,
`tl.make_block_ptr`) and A5 CV balance knobs from `sdpa.py`:
  1. Dual-die 0-13 / 14-27 L2-affinity O(1) Serpentine ZigZag (Fwd/dQ & dK/dV),
     keeping all GQA Q-heads of a KV head on the same die, bsz > 1 cursor-safe.
  2. Exact full/partial split loop (93.9%-99.0% mask-free full tiles) with OOB
     Q/KV tail guard on dK/dV (e.g. L=52000 where 52000 % 128 = 32).
  3. Optional small-L (NK * H_die < 2 * DIE_CORES, L <= 1792) analytic Split-Q
     on heavy KV columns (w > split_thresh) with fixed-shape FP32 workspace
     and light vector/cube-free reduce epilogue (zero D2H, ACL Graph safe).
  4. Exposed A5 CV balance autotune & override knobs (`cv_knobs`).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from mojo_opset.backends.ttx.kernels.npu.utils import get_num_cores
from mojo_opset.backends.ttx.kernels.npu.utils import is_910


_MAX_SPLIT_COLS = 8
_MAX_SPLIT_SLICES = 3
_DEFAULT_SPLIT_THRESH = 5

_CAUSAL_TRIL_BAND_CACHE: Dict[Tuple[str, int, int], torch.Tensor] = {}


def get_causal_tril_band(block_m: int = 128, block_n: int = 128, device: Any = "npu") -> torch.Tensor:
    """Build or fetch a cached (3*BM, BN) bool causal band tensor for mask-out partial tiles.

    For row offset d = clamp(q_pos - kv_block_start, -BM, BM) and r0 = BM + d:
      band[r0 + m, n] == ((m + d) >= n), matching exact causal masking with 48 KiB L2 footprint.
    """
    dev_obj = torch.device(device)
    dev_key = f"{dev_obj.type}:{dev_obj.index if dev_obj.index is not None else 0}"
    cache_key = (dev_key, int(block_m), int(block_n))
    cached = _CAUSAL_TRIL_BAND_CACHE.get(cache_key)
    if cached is not None:
        return cached
    r = torch.arange(3 * block_m, dtype=torch.int32)[:, None] - block_m
    c = torch.arange(block_n, dtype=torch.int32)[None, :]
    band = (r >= c).contiguous().to(device=dev_obj)
    _CAUSAL_TRIL_BAND_CACHE[cache_key] = band
    return band


@triton.jit
def _load_causal_band_mask(
    causal_band_ptr,
    q_pos,
    kv_block_start,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    d = q_pos - kv_block_start
    d_clamped = max(min(d, BLOCK_M), -BLOCK_M)
    r0 = (BLOCK_M + d_clamped).to(tl.int32)
    band_ptr = tl.make_block_ptr(
        base=causal_band_ptr,
        shape=(3 * BLOCK_M, BLOCK_N),
        strides=(BLOCK_N, 1),
        offsets=(r0, 0),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )
    return tl.load(band_ptr, boundary_check=(0, 1), padding_option="zero")


# ---------------------------------------------------------------------------
# Pure-Triton Inner Compute Micro-Tasks
# ---------------------------------------------------------------------------

@triton.jit
def _m12_acc_fwd_MxN(
    acc_ptr,
    l_i,
    m_i,
    q,
    K_block_ptr,
    V_block_ptr,
    mask,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    k_T = tl.trans(k)
    qk = tl.dot(q, k_T)
    qk = qk * qk_scale
    if mask is not None and mask is not True:
        qk = tl.where(mask, qk, -1e6)

    m_ij = tl.maximum(m_i, tl.max(qk, 1, propagate_nan=True), propagate_nan=tl.PropagateNan.ALL)
    qk = qk - m_ij[:, None]
    p = tl.math.exp(qk)
    p_cast = p.to(k_T.dtype)

    v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
    l_ij = tl.sum(p, 1)
    alpha = tl.math.exp(m_i - m_ij)
    l_i = l_i * alpha + l_ij
    acc_ptr = acc_ptr * alpha[:, None]
    acc_ptr = tl.dot(p_cast, v, acc_ptr)
    if USE_TILE_MIX_HINT:
        tl.extra.cann.extension.compile_hint(acc_ptr, "hivm.tile_mix_cube_num", 2)
    m_i = m_ij
    return acc_ptr, l_i, m_i


@triton.jit
def _m12_single_block_bwd_dkdv(
    dk_ptr,
    dv_ptr,
    d,
    lse,
    Q_block_ptr,
    DO_block_ptr,
    k,
    v,
    mask,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    k_T = tl.trans(k)
    qk = tl.dot(q, k_T) * qk_scale
    p = tl.math.exp(qk - lse[:, None])
    if mask is not None and mask is not True:
        p = tl.where(mask, p, 0.0)
    p_cast = p.to(q.dtype)

    do = tl.load(DO_block_ptr, boundary_check=(0, 1), padding_option="zero")
    dv = tl.dot(tl.trans(p_cast), do, dv_ptr)

    dp = tl.dot(do, tl.trans(v))
    ds = p * (dp - d[:, None]) * qk_scale
    ds_cast = ds.to(q.dtype)
    dk = tl.dot(tl.trans(ds_cast), q, dk_ptr)
    if USE_TILE_MIX_HINT:
        tl.extra.cann.extension.compile_hint(dv, "hivm.tile_mix_cube_num", 2)
        tl.extra.cann.extension.compile_hint(dk, "hivm.tile_mix_cube_num", 2)
    return dk, dv


@triton.jit
def _m12_single_block_bwd_dq(
    dq_ptr,
    d,
    lse,
    q,
    do,
    K_block_ptr,
    V_block_ptr,
    mask,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    k_T = tl.trans(k)
    qk = tl.dot(q, k_T) * qk_scale
    p = tl.math.exp(qk - lse[:, None])
    if mask is not None and mask is not True:
        p = tl.where(mask, p, 0.0)

    v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
    dp = tl.dot(do, tl.trans(v))
    ds = p * (dp - d[:, None]) * qk_scale
    ds_cast = ds.to(q.dtype)
    dq = tl.dot(ds_cast, k, dq_ptr)
    if USE_TILE_MIX_HINT:
        tl.extra.cann.extension.compile_hint(dq, "hivm.tile_mix_cube_num", 2)
    return dq


# ---------------------------------------------------------------------------
# Unified Micro-Task Execution Bodies (design_m12_m13.md Section 1)
# ---------------------------------------------------------------------------

@triton.jit
def _m12_exec_fwd_task(
    o_ptr,
    o_f32_ptr,
    lse_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    causal_band_ptr,
    q_start,
    kv_start,
    q_seq_len,
    kv_seq_len,
    kv_computed_len,
    hq,
    hkv,
    q_row,
    p_beg,
    p_end,
    f_beg,
    f_end,
    scale,
    stride_ot,
    stride_oh,
    stride_od,
    stride_ot_f32,
    stride_oh_f32,
    stride_od_f32,
    stride_lse_h,
    stride_lse_t,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    OUTPUT_F32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    lse_i_ptr = lse_ptr + hq * stride_lse_h + q_start * stride_lse_t
    q_block_start = q_row * BLOCK_M
    q_pos = q_block_start + kv_computed_len

    cur_q_block_ptr = tl.make_block_ptr(
        base=q_ptr + q_start * stride_qt + hq * stride_qh,
        shape=(q_seq_len, HEAD_DIM),
        strides=(stride_qt, stride_qd),
        offsets=(q_block_start.to(tl.int32), 0),
        block_shape=(BLOCK_M, BLOCK_D),
        order=(1, 0),
    )
    cur_q_block = tl.load(cur_q_block_ptr, boundary_check=(0, 1), padding_option="zero")

    m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    # Full KV span: 100% mask-free fast path
    for kv_col in range(f_beg, f_end):
        kv_block_start = kv_col * BLOCK_N
        cur_k_block_ptr = tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )
        cur_v_block_ptr = tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )
        acc, l_i, m_i = _m12_acc_fwd_MxN(
            acc, l_i, m_i, cur_q_block, cur_k_block_ptr, cur_v_block_ptr,
            True, scale, HEAD_DIM, BLOCK_M, BLOCK_N, BLOCK_D, USE_TILE_MIX_HINT,
        )

    # Partial KV span: mask-out prebuilt bool band + 1D KV tail check (at most 1-2 tiles)
    for kv_col in range(p_beg, p_end):
        kv_block_start = kv_col * BLOCK_N
        band_mask = _load_causal_band_mask(causal_band_ptr, q_pos, kv_block_start, BLOCK_M, BLOCK_N)
        kv_valid = ((kv_block_start + tl.arange(0, BLOCK_N)) < kv_seq_len)[None, :]
        mask = band_mask & kv_valid
        cur_k_block_ptr = tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )
        cur_v_block_ptr = tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )
        acc, l_i, m_i = _m12_acc_fwd_MxN(
            acc, l_i, m_i, cur_q_block, cur_k_block_ptr, cur_v_block_ptr,
            mask, scale, HEAD_DIM, BLOCK_M, BLOCK_N, BLOCK_D, USE_TILE_MIX_HINT,
        )

    lse_i = m_i + tl.math.log(l_i)
    lse_i_offs = (q_block_start + tl.arange(0, BLOCK_M)).to(tl.int32)
    lse_i_mask = lse_i_offs < q_seq_len
    tl.store(lse_i_ptr + lse_i_offs * stride_lse_t, lse_i, mask=lse_i_mask)

    cur_o_block_ptr = tl.make_block_ptr(
        base=o_ptr + q_start * stride_ot + hq * stride_oh,
        shape=(q_seq_len, HEAD_DIM),
        strides=(stride_ot, stride_od),
        offsets=(q_block_start.to(tl.int32), 0),
        block_shape=(BLOCK_M, BLOCK_D),
        order=(1, 0),
    )
    accumulator = acc / l_i[:, None]
    tl.store(cur_o_block_ptr, accumulator.to(o_ptr.type.element_ty), boundary_check=(0, 1))
    if OUTPUT_F32:
        cur_o_f32_block_ptr = tl.make_block_ptr(
            base=o_f32_ptr + q_start * stride_ot_f32 + hq * stride_oh_f32,
            shape=(q_seq_len, HEAD_DIM),
            strides=(stride_ot_f32, stride_od_f32),
            offsets=(q_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_M, BLOCK_D),
            order=(1, 0),
        )
        tl.store(cur_o_f32_block_ptr, accumulator, boundary_check=(0, 1))


@triton.jit
def _m12_exec_dq_task(
    dq_ptr,
    do_ptr,
    delta_ptr,
    lse_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    causal_band_ptr,
    q_start,
    kv_start,
    q_seq_len,
    kv_seq_len,
    kv_computed_len,
    hq,
    hkv,
    q_row,
    p_beg,
    p_end,
    f_beg,
    f_end,
    scale,
    stride_dqt,
    stride_dqh,
    stride_dqd,
    stride_dot,
    stride_doh,
    stride_dod,
    stride_delta_h,
    stride_delta_t,
    stride_lse_h,
    stride_lse_t,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    delta_i_ptr = delta_ptr + q_start * stride_delta_t + hq * stride_delta_h
    lse_i_ptr = lse_ptr + hq * stride_lse_h + q_start * stride_lse_t
    q_block_start = q_row * BLOCK_M
    q_pos = q_block_start + kv_computed_len

    cur_q_block_ptr = tl.make_block_ptr(
        base=q_ptr + q_start * stride_qt + hq * stride_qh,
        shape=(q_seq_len, HEAD_DIM),
        strides=(stride_qt, stride_qd),
        offsets=(q_block_start.to(tl.int32), 0),
        block_shape=(BLOCK_M, BLOCK_D),
        order=(1, 0),
    )
    cur_q_block = tl.load(cur_q_block_ptr, boundary_check=(0, 1), padding_option="zero")

    cur_do_block_ptr = tl.make_block_ptr(
        base=do_ptr + q_start * stride_dot + hq * stride_doh,
        shape=(q_seq_len, HEAD_DIM),
        strides=(stride_dot, stride_dod),
        offsets=(q_block_start.to(tl.int32), 0),
        block_shape=(BLOCK_M, BLOCK_D),
        order=(1, 0),
    )
    cur_do_block = tl.load(cur_do_block_ptr, boundary_check=(0, 1), padding_option="zero")

    q_offs = q_block_start + tl.arange(0, BLOCK_M)
    cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
    cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)

    dq = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for kv_col in range(f_beg, f_end):
        kv_block_start = kv_col * BLOCK_N
        cur_k_block_ptr = tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )
        cur_v_block_ptr = tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )
        dq = _m12_single_block_bwd_dq(
            dq, cur_delta, cur_lse, cur_q_block, cur_do_block,
            cur_k_block_ptr, cur_v_block_ptr, True, scale,
            HEAD_DIM, BLOCK_M, BLOCK_N, BLOCK_D, USE_TILE_MIX_HINT,
        )

    for kv_col in range(p_beg, p_end):
        kv_block_start = kv_col * BLOCK_N
        band_mask = _load_causal_band_mask(causal_band_ptr, q_pos, kv_block_start, BLOCK_M, BLOCK_N)
        kv_valid = ((kv_block_start + tl.arange(0, BLOCK_N)) < kv_seq_len)[None, :]
        mask = band_mask & kv_valid
        cur_k_block_ptr = tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )
        cur_v_block_ptr = tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )
        dq = _m12_single_block_bwd_dq(
            dq, cur_delta, cur_lse, cur_q_block, cur_do_block,
            cur_k_block_ptr, cur_v_block_ptr, mask, scale,
            HEAD_DIM, BLOCK_M, BLOCK_N, BLOCK_D, USE_TILE_MIX_HINT,
        )

    cur_dq_block_ptr = tl.make_block_ptr(
        base=dq_ptr + q_start * stride_dqt + hq * stride_dqh,
        shape=(q_seq_len, HEAD_DIM),
        strides=(stride_dqt, stride_dqd),
        offsets=(q_block_start.to(tl.int32), 0),
        block_shape=(BLOCK_M, BLOCK_D),
        order=(1, 0),
    )
    tl.store(cur_dq_block_ptr, dq.to(dq_ptr.type.element_ty), boundary_check=(0, 1))


@triton.jit
def _m12_exec_dkdv_task(
    dk_ptr,
    dv_ptr,
    partial_dk_ptr,
    partial_dv_ptr,
    do_ptr,
    delta_ptr,
    lse_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    causal_band_ptr,
    b_id,
    q_start,
    kv_start,
    q_seq_len,
    kv_seq_len,
    kv_computed_len,
    hkv,
    kv_col,
    p_top_beg,
    p_top_end,
    p_bot_beg,
    p_bot_end,
    f_beg,
    f_end,
    out_mode,
    out_slot,
    scale,
    stride_dkt,
    stride_dkh,
    stride_dkd,
    stride_dvt,
    stride_dvh,
    stride_dvd,
    stride_p_b,
    stride_p_h,
    stride_p_s,
    stride_p_n,
    stride_p_d,
    stride_dot,
    stride_doh,
    stride_dod,
    stride_delta_h,
    stride_delta_t,
    stride_lse_h,
    stride_lse_t,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_PARTIAL_WS: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    kv_block_start = kv_col * BLOCK_N
    cur_k_block_ptr = tl.make_block_ptr(
        base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
        shape=(kv_seq_len, HEAD_DIM),
        strides=(stride_kt, stride_kd),
        offsets=(kv_block_start.to(tl.int32), 0),
        block_shape=(BLOCK_N, BLOCK_D),
        order=(1, 0),
    )
    cur_k_block = tl.load(cur_k_block_ptr, boundary_check=(0, 1), padding_option="zero")

    cur_v_block_ptr = tl.make_block_ptr(
        base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
        shape=(kv_seq_len, HEAD_DIM),
        strides=(stride_vt, stride_vd),
        offsets=(kv_block_start.to(tl.int32), 0),
        block_shape=(BLOCK_N, BLOCK_D),
        order=(1, 0),
    )
    cur_v_block = tl.load(cur_v_block_ptr, boundary_check=(0, 1), padding_option="zero")

    dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

    for q_head_rpt in range(NUM_Q_HEADS // NUM_KV_HEADS):
        if GQA_INTERLEAVE:
            q_head_id = NUM_KV_HEADS * q_head_rpt + hkv
        else:
            q_head_id = q_head_rpt + hkv * (NUM_Q_HEADS // NUM_KV_HEADS)

        lse_i_ptr = lse_ptr + q_head_id * stride_lse_h + q_start * stride_lse_t
        delta_i_ptr = delta_ptr + q_head_id * stride_delta_h + q_start * stride_delta_t

        # 1. Partial top diagonal span (16 KiB mask-out bool band + 1D valid checks)
        for q_block_id in range(p_top_beg, p_top_end):
            q_block_start = q_block_id * BLOCK_M
            q_offs = q_block_start + tl.arange(0, BLOCK_M)
            band_mask = _load_causal_band_mask(
                causal_band_ptr, q_block_start + kv_computed_len, kv_block_start, BLOCK_M, BLOCK_N
            )
            q_valid = (q_offs < q_seq_len)[:, None]
            kv_valid = ((kv_block_start + tl.arange(0, BLOCK_N)) < kv_seq_len)[None, :]
            mask = (band_mask & q_valid) & kv_valid
            cur_q_block_ptr = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_do_block_ptr = tl.make_block_ptr(
                base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_dot, stride_dod),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
            cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)
            dk, dv = _m12_single_block_bwd_dkdv(
                dk, dv, cur_delta, cur_lse, cur_q_block_ptr, cur_do_block_ptr,
                cur_k_block, cur_v_block, mask, scale,
                HEAD_DIM, BLOCK_M, BLOCK_N, BLOCK_D, USE_TILE_MIX_HINT,
            )

        # 2. Full interior span (zero mask load / zero tl.where)
        for q_block_id in range(f_beg, f_end):
            q_block_start = q_block_id * BLOCK_M
            q_offs = q_block_start + tl.arange(0, BLOCK_M)
            cur_q_block_ptr = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_do_block_ptr = tl.make_block_ptr(
                base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_dot, stride_dod),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
            cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)
            dk, dv = _m12_single_block_bwd_dkdv(
                dk, dv, cur_delta, cur_lse, cur_q_block_ptr, cur_do_block_ptr,
                cur_k_block, cur_v_block, True, scale,
                HEAD_DIM, BLOCK_M, BLOCK_N, BLOCK_D, USE_TILE_MIX_HINT,
            )

        # 3. Partial bottom tail span (guards OOB Q/KV tail e.g. L=52000 % 128 = 32)
        for q_block_id in range(p_bot_beg, p_bot_end):
            q_block_start = q_block_id * BLOCK_M
            q_offs = q_block_start + tl.arange(0, BLOCK_M)
            band_mask = _load_causal_band_mask(
                causal_band_ptr, q_block_start + kv_computed_len, kv_block_start, BLOCK_M, BLOCK_N
            )
            q_valid = (q_offs < q_seq_len)[:, None]
            kv_valid = ((kv_block_start + tl.arange(0, BLOCK_N)) < kv_seq_len)[None, :]
            mask = (band_mask & q_valid) & kv_valid
            cur_q_block_ptr = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_do_block_ptr = tl.make_block_ptr(
                base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                shape=(q_seq_len, HEAD_DIM),
                strides=(stride_dot, stride_dod),
                offsets=(q_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_M, BLOCK_D),
                order=(1, 0),
            )
            cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
            cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)
            dk, dv = _m12_single_block_bwd_dkdv(
                dk, dv, cur_delta, cur_lse, cur_q_block_ptr, cur_do_block_ptr,
                cur_k_block, cur_v_block, mask, scale,
                HEAD_DIM, BLOCK_M, BLOCK_N, BLOCK_D, USE_TILE_MIX_HINT,
            )

    tl.extra.cann.extension.compile_hint(dv, "matmul_at_least_once")
    tl.extra.cann.extension.compile_hint(dk, "matmul_at_least_once")

    if HAS_PARTIAL_WS:
        if out_mode == 1:
            ws_off = b_id * stride_p_b + hkv * stride_p_h + out_slot * stride_p_s
            cur_pdv_block_ptr = tl.make_block_ptr(
                base=partial_dv_ptr + ws_off,
                shape=(BLOCK_N, HEAD_DIM),
                strides=(stride_p_n, stride_p_d),
                offsets=(0, 0),
                block_shape=(BLOCK_N, BLOCK_D),
                order=(1, 0),
            )
            tl.store(cur_pdv_block_ptr, dv, boundary_check=(0, 1))

            cur_pdk_block_ptr = tl.make_block_ptr(
                base=partial_dk_ptr + ws_off,
                shape=(BLOCK_N, HEAD_DIM),
                strides=(stride_p_n, stride_p_d),
                offsets=(0, 0),
                block_shape=(BLOCK_N, BLOCK_D),
                order=(1, 0),
            )
            tl.store(cur_pdk_block_ptr, dk, boundary_check=(0, 1))
        else:
            cur_dv_block_ptr = tl.make_block_ptr(
                base=dv_ptr + kv_start * stride_dvt + hkv * stride_dvh,
                shape=(kv_seq_len, HEAD_DIM),
                strides=(stride_dvt, stride_dvd),
                offsets=(kv_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_N, BLOCK_D),
                order=(1, 0),
            )
            tl.store(cur_dv_block_ptr, dv.to(dv_ptr.type.element_ty), boundary_check=(0, 1))

            cur_dk_block_ptr = tl.make_block_ptr(
                base=dk_ptr + kv_start * stride_dkt + hkv * stride_dkh,
                shape=(kv_seq_len, HEAD_DIM),
                strides=(stride_dkt, stride_dkd),
                offsets=(kv_block_start.to(tl.int32), 0),
                block_shape=(BLOCK_N, BLOCK_D),
                order=(1, 0),
            )
            tl.store(cur_dk_block_ptr, dk.to(dk_ptr.type.element_ty), boundary_check=(0, 1))
    else:
        cur_dv_block_ptr = tl.make_block_ptr(
            base=dv_ptr + kv_start * stride_dvt + hkv * stride_dvh,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(stride_dvt, stride_dvd),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )
        tl.store(cur_dv_block_ptr, dv.to(dv_ptr.type.element_ty), boundary_check=(0, 1))

        cur_dk_block_ptr = tl.make_block_ptr(
            base=dk_ptr + kv_start * stride_dkt + hkv * stride_dkh,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(stride_dkt, stride_dkd),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )
        tl.store(cur_dk_block_ptr, dk.to(dk_ptr.type.element_ty), boundary_check=(0, 1))


# ---------------------------------------------------------------------------
# Kernel Bodies (shared between Autotune and Raw Explicit-Knob Entrypoints)
# ---------------------------------------------------------------------------

@triton.jit
def _swa_m12_causal_fwd_body(
    o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_ot, stride_oh, stride_od,
    stride_ot_f32, stride_oh_f32, stride_od_f32,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    OUTPUT_F32: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    tl.static_assert(HEAD_DIM <= BLOCK_D, "BLOCK_D must be >= HEAD_DIM")
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)

    USE_TWO_DIE: tl.constexpr = (NUM_KV_HEADS >= 2) and (NUM_KV_HEADS % 2 == 0)
    if USE_TWO_DIE and (n_programs % 2 == 0):
        die_cores = n_programs // 2
        die_id = pid // die_cores
        core_local = pid % die_cores
        hq_group = NUM_Q_HEADS // 2
    else:
        die_cores = n_programs
        die_id = 0
        core_local = pid
        hq_group = NUM_Q_HEADS

    hkv_group: tl.constexpr = NUM_KV_HEADS // 2 if USE_TWO_DIE else NUM_KV_HEADS
    gqa_group: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS

    die_task_cursor = 0
    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_start = tl.load(cu_total_seq_lens_ptr + b_id).to(tl.int32)
        kv_end = tl.load(cu_total_seq_lens_ptr + b_id + 1).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_seq_len = kv_end - kv_start
        kv_computed_len = kv_seq_len - q_seq_len

        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)
        tasks_per_die = num_q_chunks * hq_group
        w_start = die_task_cursor // die_cores
        w_end = tl.cdiv(die_task_cursor + tasks_per_die, die_cores)

        for w in range(w_start, w_end):
            slot_in_wave = tl.where(w % 2 == 0, core_local, die_cores - 1 - core_local)
            local_task_id = w * die_cores + slot_in_wave - die_task_cursor
            if local_task_id >= 0 and local_task_id < tasks_per_die:
                q_row = local_task_id // hq_group
                hq_loc = local_task_id % hq_group
                if GQA_INTERLEAVE:
                    hkv_loc = hq_loc % hkv_group
                    g_rpt = hq_loc // hkv_group
                    hkv = die_id * hkv_group + hkv_loc
                    hq = hkv + g_rpt * NUM_KV_HEADS
                else:
                    hq = die_id * hq_group + hq_loc
                    hkv = hq // gqa_group

                q_block_start = q_row * BLOCK_M
                q_block_len = min(BLOCK_M, q_seq_len - q_block_start)
                q_pos = q_block_start + kv_computed_len
                num_total_blocks = tl.cdiv(q_pos + q_block_len, BLOCK_N)

                f_beg = 0
                f_end = max(0, min((q_pos + 1) // BLOCK_N, kv_seq_len // BLOCK_N))
                f_end = min(f_end, num_total_blocks)
                p_beg = f_end
                p_end = num_total_blocks

                _m12_exec_fwd_task(
                    o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
                    q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                    hq, hkv, q_row, p_beg, p_end, f_beg, f_end, scale,
                    stride_ot, stride_oh, stride_od,
                    stride_ot_f32, stride_oh_f32, stride_od_f32,
                    stride_lse_h, stride_lse_t,
                    stride_qt, stride_qh, stride_qd,
                    stride_kt, stride_kh, stride_kd,
                    stride_vt, stride_vh, stride_vd,
                    HEAD_DIM, BLOCK_D, OUTPUT_F32, BLOCK_M, BLOCK_N, USE_TILE_MIX_HINT,
                )

        die_task_cursor += tasks_per_die


@triton.jit
def _swa_m12_causal_dq_body(
    dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_dqt, stride_dqh, stride_dqd,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    tl.static_assert(HEAD_DIM <= BLOCK_D, "BLOCK_D must be >= HEAD_DIM")
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)

    USE_TWO_DIE: tl.constexpr = (NUM_KV_HEADS >= 2) and (NUM_KV_HEADS % 2 == 0)
    if USE_TWO_DIE and (n_programs % 2 == 0):
        die_cores = n_programs // 2
        die_id = pid // die_cores
        core_local = pid % die_cores
        hq_group = NUM_Q_HEADS // 2
    else:
        die_cores = n_programs
        die_id = 0
        core_local = pid
        hq_group = NUM_Q_HEADS

    hkv_group: tl.constexpr = NUM_KV_HEADS // 2 if USE_TWO_DIE else NUM_KV_HEADS
    gqa_group: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS

    die_task_cursor = 0
    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_start = tl.load(cu_total_seq_lens_ptr + b_id).to(tl.int32)
        kv_end = tl.load(cu_total_seq_lens_ptr + b_id + 1).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_seq_len = kv_end - kv_start
        kv_computed_len = kv_seq_len - q_seq_len

        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)
        tasks_per_die = num_q_chunks * hq_group
        w_start = die_task_cursor // die_cores
        w_end = tl.cdiv(die_task_cursor + tasks_per_die, die_cores)

        for w in range(w_start, w_end):
            slot_in_wave = tl.where(w % 2 == 0, core_local, die_cores - 1 - core_local)
            local_task_id = w * die_cores + slot_in_wave - die_task_cursor
            if local_task_id >= 0 and local_task_id < tasks_per_die:
                q_row = local_task_id // hq_group
                hq_loc = local_task_id % hq_group
                if GQA_INTERLEAVE:
                    hkv_loc = hq_loc % hkv_group
                    g_rpt = hq_loc // hkv_group
                    hkv = die_id * hkv_group + hkv_loc
                    hq = hkv + g_rpt * NUM_KV_HEADS
                else:
                    hq = die_id * hq_group + hq_loc
                    hkv = hq // gqa_group

                q_block_start = q_row * BLOCK_M
                q_block_len = min(BLOCK_M, q_seq_len - q_block_start)
                q_pos = q_block_start + kv_computed_len
                num_total_blocks = tl.cdiv(q_pos + q_block_len, BLOCK_N)

                f_beg = 0
                f_end = max(0, min((q_pos + 1) // BLOCK_N, kv_seq_len // BLOCK_N))
                f_end = min(f_end, num_total_blocks)
                p_beg = f_end
                p_end = num_total_blocks

                _m12_exec_dq_task(
                    dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
                    q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                    hq, hkv, q_row, p_beg, p_end, f_beg, f_end, scale,
                    stride_dqt, stride_dqh, stride_dqd,
                    stride_dot, stride_doh, stride_dod,
                    stride_delta_h, stride_delta_t,
                    stride_lse_h, stride_lse_t,
                    stride_qt, stride_qh, stride_qd,
                    stride_kt, stride_kh, stride_kd,
                    stride_vt, stride_vh, stride_vd,
                    HEAD_DIM, BLOCK_D, BLOCK_M, BLOCK_N, USE_TILE_MIX_HINT,
                )

        die_task_cursor += tasks_per_die


@triton.jit
def _m12_decode_split_q_item(item_idx, n_q_chunks, n_kv_chunks, n_split, s_split):
    """Branchless mapping of descending-weight Split-Q item_idx -> (kv_col, out_mode, out_slot, q_beg, q_end)."""
    found = 0
    res_col = 0
    res_mode = 0
    res_slot = 0
    res_q_beg = 0
    res_q_end = 0
    cursor = 0

    tw_max = max(tl.cdiv(n_q_chunks, s_split), n_q_chunks - n_split)
    for tw_idx in range(0, tw_max):
        tw = tw_max - tw_idx
        # 1) Split slices whose weight == tw (descending by col)
        for c in range(0, n_split):
            w_col = n_q_chunks - c
            base = w_col // s_split
            rem = w_col % s_split
            for s in range(0, s_split):
                sw = base + tl.where(s < rem, 1, 0)
                is_tw = sw == tw
                match = is_tw & (found == 0) & (cursor == item_idx)
                q_off = c + s * base + min(s, rem)
                res_col = tl.where(match, c, res_col)
                res_mode = tl.where(match, 1, res_mode)
                res_slot = tl.where(match, c * s_split + s, res_slot)
                res_q_beg = tl.where(match, q_off, res_q_beg)
                res_q_end = tl.where(match, q_off + sw, res_q_end)
                found = tl.where(match, 1, found)
                cursor += tl.where(is_tw, 1, 0)
        # 2) Unsplit column whose weight == tw
        uc = n_q_chunks - tw
        in_unsplit = (uc >= n_split) & (uc < n_kv_chunks)
        match_u = in_unsplit & (found == 0) & (cursor == item_idx)
        res_col = tl.where(match_u, uc, res_col)
        res_mode = tl.where(match_u, 0, res_mode)
        res_slot = tl.where(match_u, 0, res_slot)
        res_q_beg = tl.where(match_u, uc, res_q_beg)
        res_q_end = tl.where(match_u, n_q_chunks, res_q_end)
        found = tl.where(match_u, 1, found)
        cursor += tl.where(in_unsplit, 1, 0)

    return res_col, res_mode, res_slot, res_q_beg, res_q_end


@triton.jit
def _swa_m12_causal_dkdv_body(
    dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
    do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_dkt, stride_dkh, stride_dkd,
    stride_dvt, stride_dvh, stride_dvd,
    stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_PARTIAL_WS: tl.constexpr, SPLIT_THRESH: tl.constexpr,
    MAX_SPLIT_COLS: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
):
    tl.static_assert(HEAD_DIM <= BLOCK_D, "BLOCK_D must be >= HEAD_DIM")
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)

    USE_TWO_DIE: tl.constexpr = (NUM_KV_HEADS >= 2) and (NUM_KV_HEADS % 2 == 0)
    if USE_TWO_DIE and (n_programs % 2 == 0):
        die_cores = n_programs // 2
        die_id = pid // die_cores
        core_local = pid % die_cores
        h_die = NUM_KV_HEADS // 2
    else:
        die_cores = n_programs
        die_id = 0
        core_local = pid
        h_die = NUM_KV_HEADS

    die_task_cursor = 0
    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_start = tl.load(cu_total_seq_lens_ptr + b_id).to(tl.int32)
        kv_end = tl.load(cu_total_seq_lens_ptr + b_id + 1).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_seq_len = kv_end - kv_start
        kv_computed_len = kv_seq_len - q_seq_len

        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)
        num_kv_chunks = tl.cdiv(kv_seq_len, BLOCK_N)

        if HAS_PARTIAL_WS:
            use_split_q = ((kv_computed_len == 0) & (num_kv_chunks * h_die < 2 * die_cores)) & (num_q_chunks > SPLIT_THRESH)
            n_split = tl.where(use_split_q, min(min(num_kv_chunks, MAX_SPLIT_COLS), max(num_q_chunks - SPLIT_THRESH, 0)), 0)
        else:
            n_split = 0
        s_split = tl.where(num_q_chunks > 10, 3, 2)
        items_per_head = tl.where(n_split > 0, n_split * s_split + (num_kv_chunks - n_split), num_kv_chunks)
        tasks_per_die = items_per_head * h_die

        w_start = die_task_cursor // die_cores
        w_end = tl.cdiv(die_task_cursor + tasks_per_die, die_cores)

        if q_seq_len > 0 and kv_seq_len > 0:
            for w in range(w_start, w_end):
                slot_in_wave = tl.where(w % 2 == 0, core_local, die_cores - 1 - core_local)
                local_task_id = w * die_cores + slot_in_wave - die_task_cursor
                if local_task_id >= 0 and local_task_id < tasks_per_die:
                    item_idx = local_task_id // h_die
                    hkv = die_id * h_die + (local_task_id % h_die)

                    if HAS_PARTIAL_WS:
                        if n_split > 0:
                            kv_col, out_mode, out_slot, q_act_beg, q_act_end = _m12_decode_split_q_item(
                                item_idx, num_q_chunks, num_kv_chunks, n_split, s_split
                            )
                        else:
                            kv_col = item_idx
                            out_mode = 0
                            out_slot = 0
                            q_act_beg = max(kv_col * BLOCK_N - kv_computed_len, 0) // BLOCK_M
                            q_act_end = num_q_chunks
                    else:
                        kv_col = item_idx
                        out_mode = 0
                        out_slot = 0
                        q_act_beg = max(kv_col * BLOCK_N - kv_computed_len, 0) // BLOCK_M
                        q_act_end = num_q_chunks

                    kv_block_start = kv_col * BLOCK_N
                    kv_block_end = min(kv_block_start + BLOCK_N, kv_seq_len)
                    kv_block_len = kv_block_end - kv_block_start

                    # Critical OOB guard (design_m12_m13.md Section 2.2.B):
                    # Keep Q tail block (q_seq_len % BLOCK_M != 0) and KV tail block (kv_block_len < BLOCK_N)
                    # in the masked partial path to avoid OOB exp(qk - 0) leakage.
                    full_q_floor = kv_block_end - 1 - kv_computed_len
                    f_beg_full = max(q_act_beg, tl.cdiv(max(full_q_floor, 0), BLOCK_M))
                    f_end_full = max(f_beg_full, min(q_act_end, q_seq_len // BLOCK_M))
                    is_full_col = kv_block_len == BLOCK_N
                    f_beg = tl.where(is_full_col, f_beg_full, q_act_beg)
                    f_end = tl.where(is_full_col, f_end_full, q_act_beg)

                    p_top_beg = q_act_beg
                    p_top_end = min(f_beg, q_act_end)
                    p_bot_beg = max(f_end, q_act_beg)
                    p_bot_end = q_act_end

                    _m12_exec_dkdv_task(
                        dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
                        do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
                        b_id, q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                        hkv, kv_col,
                        p_top_beg, p_top_end, p_bot_beg, p_bot_end, f_beg, f_end,
                        out_mode, out_slot, scale,
                        stride_dkt, stride_dkh, stride_dkd,
                        stride_dvt, stride_dvh, stride_dvd,
                        stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
                        stride_dot, stride_doh, stride_dod,
                        stride_delta_h, stride_delta_t,
                        stride_lse_h, stride_lse_t,
                        stride_qt, stride_qh, stride_qd,
                        stride_kt, stride_kh, stride_kd,
                        stride_vt, stride_vh, stride_vd,
                        NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE,
                        HEAD_DIM, BLOCK_D, BLOCK_M, BLOCK_N,
                        HAS_PARTIAL_WS, USE_TILE_MIX_HINT,
                    )

        die_task_cursor += tasks_per_die


# ---------------------------------------------------------------------------
# Autotuned & Raw Kernel Entrypoints (Exposed A5 CV Balance Knobs)
# ---------------------------------------------------------------------------

def _default_unit_flag() -> bool:
    try:
        return not is_910()
    except Exception:
        return True


def _get_fwd_autotune_configs():
    configs = []
    uf = _default_unit_flag()
    for MF in [True, False]:
        for ws_mb in [2, 4]:
            for cube_lp, vec_lp in [(2, 2), (2, 4), (4, 4)]:
                configs.append(
                    triton.Config(
                        {
                            "BLOCK_M": 128,
                            "BLOCK_N": 128,
                            "multibuffer": MF,
                            "unit_flag": uf,
                            "limit_auto_multi_buffer_only_for_local_buffer": False,
                            "limit_auto_multi_buffer_of_local_buffer": "no-l0c",
                            "set_workspace_multibuffer": ws_mb,
                            "enable_hivm_auto_cv_balance": True,
                            "tile_mix_cube_loop": cube_lp,
                            "tile_mix_vector_loop": vec_lp,
                        }
                    )
                )
    return configs


def _get_bwd_autotune_configs():
    uf = _default_unit_flag()
    return [
        triton.Config(
            {
                "BLOCK_M": 128,
                "BLOCK_N": 128,
                "multibuffer": False,
                "unit_flag": uf,
                "limit_auto_multi_buffer_of_local_buffer": "no-l0c",
            }
        )
    ]


@triton.jit
def _swa_m12_causal_fwd_kernel_raw(
    o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_ot, stride_oh, stride_od,
    stride_ot_f32, stride_oh_f32, stride_od_f32,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    OUTPUT_F32: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    _swa_m12_causal_fwd_body(
        o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
        bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
        stride_ot, stride_oh, stride_od,
        stride_ot_f32, stride_oh_f32, stride_od_f32,
        stride_lse_h, stride_lse_t,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE, HEAD_DIM, BLOCK_D,
        OUTPUT_F32, BLOCK_M, BLOCK_N, USE_TILE_MIX_HINT,
    )


@triton.autotune(configs=_get_fwd_autotune_configs(), key=["HEAD_DIM", "NUM_Q_HEADS", "NUM_KV_HEADS"])
@triton.jit
def _swa_m12_causal_fwd_kernel(
    o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_ot, stride_oh, stride_od,
    stride_ot_f32, stride_oh_f32, stride_od_f32,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    OUTPUT_F32: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _swa_m12_causal_fwd_body(
        o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
        bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
        stride_ot, stride_oh, stride_od,
        stride_ot_f32, stride_oh_f32, stride_od_f32,
        stride_lse_h, stride_lse_t,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE, HEAD_DIM, BLOCK_D,
        OUTPUT_F32, BLOCK_M, BLOCK_N, USE_TILE_MIX_HINT,
    )


@triton.jit
def _swa_m12_causal_dq_kernel_raw(
    dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_dqt, stride_dqh, stride_dqd,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    _swa_m12_causal_dq_body(
        dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
        bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
        stride_dqt, stride_dqh, stride_dqd,
        stride_dot, stride_doh, stride_dod,
        stride_delta_h, stride_delta_t,
        stride_lse_h, stride_lse_t,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE, HEAD_DIM, BLOCK_D,
        BLOCK_M, BLOCK_N, USE_TILE_MIX_HINT,
    )


@triton.autotune(configs=_get_bwd_autotune_configs(), key=["HEAD_DIM", "NUM_Q_HEADS", "NUM_KV_HEADS"])
@triton.jit
def _swa_m12_causal_dq_kernel(
    dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_dqt, stride_dqh, stride_dqd,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _swa_m12_causal_dq_body(
        dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
        bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
        stride_dqt, stride_dqh, stride_dqd,
        stride_dot, stride_doh, stride_dod,
        stride_delta_h, stride_delta_t,
        stride_lse_h, stride_lse_t,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE, HEAD_DIM, BLOCK_D,
        BLOCK_M, BLOCK_N, USE_TILE_MIX_HINT,
    )


@triton.jit
def _swa_m12_causal_dkdv_kernel_raw(
    dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
    do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_dkt, stride_dkh, stride_dkd,
    stride_dvt, stride_dvh, stride_dvd,
    stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_PARTIAL_WS: tl.constexpr, SPLIT_THRESH: tl.constexpr,
    MAX_SPLIT_COLS: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
):
    _swa_m12_causal_dkdv_body(
        dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
        do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
        bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
        stride_dkt, stride_dkh, stride_dkd,
        stride_dvt, stride_dvh, stride_dvd,
        stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
        stride_dot, stride_doh, stride_dod,
        stride_delta_h, stride_delta_t,
        stride_lse_h, stride_lse_t,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE, HEAD_DIM, BLOCK_D,
        BLOCK_M, BLOCK_N, HAS_PARTIAL_WS, SPLIT_THRESH, MAX_SPLIT_COLS, USE_TILE_MIX_HINT,
    )


@triton.autotune(configs=_get_bwd_autotune_configs(), key=["HEAD_DIM", "NUM_Q_HEADS", "NUM_KV_HEADS", "HAS_PARTIAL_WS"])
@triton.jit
def _swa_m12_causal_dkdv_kernel(
    dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
    do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_dkt, stride_dkh, stride_dkd,
    stride_dvt, stride_dvh, stride_dvd,
    stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    HAS_PARTIAL_WS: tl.constexpr, SPLIT_THRESH: tl.constexpr,
    MAX_SPLIT_COLS: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _swa_m12_causal_dkdv_body(
        dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
        do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, causal_band_ptr,
        bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
        stride_dkt, stride_dkh, stride_dkd,
        stride_dvt, stride_dvh, stride_dvd,
        stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
        stride_dot, stride_doh, stride_dod,
        stride_delta_h, stride_delta_t,
        stride_lse_h, stride_lse_t,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE, HEAD_DIM, BLOCK_D,
        BLOCK_M, BLOCK_N, HAS_PARTIAL_WS, SPLIT_THRESH, MAX_SPLIT_COLS, USE_TILE_MIX_HINT,
    )


# ---------------------------------------------------------------------------
# Preprocess & Split-Q Reduction Kernels
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config(kwargs={"BLOCK_SIZE": 32}),
        triton.Config(kwargs={"BLOCK_SIZE": 64}),
        triton.Config(kwargs={"BLOCK_SIZE": 128}),
        triton.Config(kwargs={"BLOCK_SIZE": 256}),
        triton.Config(kwargs={"BLOCK_SIZE": 512}),
        triton.Config(kwargs={"BLOCK_SIZE": 1024}),
    ],
    key=["HEAD_DIM"],
)
@triton.jit
def _swa_m12_bwd_preprocess(
    d_ptr, o_ptr, do_ptr, num_tokens,
    d_stride_h, d_stride_t,
    o_stride_t, o_stride_h, o_stride_d,
    do_stride_t, do_stride_h, do_stride_d,
    NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(num_tokens, BLOCK_SIZE)
    num_tasks = num_blocks * NUM_HEADS
    for task_id in range(pid, num_tasks, n_progs):
        block_id = task_id // NUM_HEADS
        head_id = task_id % NUM_HEADS
        t_offs = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        t_mask = t_offs < num_tokens
        o = tl.load(
            o_ptr + t_offs[:, None] * o_stride_t + head_id * o_stride_h + tl.arange(0, HEAD_DIM)[None, :] * o_stride_d,
            mask=t_mask[:, None], other=0.0,
        )
        do = tl.load(
            do_ptr + t_offs[:, None] * do_stride_t + head_id * do_stride_h + tl.arange(0, HEAD_DIM)[None, :] * do_stride_d,
            mask=t_mask[:, None], other=0.0,
        )
        delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
        tl.store(d_ptr + head_id * d_stride_h + t_offs * d_stride_t, delta, mask=t_mask)


@triton.jit
def _swa_m12_reduce_dkdv(
    dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr,
    stride_dkt, stride_dkh, stride_dkd,
    stride_dvt, stride_dvh, stride_dvd,
    stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
    NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    NUM_CUBE_CORES: tl.constexpr,
    SPLIT_THRESH: tl.constexpr, MAX_SPLIT_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    die_cores = max(1, NUM_CUBE_CORES // 2)

    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_start = tl.load(cu_total_seq_lens_ptr + b_id).to(tl.int32)
        kv_end = tl.load(cu_total_seq_lens_ptr + b_id + 1).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_seq_len = kv_end - kv_start
        kv_computed_len = kv_seq_len - q_seq_len
        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)
        num_kv_chunks = tl.cdiv(kv_seq_len, BLOCK_N)
        h_die = NUM_KV_HEADS // 2 if (NUM_KV_HEADS >= 2 and NUM_KV_HEADS % 2 == 0) else NUM_KV_HEADS
        eff_die_cores = die_cores if (NUM_KV_HEADS >= 2 and NUM_KV_HEADS % 2 == 0) else NUM_CUBE_CORES

        if kv_computed_len == 0:
            if (num_kv_chunks * h_die < 2 * eff_die_cores) and (num_q_chunks > SPLIT_THRESH):
                n_split = min(min(num_kv_chunks, MAX_SPLIT_COLS), max(num_q_chunks - SPLIT_THRESH, 0))
                s_split = tl.where(num_q_chunks > 10, 3, 2)
                total_tasks = n_split * NUM_KV_HEADS
                REDUCE_N: tl.constexpr = 32
                NUM_STRIPS: tl.constexpr = BLOCK_N // REDUCE_N

                for task_id in range(pid, total_tasks, n_progs):
                    kv_col = task_id // NUM_KV_HEADS
                    hkv = task_id % NUM_KV_HEADS
                    kv_block_start = kv_col * BLOCK_N

                    for n_strip in range(0, NUM_STRIPS):
                        n_off = n_strip * REDUCE_N

                        # Sequential dK then dV strip reduction (<= 32 KiB UB total, safe under 248 KiB limit)
                        acc_dk = tl.zeros((REDUCE_N, BLOCK_D), dtype=tl.float32)
                        for s in range(0, s_split):
                            slot = kv_col * s_split + s
                            ws_off = b_id * stride_p_b + hkv * stride_p_h + slot * stride_p_s
                            pdk_ptr = tl.make_block_ptr(
                                base=partial_dk_ptr + ws_off,
                                shape=(BLOCK_N, HEAD_DIM),
                                strides=(stride_p_n, stride_p_d),
                                offsets=(n_off, 0),
                                block_shape=(REDUCE_N, BLOCK_D),
                                order=(1, 0),
                            )
                            acc_dk += tl.load(pdk_ptr, boundary_check=(0, 1), padding_option="zero")

                        cur_dk_block_ptr = tl.make_block_ptr(
                            base=dk_ptr + kv_start * stride_dkt + hkv * stride_dkh,
                            shape=(kv_seq_len, HEAD_DIM),
                            strides=(stride_dkt, stride_dkd),
                            offsets=(kv_block_start.to(tl.int32) + n_off, 0),
                            block_shape=(REDUCE_N, BLOCK_D),
                            order=(1, 0),
                        )
                        tl.store(cur_dk_block_ptr, acc_dk.to(dk_ptr.type.element_ty), boundary_check=(0, 1))

                        acc_dv = tl.zeros((REDUCE_N, BLOCK_D), dtype=tl.float32)
                        for s in range(0, s_split):
                            slot = kv_col * s_split + s
                            ws_off = b_id * stride_p_b + hkv * stride_p_h + slot * stride_p_s
                            pdv_ptr = tl.make_block_ptr(
                                base=partial_dv_ptr + ws_off,
                                shape=(BLOCK_N, HEAD_DIM),
                                strides=(stride_p_n, stride_p_d),
                                offsets=(n_off, 0),
                                block_shape=(REDUCE_N, BLOCK_D),
                                order=(1, 0),
                            )
                            acc_dv += tl.load(pdv_ptr, boundary_check=(0, 1), padding_option="zero")

                        cur_dv_block_ptr = tl.make_block_ptr(
                            base=dv_ptr + kv_start * stride_dvt + hkv * stride_dvh,
                            shape=(kv_seq_len, HEAD_DIM),
                            strides=(stride_dvt, stride_dvd),
                            offsets=(kv_block_start.to(tl.int32) + n_off, 0),
                            block_shape=(REDUCE_N, BLOCK_D),
                            order=(1, 0),
                        )
                        tl.store(cur_dv_block_ptr, acc_dv.to(dv_ptr.type.element_ty), boundary_check=(0, 1))


# ---------------------------------------------------------------------------
# Host Entrypoints
# ---------------------------------------------------------------------------

def _default_cv_launch_kwargs() -> Dict[str, Any]:
    return {
        "limit_auto_multi_buffer_buffer": "no-limit",
        "hfusion_enable_multiple_consumer_fusion": True,
        "intra_cache_num": 3,
        "inter_cache_num": 2,
    }


def swa_m12_causal_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_total_seq_lens: torch.Tensor,
    is_causal: bool = True,
    local_window_size: Optional[int] = None,
    global_window_size: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    gqa_interleave: bool = False,
    output_f32: bool = False,
    cv_knobs: Optional[Dict[str, Any]] = None,
    use_tile_mix_hint: bool = True,
) -> Tuple[torch.Tensor, ...]:
    assert is_causal, "swa_m12_causal_fwd_impl is specialized for causal attention"
    assert global_window_size in (None, 0), "swa_m12_causal_fwd_impl does not use sink global_window"

    bsz = cu_q_lens.shape[0] - 1
    _, num_q_heads, head_dim = q.shape
    _, num_kv_heads, _ = k.shape
    o = torch.zeros_like(q, memory_format=torch.contiguous_format)
    softmax_lse = torch.zeros((num_q_heads, q.shape[0]), dtype=torch.float32, device=q.device) + float("-inf")
    if softmax_scale is None:
        softmax_scale = 1.0 / (head_dim ** 0.5)

    if output_f32:
        o_f32 = torch.zeros_like(q, dtype=torch.float32)
        of32_st, of32_sh, of32_sd = o_f32.stride(0), o_f32.stride(1), o_f32.stride(2)
    else:
        o_f32 = None
        of32_st, of32_sh, of32_sd = 0, 0, 0

    cube_num = get_num_cores("cube")
    grid = (cube_num,)
    launch_kwargs = _default_cv_launch_kwargs()

    if cv_knobs is not None:
        launch_kwargs.update(cv_knobs)
        bm = launch_kwargs.pop("BLOCK_M", 128)
        bn = launch_kwargs.pop("BLOCK_N", 128)
        causal_band = get_causal_tril_band(bm, bn, device=q.device)
        _swa_m12_causal_fwd_kernel_raw[grid](
            o, o_f32, softmax_lse, q, k, v, causal_band, bsz, cu_q_lens, cu_total_seq_lens, softmax_scale,
            o.stride(0), o.stride(1), o.stride(2),
            of32_st, of32_sh, of32_sd,
            softmax_lse.stride(0), softmax_lse.stride(1),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            num_q_heads, num_kv_heads, gqa_interleave, head_dim, head_dim,
            output_f32, bm, bn, use_tile_mix_hint,
            **launch_kwargs,
        )
    else:
        launch_kwargs["enable_buffer_insert_optimization"] = True
        launch_kwargs["enable_ub_refine_opt"] = True
        causal_band = get_causal_tril_band(128, 128, device=q.device)
        _swa_m12_causal_fwd_kernel[grid](
            o, o_f32, softmax_lse, q, k, v, causal_band, bsz, cu_q_lens, cu_total_seq_lens, softmax_scale,
            o.stride(0), o.stride(1), o.stride(2),
            of32_st, of32_sh, of32_sd,
            softmax_lse.stride(0), softmax_lse.stride(1),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            num_q_heads, num_kv_heads, gqa_interleave, head_dim, head_dim,
            output_f32, use_tile_mix_hint,
            **launch_kwargs,
        )
    if output_f32:
        return o, softmax_lse, o_f32
    return o, softmax_lse


def swa_m12_causal_bwd_impl(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_q_lens: torch.Tensor,
    cu_total_seq_lens: torch.Tensor,
    is_causal: bool = True,
    local_window_size: Optional[int] = None,
    global_window_size: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    gqa_interleave: bool = False,
    enable_split_q: bool = True,
    split_thresh: int = _DEFAULT_SPLIT_THRESH,
    cv_knobs_dq: Optional[Dict[str, Any]] = None,
    cv_knobs_dkdv: Optional[Dict[str, Any]] = None,
    use_tile_mix_hint: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert is_causal, "swa_m12_causal_bwd_impl is specialized for causal attention"
    assert global_window_size in (None, 0), "swa_m12_causal_bwd_impl does not use sink global_window"

    bsz = cu_q_lens.shape[0] - 1
    tot_q_toks, num_q_heads, head_dim = q.shape
    _, num_kv_heads, _ = k.shape

    delta = torch.zeros((num_q_heads, tot_q_toks), dtype=torch.float32, device=q.device)
    o = o.contiguous()
    do = do.contiguous()

    num_vecs = get_num_cores("vector")
    _swa_m12_bwd_preprocess[(num_vecs,)](
        delta, o, do, tot_q_toks,
        delta.stride(0), delta.stride(1),
        o.stride(0), o.stride(1), o.stride(2),
        do.stride(0), do.stride(1), do.stride(2),
        num_q_heads, head_dim,
    )
    if softmax_scale is None:
        softmax_scale = 1.0 / (head_dim ** 0.5)

    dq = torch.zeros_like(q, memory_format=torch.contiguous_format)
    dk = torch.zeros_like(k, memory_format=torch.contiguous_format)
    dv = torch.zeros_like(v, memory_format=torch.contiguous_format)

    cube_num = get_num_cores("cube")
    grid = (cube_num,)

    # Allocate fixed-shape Split-Q workspace ONLY for small total sequence lengths (<= 2048/seq)
    # Zero D2H: purely static decision from host tensor shape & enable_split_q flag.
    h_die = num_kv_heads // 2 if (num_kv_heads >= 2 and num_kv_heads % 2 == 0) else num_kv_heads
    die_cores = max(1, cube_num // 2) if (num_kv_heads >= 2 and num_kv_heads % 2 == 0) else cube_num
    approx_chunks = (tot_q_toks // max(bsz, 1) + 127) // 128
    has_partial_ws = bool(
        enable_split_q
        and (tot_q_toks == k.shape[0])
        and (approx_chunks * h_die < 2 * die_cores)
        and (approx_chunks > split_thresh)
    )
    if has_partial_ws:
        num_slots = _MAX_SPLIT_COLS * _MAX_SPLIT_SLICES
        partial_dk = torch.empty((bsz, num_kv_heads, num_slots, 128, head_dim), dtype=torch.float32, device=q.device)
        partial_dv = torch.empty((bsz, num_kv_heads, num_slots, 128, head_dim), dtype=torch.float32, device=q.device)
        p_sb, p_sh, p_ss, p_sn, p_sd = (
            partial_dk.stride(0), partial_dk.stride(1), partial_dk.stride(2),
            partial_dk.stride(3), partial_dk.stride(4),
        )
    else:
        partial_dk = dk
        partial_dv = dv
        p_sb = p_sh = p_ss = p_sn = p_sd = 0

    dkdv_kwargs = _default_cv_launch_kwargs()
    dkdv_kwargs["intra_cache_num"] = 1
    if cv_knobs_dkdv is not None:
        dkdv_kwargs.update(cv_knobs_dkdv)
        bm = dkdv_kwargs.pop("BLOCK_M", 128)
        bn = dkdv_kwargs.pop("BLOCK_N", 128)
        causal_band_dkdv = get_causal_tril_band(bm, bn, device=q.device)
        _swa_m12_causal_dkdv_kernel_raw[grid](
            dk, dv, partial_dk, partial_dv, do, delta, softmax_lse, q, k, v, causal_band_dkdv,
            bsz, cu_q_lens, cu_total_seq_lens, softmax_scale,
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
            p_sb, p_sh, p_ss, p_sn, p_sd,
            do.stride(0), do.stride(1), do.stride(2),
            delta.stride(0), delta.stride(1),
            softmax_lse.stride(0), softmax_lse.stride(1),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            num_q_heads, num_kv_heads, gqa_interleave, head_dim, head_dim,
            bm, bn, has_partial_ws, split_thresh, _MAX_SPLIT_COLS, use_tile_mix_hint,
            **dkdv_kwargs,
        )
    else:
        causal_band_dkdv = get_causal_tril_band(128, 128, device=q.device)
        _swa_m12_causal_dkdv_kernel[grid](
            dk, dv, partial_dk, partial_dv, do, delta, softmax_lse, q, k, v, causal_band_dkdv,
            bsz, cu_q_lens, cu_total_seq_lens, softmax_scale,
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
            p_sb, p_sh, p_ss, p_sn, p_sd,
            do.stride(0), do.stride(1), do.stride(2),
            delta.stride(0), delta.stride(1),
            softmax_lse.stride(0), softmax_lse.stride(1),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            num_q_heads, num_kv_heads, gqa_interleave, head_dim, head_dim,
            has_partial_ws, split_thresh, _MAX_SPLIT_COLS, use_tile_mix_hint,
            **dkdv_kwargs,
        )

    if has_partial_ws:
        _swa_m12_reduce_dkdv[(num_vecs,)](
            dk, dv, partial_dk, partial_dv,
            bsz, cu_q_lens, cu_total_seq_lens,
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
            p_sb, p_sh, p_ss, p_sn, p_sd,
            num_kv_heads, head_dim, 128, 128, head_dim, cube_num, split_thresh, _MAX_SPLIT_COLS,
        )

    dq_kwargs = _default_cv_launch_kwargs()
    if cv_knobs_dq is not None:
        dq_kwargs.update(cv_knobs_dq)
        bm = dq_kwargs.pop("BLOCK_M", 128)
        bn = dq_kwargs.pop("BLOCK_N", 128)
        causal_band_dq = get_causal_tril_band(bm, bn, device=q.device)
        _swa_m12_causal_dq_kernel_raw[grid](
            dq, do, delta, softmax_lse, q, k, v, causal_band_dq,
            bsz, cu_q_lens, cu_total_seq_lens, softmax_scale,
            dq.stride(0), dq.stride(1), dq.stride(2),
            do.stride(0), do.stride(1), do.stride(2),
            delta.stride(0), delta.stride(1),
            softmax_lse.stride(0), softmax_lse.stride(1),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            num_q_heads, num_kv_heads, gqa_interleave, head_dim, head_dim,
            bm, bn, use_tile_mix_hint,
            **dq_kwargs,
        )
    else:
        causal_band_dq = get_causal_tril_band(128, 128, device=q.device)
        _swa_m12_causal_dq_kernel[grid](
            dq, do, delta, softmax_lse, q, k, v, causal_band_dq,
            bsz, cu_q_lens, cu_total_seq_lens, softmax_scale,
            dq.stride(0), dq.stride(1), dq.stride(2),
            do.stride(0), do.stride(1), do.stride(2),
            delta.stride(0), delta.stride(1),
            softmax_lse.stride(0), softmax_lse.stride(1),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            num_q_heads, num_kv_heads, gqa_interleave, head_dim, head_dim,
            use_tile_mix_hint,
            **dq_kwargs,
        )

    return dq, dk, dv


# Standard swa.py-compatible entrypoint aliases
swa_fwd_impl = swa_m12_causal_fwd_impl
swa_bwd_impl = swa_m12_causal_bwd_impl
