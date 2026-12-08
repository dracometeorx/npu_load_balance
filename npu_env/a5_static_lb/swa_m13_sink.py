"""Milestone M1.3: SWA (with and without Sink) A5 Load-Balanced Kernels.

Built from native `mojo_opset/.../a5/swa.py` (128x128 on-chip accumulation,
`tl.make_block_ptr`) and A5 CV balance knobs (`sdpa.py`):
  - G = 0 (SWA without Sink): 28/28 activation + dual-die 0-13 / 14-27 O(1)
    Serpentine ZigZag + 3-segment full/partial split (mask-free interior).
  - G > 0 (SWA with Sink, G=4/16) — two orthogonal routes:
    * Route S1 ("s1" / split_q): O(1) analytic Split-Q (S_MAX=16) on sink
      columns + hoisted 1D `k < G` mask on pure-sink Q-slices + REDUCE_N=32
      tiled `tl.make_block_ptr` epilogue reduction (<= 32 KiB UB).
    * Route S2 ("s2" / narrow_sink): Two-channel execution —
      - Fwd / dQ: narrow-column sink pass (`BLOCK_N_sink in {16, 32}`) on [0, G)
        + local 128x128 pass on [G, L) (zero workspace).
      - dK / dV: persistent single-launch Channel A (`128x128` local [G, L))
        + Channel B (`128 x BLOCK_N_sink` on [0, G) with Q-slice Split-Q)
        + masked [0, G) epilogue reduce.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from mojo_opset.backends.ttx.kernels.npu.utils import get_num_cores
from mojo_opset.backends.ttx.kernels.npu.utils import is_910

try:
    from .swa_m11 import gen_mask_causal_with_window, get_mask_causal_with_window
except ImportError:
    from swa_m11 import gen_mask_causal_with_window, get_mask_causal_with_window


_S1_MAX_SLOTS = 16
_S2_MAX_SLOTS = 12
_NARROW_SINK_BAND_CACHE: Dict[Tuple[str, int, int], torch.Tensor] = {}


def get_narrow_sink_band(block_m: int = 128, block_n_sink: int = 16, device: Any = "npu") -> torch.Tensor:
    """Build or fetch a cached (3*BM, BN_sink) bool band tensor for S2 narrow-sink partial tiles."""
    dev_obj = torch.device(device)
    dev_key = f"{dev_obj.type}:{dev_obj.index if dev_obj.index is not None else 0}"
    cache_key = (dev_key, int(block_m), int(block_n_sink))
    cached = _NARROW_SINK_BAND_CACHE.get(cache_key)
    if cached is not None:
        return cached
    r = torch.arange(3 * block_m, dtype=torch.int32)[:, None] - block_m
    c = torch.arange(block_n_sink, dtype=torch.int32)[None, :]
    band = (r >= c).contiguous().to(device=dev_obj)
    _NARROW_SINK_BAND_CACHE[cache_key] = band
    return band


@triton.jit
def _load_narrow_sink_band(
    sink_band_ptr,
    q_pos,
    sk_start,
    BLOCK_M: tl.constexpr,
    BLOCK_N_SINK: tl.constexpr,
):
    d = q_pos - sk_start
    d_clamped = max(min(d, BLOCK_M), -BLOCK_M)
    r0 = (BLOCK_M + d_clamped).to(tl.int32)
    band_ptr = tl.make_block_ptr(
        base=sink_band_ptr,
        shape=(3 * BLOCK_M, BLOCK_N_SINK),
        strides=(BLOCK_N_SINK, 1),
        offsets=(r0, 0),
        block_shape=(BLOCK_M, BLOCK_N_SINK),
        order=(1, 0),
    )
    return tl.load(band_ptr, boundary_check=(0, 1), padding_option="zero")


def _default_unit_flag() -> bool:
    try:
        return not is_910()
    except Exception:
        return True


# ---------------------------------------------------------------------------
# Pure-Triton Inner Compute Blocks (shared Fwd / dQ / dK-dV)
# ---------------------------------------------------------------------------

@triton.jit
def _m13_acc_fwd(
    acc_ptr, l_i, m_i, q, K_block_ptr, V_block_ptr, mask, qk_scale,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    k_T = tl.trans(k)
    qk = tl.dot(q, k_T) * qk_scale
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
def _m13_bwd_dq_block(
    dq_ptr, d, lse, q, do, K_block_ptr, V_block_ptr, mask, qk_scale,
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


@triton.jit
def _m13_bwd_dkdv_block(
    dk_ptr, dv_ptr, d, lse, Q_block_ptr, DO_block_ptr, k, v, mask, qk_scale,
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


# ---------------------------------------------------------------------------
# Unified Micro-Task Execution Bodies (5-tuple contract, Fwd / dQ / dK-dV)
# ---------------------------------------------------------------------------

@triton.jit
def _m13_exec_fwd_task(
    o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
    causal_mask_ptr, causal_mask_m_size: tl.constexpr, causal_mask_n_size: tl.constexpr, sink_band_ptr,
    q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
    hq, hkv, q_row,
    scale,
    stride_ot, stride_oh, stride_od,
    stride_ot_f32, stride_oh_f32, stride_od_f32,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    OUTPUT_F32: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SINK_MODE: tl.constexpr, BLOCK_N_SINK: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    lse_i_ptr = lse_ptr + hq * stride_lse_h + q_start * stride_lse_t
    q_block_start = q_row * BLOCK_M
    q_block_len = min(BLOCK_M, q_seq_len - q_block_start)
    q_pos = q_block_start + kv_computed_len
    TMPL_GW: tl.constexpr = GLOBAL_WINDOW if SINK_MODE == 1 else 0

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

    num_total_blocks = tl.cdiv(q_pos + q_block_len, BLOCK_N)
    k_act_beg = max(q_pos - LOCAL_WINDOW, 0) // BLOCK_N
    k_act_end = num_total_blocks

    if GLOBAL_WINDOW > 0:
        if SINK_MODE == 2:
            # S2 Narrow-Sink Pass on [0, GLOBAL_WINDOW) with BLOCK_N_SINK (mask-out prebuilt bool band)
            gw_sink_chunks = min(tl.cdiv(GLOBAL_WINDOW, BLOCK_N_SINK), tl.cdiv(q_pos + q_block_len, BLOCK_N_SINK))
            for sj in range(0, gw_sink_chunks):
                sk_start = sj * BLOCK_N_SINK
                sk_valid = ((sk_start + tl.arange(0, BLOCK_N_SINK)) < min(GLOBAL_WINDOW, kv_seq_len))[None, :]
                s_mask = _load_narrow_sink_band(sink_band_ptr, q_pos, sk_start, BLOCK_M, BLOCK_N_SINK) & sk_valid
                cur_sk_ptr = tl.make_block_ptr(
                    base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
                    shape=(kv_seq_len, HEAD_DIM),
                    strides=(stride_kt, stride_kd),
                    offsets=(sk_start.to(tl.int32), 0),
                    block_shape=(BLOCK_N_SINK, BLOCK_D),
                    order=(1, 0),
                )
                cur_sv_ptr = tl.make_block_ptr(
                    base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
                    shape=(kv_seq_len, HEAD_DIM),
                    strides=(stride_vt, stride_vd),
                    offsets=(sk_start.to(tl.int32), 0),
                    block_shape=(BLOCK_N_SINK, BLOCK_D),
                    order=(1, 0),
                )
                acc, l_i, m_i = _m13_acc_fwd(
                    acc, l_i, m_i, cur_q_block, cur_sk_ptr, cur_sv_ptr, s_mask, scale, USE_TILE_MIX_HINT
                )

            # Local [G, 128) overlap only when k_act_beg == 0
            if k_act_beg == 0:
                k_offs0 = tl.arange(0, BLOCK_N)[None, :]
                loc0_band = gen_mask_causal_with_window(
                    causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                    BLOCK_M, BLOCK_N, q_pos, 0, TMPL_GW, LOCAL_WINDOW, q_seq_len, kv_seq_len,
                )
                loc0_mask = loc0_band & ((k_offs0 >= GLOBAL_WINDOW) & (k_offs0 < kv_seq_len))
                cur_k0 = tl.make_block_ptr(
                    base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
                    offsets=(0, 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                )
                cur_v0 = tl.make_block_ptr(
                    base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
                    offsets=(0, 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                )
                acc, l_i, m_i = _m13_acc_fwd(
                    acc, l_i, m_i, cur_q_block, cur_k0, cur_v0, loc0_mask, scale, USE_TILE_MIX_HINT
                )
            loc_beg = max(1, k_act_beg)
        else:
            # S1: Process [0, gw_end) with prebuilt SWA+Sink mask-out template
            gw_end = min(tl.cdiv(GLOBAL_WINDOW, BLOCK_N), num_total_blocks)
            for kv_col in range(0, gw_end):
                kv_block_start = kv_col * BLOCK_N
                kv_valid = ((kv_block_start + tl.arange(0, BLOCK_N)) < kv_seq_len)[None, :]
                mask = gen_mask_causal_with_window(
                    causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                    BLOCK_M, BLOCK_N, q_pos, kv_block_start,
                    TMPL_GW, LOCAL_WINDOW, q_seq_len, kv_seq_len,
                ) & kv_valid
                cur_k = tl.make_block_ptr(
                    base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
                    offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                )
                cur_v = tl.make_block_ptr(
                    base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
                    offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                )
                acc, l_i, m_i = _m13_acc_fwd(
                    acc, l_i, m_i, cur_q_block, cur_k, cur_v, mask, scale, USE_TILE_MIX_HINT
                )
            loc_beg = max(gw_end, k_act_beg)
    else:
        loc_beg = k_act_beg

    loc_end = k_act_end
    f_beg = min(loc_end, max(loc_beg, tl.cdiv(max(q_pos + q_block_len - 1 - LOCAL_WINDOW, 0), BLOCK_N)))
    f_end = min(loc_end, max(0, min(q_pos + 1, kv_seq_len) // BLOCK_N))
    f_end = max(f_beg, f_end)

    # Local 3-segment: [loc_beg, f_beg) partial, [f_beg, f_end) full (mask-free), [f_end, loc_end) partial
    for kv_col in range(loc_beg, f_beg):
        kv_block_start = kv_col * BLOCK_N
        kv_valid = ((kv_block_start + tl.arange(0, BLOCK_N)) < kv_seq_len)[None, :]
        mask = gen_mask_causal_with_window(
            causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
            BLOCK_M, BLOCK_N, q_pos, kv_block_start,
            TMPL_GW, LOCAL_WINDOW, q_seq_len, kv_seq_len,
        ) & kv_valid
        cur_k = tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        cur_v = tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        acc, l_i, m_i = _m13_acc_fwd(acc, l_i, m_i, cur_q_block, cur_k, cur_v, mask, scale, USE_TILE_MIX_HINT)

    for kv_col in range(f_beg, f_end):
        kv_block_start = kv_col * BLOCK_N
        cur_k = tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        cur_v = tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        acc, l_i, m_i = _m13_acc_fwd(acc, l_i, m_i, cur_q_block, cur_k, cur_v, True, scale, USE_TILE_MIX_HINT)

    for kv_col in range(f_end, loc_end):
        kv_block_start = kv_col * BLOCK_N
        kv_valid = ((kv_block_start + tl.arange(0, BLOCK_N)) < kv_seq_len)[None, :]
        mask = gen_mask_causal_with_window(
            causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
            BLOCK_M, BLOCK_N, q_pos, kv_block_start,
            TMPL_GW, LOCAL_WINDOW, q_seq_len, kv_seq_len,
        ) & kv_valid
        cur_k = tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        cur_v = tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        acc, l_i, m_i = _m13_acc_fwd(acc, l_i, m_i, cur_q_block, cur_k, cur_v, mask, scale, USE_TILE_MIX_HINT)

    lse_i = m_i + tl.math.log(l_i)
    lse_i_offs = (q_block_start + tl.arange(0, BLOCK_M)).to(tl.int32)
    tl.store(lse_i_ptr + lse_i_offs * stride_lse_t, lse_i, mask=(lse_i_offs < q_seq_len))

    cur_o_block_ptr = tl.make_block_ptr(
        base=o_ptr + q_start * stride_ot + hq * stride_oh,
        shape=(q_seq_len, HEAD_DIM), strides=(stride_ot, stride_od),
        offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
    )
    accumulator = acc / l_i[:, None]
    tl.store(cur_o_block_ptr, accumulator.to(o_ptr.type.element_ty), boundary_check=(0, 1))
    if OUTPUT_F32:
        cur_o_f32_block_ptr = tl.make_block_ptr(
            base=o_f32_ptr + q_start * stride_ot_f32 + hq * stride_oh_f32,
            shape=(q_seq_len, HEAD_DIM), strides=(stride_ot_f32, stride_od_f32),
            offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
        )
        tl.store(cur_o_f32_block_ptr, accumulator, boundary_check=(0, 1))


@triton.jit
def _m13_exec_dq_task(
    dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
    causal_mask_ptr, causal_mask_m_size: tl.constexpr, causal_mask_n_size: tl.constexpr, sink_band_ptr,
    q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
    hq, hkv, q_row, scale,
    stride_dqt, stride_dqh, stride_dqd,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SINK_MODE: tl.constexpr, BLOCK_N_SINK: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    delta_i_ptr = delta_ptr + q_start * stride_delta_t + hq * stride_delta_h
    lse_i_ptr = lse_ptr + hq * stride_lse_h + q_start * stride_lse_t
    q_block_start = q_row * BLOCK_M
    q_block_len = min(BLOCK_M, q_seq_len - q_block_start)
    q_pos = q_block_start + kv_computed_len
    TMPL_GW: tl.constexpr = GLOBAL_WINDOW if SINK_MODE == 1 else 0

    cur_q_block_ptr = tl.make_block_ptr(
        base=q_ptr + q_start * stride_qt + hq * stride_qh,
        shape=(q_seq_len, HEAD_DIM), strides=(stride_qt, stride_qd),
        offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
    )
    cur_q_block = tl.load(cur_q_block_ptr, boundary_check=(0, 1), padding_option="zero")

    cur_do_block_ptr = tl.make_block_ptr(
        base=do_ptr + q_start * stride_dot + hq * stride_doh,
        shape=(q_seq_len, HEAD_DIM), strides=(stride_dot, stride_dod),
        offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
    )
    cur_do_block = tl.load(cur_do_block_ptr, boundary_check=(0, 1), padding_option="zero")

    q_offs = q_block_start + tl.arange(0, BLOCK_M)
    cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
    cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)
    dq = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    num_total_blocks = tl.cdiv(q_pos + q_block_len, BLOCK_N)
    k_act_beg = max(q_pos - LOCAL_WINDOW, 0) // BLOCK_N
    k_act_end = num_total_blocks

    if GLOBAL_WINDOW > 0:
        if SINK_MODE == 2:
            gw_sink_chunks = min(tl.cdiv(GLOBAL_WINDOW, BLOCK_N_SINK), tl.cdiv(q_pos + q_block_len, BLOCK_N_SINK))
            for sj in range(0, gw_sink_chunks):
                sk_start = sj * BLOCK_N_SINK
                sk_valid = ((sk_start + tl.arange(0, BLOCK_N_SINK)) < min(GLOBAL_WINDOW, kv_seq_len))[None, :]
                s_mask = _load_narrow_sink_band(sink_band_ptr, q_pos, sk_start, BLOCK_M, BLOCK_N_SINK) & sk_valid
                cur_sk_ptr = tl.make_block_ptr(
                    base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
                    offsets=(sk_start.to(tl.int32), 0), block_shape=(BLOCK_N_SINK, BLOCK_D), order=(1, 0),
                )
                cur_sv_ptr = tl.make_block_ptr(
                    base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
                    offsets=(sk_start.to(tl.int32), 0), block_shape=(BLOCK_N_SINK, BLOCK_D), order=(1, 0),
                )
                dq = _m13_bwd_dq_block(
                    dq, cur_delta, cur_lse, cur_q_block, cur_do_block,
                    cur_sk_ptr, cur_sv_ptr, s_mask, scale, USE_TILE_MIX_HINT,
                )

            if k_act_beg == 0:
                k_offs0 = tl.arange(0, BLOCK_N)[None, :]
                loc0_band = gen_mask_causal_with_window(
                    causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                    BLOCK_M, BLOCK_N, q_pos, 0, TMPL_GW, LOCAL_WINDOW, q_seq_len, kv_seq_len,
                )
                loc0_mask = loc0_band & ((k_offs0 >= GLOBAL_WINDOW) & (k_offs0 < kv_seq_len))
                cur_k0 = tl.make_block_ptr(
                    base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
                    offsets=(0, 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                )
                cur_v0 = tl.make_block_ptr(
                    base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
                    offsets=(0, 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                )
                dq = _m13_bwd_dq_block(
                    dq, cur_delta, cur_lse, cur_q_block, cur_do_block,
                    cur_k0, cur_v0, loc0_mask, scale, USE_TILE_MIX_HINT,
                )
            loc_beg = max(1, k_act_beg)
        else:
            gw_end = min(tl.cdiv(GLOBAL_WINDOW, BLOCK_N), num_total_blocks)
            for kv_col in range(0, gw_end):
                kv_block_start = kv_col * BLOCK_N
                kv_valid = ((kv_block_start + tl.arange(0, BLOCK_N)) < kv_seq_len)[None, :]
                mask = gen_mask_causal_with_window(
                    causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                    BLOCK_M, BLOCK_N, q_pos, kv_block_start,
                    TMPL_GW, LOCAL_WINDOW, q_seq_len, kv_seq_len,
                ) & kv_valid
                cur_k = tl.make_block_ptr(
                    base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
                    offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                )
                cur_v = tl.make_block_ptr(
                    base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
                    offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                )
                dq = _m13_bwd_dq_block(
                    dq, cur_delta, cur_lse, cur_q_block, cur_do_block,
                    cur_k, cur_v, mask, scale, USE_TILE_MIX_HINT,
                )
            loc_beg = max(gw_end, k_act_beg)
    else:
        loc_beg = k_act_beg

    loc_end = k_act_end
    f_beg = min(loc_end, max(loc_beg, tl.cdiv(max(q_pos + q_block_len - 1 - LOCAL_WINDOW, 0), BLOCK_N)))
    f_end = min(loc_end, max(0, min(q_pos + 1, kv_seq_len) // BLOCK_N))
    f_end = max(f_beg, f_end)

    for kv_col in range(loc_beg, f_beg):
        kv_block_start = kv_col * BLOCK_N
        kv_valid = ((kv_block_start + tl.arange(0, BLOCK_N)) < kv_seq_len)[None, :]
        mask = gen_mask_causal_with_window(
            causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
            BLOCK_M, BLOCK_N, q_pos, kv_block_start,
            TMPL_GW, LOCAL_WINDOW, q_seq_len, kv_seq_len,
        ) & kv_valid
        cur_k = tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        cur_v = tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        dq = _m13_bwd_dq_block(
            dq, cur_delta, cur_lse, cur_q_block, cur_do_block, cur_k, cur_v, mask, scale, USE_TILE_MIX_HINT
        )

    for kv_col in range(f_beg, f_end):
        kv_block_start = kv_col * BLOCK_N
        cur_k = tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        cur_v = tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        dq = _m13_bwd_dq_block(
            dq, cur_delta, cur_lse, cur_q_block, cur_do_block, cur_k, cur_v, True, scale, USE_TILE_MIX_HINT
        )

    for kv_col in range(f_end, loc_end):
        kv_block_start = kv_col * BLOCK_N
        kv_valid = ((kv_block_start + tl.arange(0, BLOCK_N)) < kv_seq_len)[None, :]
        mask = gen_mask_causal_with_window(
            causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
            BLOCK_M, BLOCK_N, q_pos, kv_block_start,
            TMPL_GW, LOCAL_WINDOW, q_seq_len, kv_seq_len,
        ) & kv_valid
        cur_k = tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        cur_v = tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        )
        dq = _m13_bwd_dq_block(
            dq, cur_delta, cur_lse, cur_q_block, cur_do_block, cur_k, cur_v, mask, scale, USE_TILE_MIX_HINT
        )

    cur_dq_block_ptr = tl.make_block_ptr(
        base=dq_ptr + q_start * stride_dqt + hq * stride_dqh,
        shape=(q_seq_len, HEAD_DIM), strides=(stride_dqt, stride_dqd),
        offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
    )
    tl.store(cur_dq_block_ptr, dq.to(dq_ptr.type.element_ty), boundary_check=(0, 1))


@triton.jit
def _m13_exec_dkdv_local_128(
    dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
    do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
    causal_mask_ptr, causal_mask_m_size: tl.constexpr, causal_mask_n_size: tl.constexpr,
    b_id, q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
    hkv, kv_col,
    p_top_beg, p_top_end, f_beg, f_end, p_bot_beg, p_bot_end,
    out_mode, out_slot,
    IS_GW_COL: tl.constexpr,
    EXCLUDE_SINK_BAND: tl.constexpr,
    scale,
    stride_dkt, stride_dkh, stride_dkd,
    stride_dvt, stride_dvh, stride_dvd,
    stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr, SINK_MODE: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_PARTIAL_WS: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
):
    """Unified 5-tuple dK/dV 128x128 body: (hkv, kv_col, p_top/p_bot, f_mid, out_mode/slot)."""
    TMPL_GW: tl.constexpr = GLOBAL_WINDOW if SINK_MODE == 1 else 0
    kv_block_start = kv_col * BLOCK_N
    cur_k_block = tl.load(
        tl.make_block_ptr(
            base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        ),
        boundary_check=(0, 1), padding_option="zero",
    )
    cur_v_block = tl.load(
        tl.make_block_ptr(
            base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
            shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
            offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
        ),
        boundary_check=(0, 1), padding_option="zero",
    )

    dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

    for q_head_rpt in range(NUM_Q_HEADS // NUM_KV_HEADS):
        if GQA_INTERLEAVE:
            q_head_id = NUM_KV_HEADS * q_head_rpt + hkv
        else:
            q_head_id = q_head_rpt + hkv * (NUM_Q_HEADS // NUM_KV_HEADS)

        lse_i_ptr = lse_ptr + q_head_id * stride_lse_h + q_start * stride_lse_t
        delta_i_ptr = delta_ptr + q_head_id * stride_delta_h + q_start * stride_delta_t

        # Segment 1: p_top (mask-out prebuilt 16 KiB bool template + 1D valid/exclude checks)
        for q_block_id in range(p_top_beg, p_top_end):
            q_block_start = q_block_id * BLOCK_M
            q_offs = q_block_start + tl.arange(0, BLOCK_M)
            q_pos = q_block_start + kv_computed_len
            band_mask = gen_mask_causal_with_window(
                causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                BLOCK_M, BLOCK_N, q_pos, kv_block_start,
                TMPL_GW, LOCAL_WINDOW, q_seq_len, kv_seq_len,
            )
            q_valid = (q_offs < q_seq_len)[:, None]
            k_offs = (kv_block_start + tl.arange(0, BLOCK_N))[None, :]
            if EXCLUDE_SINK_BAND:
                col_ok = (k_offs >= GLOBAL_WINDOW) & (k_offs < kv_seq_len)
            else:
                col_ok = k_offs < kv_seq_len
            mask = (band_mask & q_valid) & col_ok
            cur_q = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM), strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
            )
            cur_do = tl.make_block_ptr(
                base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                shape=(q_seq_len, HEAD_DIM), strides=(stride_dot, stride_dod),
                offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
            )
            cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
            cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)
            dk, dv = _m13_bwd_dkdv_block(
                dk, dv, cur_delta, cur_lse, cur_q, cur_do,
                cur_k_block, cur_v_block, mask, scale, USE_TILE_MIX_HINT,
            )

        # Segment 2: full interior (mask=True for local, or hoisted 1D sink mask for S1 pure-sink slices)
        for q_block_id in range(f_beg, f_end):
            q_block_start = q_block_id * BLOCK_M
            q_offs = q_block_start + tl.arange(0, BLOCK_M)
            cur_q = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM), strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
            )
            cur_do = tl.make_block_ptr(
                base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                shape=(q_seq_len, HEAD_DIM), strides=(stride_dot, stride_dod),
                offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
            )
            cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
            cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)
            if IS_GW_COL:
                k_offs = (kv_block_start + tl.arange(0, BLOCK_N))[None, :]
                sink_2d_mask = tl.broadcast_to((k_offs < GLOBAL_WINDOW) & (k_offs < kv_seq_len), (BLOCK_M, BLOCK_N))
                dk, dv = _m13_bwd_dkdv_block(
                    dk, dv, cur_delta, cur_lse, cur_q, cur_do,
                    cur_k_block, cur_v_block, sink_2d_mask, scale, USE_TILE_MIX_HINT,
                )
            else:
                dk, dv = _m13_bwd_dkdv_block(
                    dk, dv, cur_delta, cur_lse, cur_q, cur_do,
                    cur_k_block, cur_v_block, True, scale, USE_TILE_MIX_HINT,
                )

        # Segment 3: p_bot (bottom anti-diag / OOB Q/KV tail via mask-out bool template)
        for q_block_id in range(p_bot_beg, p_bot_end):
            q_block_start = q_block_id * BLOCK_M
            q_offs = q_block_start + tl.arange(0, BLOCK_M)
            q_pos = q_block_start + kv_computed_len
            band_mask = gen_mask_causal_with_window(
                causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                BLOCK_M, BLOCK_N, q_pos, kv_block_start,
                TMPL_GW, LOCAL_WINDOW, q_seq_len, kv_seq_len,
            )
            q_valid = (q_offs < q_seq_len)[:, None]
            k_offs = (kv_block_start + tl.arange(0, BLOCK_N))[None, :]
            if EXCLUDE_SINK_BAND:
                col_ok = (k_offs >= GLOBAL_WINDOW) & (k_offs < kv_seq_len)
            else:
                col_ok = k_offs < kv_seq_len
            mask = (band_mask & q_valid) & col_ok
            cur_q = tl.make_block_ptr(
                base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                shape=(q_seq_len, HEAD_DIM), strides=(stride_qt, stride_qd),
                offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
            )
            cur_do = tl.make_block_ptr(
                base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                shape=(q_seq_len, HEAD_DIM), strides=(stride_dot, stride_dod),
                offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
            )
            cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
            cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)
            dk, dv = _m13_bwd_dkdv_block(
                dk, dv, cur_delta, cur_lse, cur_q, cur_do,
                cur_k_block, cur_v_block, mask, scale, USE_TILE_MIX_HINT,
            )

    tl.extra.cann.extension.compile_hint(dv, "matmul_at_least_once")
    tl.extra.cann.extension.compile_hint(dk, "matmul_at_least_once")

    if HAS_PARTIAL_WS:
        if out_mode == 1:
            ws_off = b_id * stride_p_b + hkv * stride_p_h + out_slot * stride_p_s
            tl.store(
                tl.make_block_ptr(
                    base=partial_dv_ptr + ws_off, shape=(BLOCK_N, HEAD_DIM),
                    strides=(stride_p_n, stride_p_d), offsets=(0, 0),
                    block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                ),
                dv, boundary_check=(0, 1),
            )
            tl.store(
                tl.make_block_ptr(
                    base=partial_dk_ptr + ws_off, shape=(BLOCK_N, HEAD_DIM),
                    strides=(stride_p_n, stride_p_d), offsets=(0, 0),
                    block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                ),
                dk, boundary_check=(0, 1),
            )
        else:
            tl.store(
                tl.make_block_ptr(
                    base=dv_ptr + kv_start * stride_dvt + hkv * stride_dvh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_dvt, stride_dvd),
                    offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                ),
                dv.to(dv_ptr.type.element_ty), boundary_check=(0, 1),
            )
            tl.store(
                tl.make_block_ptr(
                    base=dk_ptr + kv_start * stride_dkt + hkv * stride_dkh,
                    shape=(kv_seq_len, HEAD_DIM), strides=(stride_dkt, stride_dkd),
                    offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
                ),
                dk.to(dk_ptr.type.element_ty), boundary_check=(0, 1),
            )
    else:
        tl.store(
            tl.make_block_ptr(
                base=dv_ptr + kv_start * stride_dvt + hkv * stride_dvh,
                shape=(kv_seq_len, HEAD_DIM), strides=(stride_dvt, stride_dvd),
                offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
            ),
            dv.to(dv_ptr.type.element_ty), boundary_check=(0, 1),
        )
        tl.store(
            tl.make_block_ptr(
                base=dk_ptr + kv_start * stride_dkt + hkv * stride_dkh,
                shape=(kv_seq_len, HEAD_DIM), strides=(stride_dkt, stride_dkd),
                offsets=(kv_block_start.to(tl.int32), 0), block_shape=(BLOCK_N, BLOCK_D), order=(1, 0),
            ),
            dk.to(dk_ptr.type.element_ty), boundary_check=(0, 1),
        )


@triton.jit
def _m13_exec_dkdv_narrow_sink(
    sink_dk_ptr, sink_dv_ptr,
    do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, sink_band_ptr,
    b_id, q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
    hkv, sink_col, q_slice_beg, q_slice_end, out_slot,
    scale,
    stride_s_b, stride_s_h, stride_s_s, stride_s_n, stride_s_d,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    GLOBAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N_SINK: tl.constexpr,
    USE_TILE_MIX_HINT: tl.constexpr,
):
    """S2 Channel B narrow-sink micro-task: [0, G) with BLOCK_N_SINK in {16, 32}."""
    sk_start = sink_col * BLOCK_N_SINK
    if sk_start < min(GLOBAL_WINDOW, kv_seq_len):
        cur_k = tl.load(
            tl.make_block_ptr(
                base=k_ptr + kv_start * stride_kt + hkv * stride_kh,
                shape=(kv_seq_len, HEAD_DIM), strides=(stride_kt, stride_kd),
                offsets=(sk_start.to(tl.int32), 0), block_shape=(BLOCK_N_SINK, BLOCK_D), order=(1, 0),
            ),
            boundary_check=(0, 1), padding_option="zero",
        )
        cur_v = tl.load(
            tl.make_block_ptr(
                base=v_ptr + kv_start * stride_vt + hkv * stride_vh,
                shape=(kv_seq_len, HEAD_DIM), strides=(stride_vt, stride_vd),
                offsets=(sk_start.to(tl.int32), 0), block_shape=(BLOCK_N_SINK, BLOCK_D), order=(1, 0),
            ),
            boundary_check=(0, 1), padding_option="zero",
        )

        dk = tl.zeros((BLOCK_N_SINK, HEAD_DIM), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N_SINK, HEAD_DIM), dtype=tl.float32)
        sk_valid = ((sk_start + tl.arange(0, BLOCK_N_SINK)) < min(GLOBAL_WINDOW, kv_seq_len))[None, :]

        # Partition [q_slice_beg, q_slice_end) into (p_top, f_mid, p_bot)
        full_q_floor = min(sk_start + BLOCK_N_SINK, GLOBAL_WINDOW) - 1 - kv_computed_len
        f_beg = min(q_slice_end, max(q_slice_beg, tl.cdiv(max(full_q_floor, 0), BLOCK_M)))
        f_end = max(f_beg, min(q_slice_end, q_seq_len // BLOCK_M))
        p_top_beg, p_top_end = q_slice_beg, f_beg
        p_bot_beg, p_bot_end = f_end, q_slice_end

        sink_col_2d = tl.broadcast_to(sk_valid, (BLOCK_M, BLOCK_N_SINK))
        FULL_COL_ALIGNED: tl.constexpr = (GLOBAL_WINDOW % BLOCK_N_SINK) == 0

        for q_head_rpt in range(NUM_Q_HEADS // NUM_KV_HEADS):
            if GQA_INTERLEAVE:
                q_head_id = NUM_KV_HEADS * q_head_rpt + hkv
            else:
                q_head_id = q_head_rpt + hkv * (NUM_Q_HEADS // NUM_KV_HEADS)

            lse_i_ptr = lse_ptr + q_head_id * stride_lse_h + q_start * stride_lse_t
            delta_i_ptr = delta_ptr + q_head_id * stride_delta_h + q_start * stride_delta_t

            for q_block_id in range(p_top_beg, p_top_end):
                q_block_start = q_block_id * BLOCK_M
                q_offs = q_block_start + tl.arange(0, BLOCK_M)
                band_mask = _load_narrow_sink_band(
                    sink_band_ptr, q_block_start + kv_computed_len, sk_start, BLOCK_M, BLOCK_N_SINK
                )
                mask = (band_mask & (q_offs[:, None] < q_seq_len)) & sk_valid
                cur_q = tl.make_block_ptr(
                    base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                    shape=(q_seq_len, HEAD_DIM), strides=(stride_qt, stride_qd),
                    offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
                )
                cur_do = tl.make_block_ptr(
                    base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                    shape=(q_seq_len, HEAD_DIM), strides=(stride_dot, stride_dod),
                    offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
                )
                cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
                cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)
                dk, dv = _m13_bwd_dkdv_block(
                    dk, dv, cur_delta, cur_lse, cur_q, cur_do, cur_k, cur_v, mask, scale, USE_TILE_MIX_HINT
                )

            for q_block_id in range(f_beg, f_end):
                q_block_start = q_block_id * BLOCK_M
                q_offs = q_block_start + tl.arange(0, BLOCK_M)
                cur_q = tl.make_block_ptr(
                    base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                    shape=(q_seq_len, HEAD_DIM), strides=(stride_qt, stride_qd),
                    offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
                )
                cur_do = tl.make_block_ptr(
                    base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                    shape=(q_seq_len, HEAD_DIM), strides=(stride_dot, stride_dod),
                    offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
                )
                cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
                cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)
                if FULL_COL_ALIGNED:
                    dk, dv = _m13_bwd_dkdv_block(
                        dk, dv, cur_delta, cur_lse, cur_q, cur_do, cur_k, cur_v, True, scale, USE_TILE_MIX_HINT
                    )
                else:
                    dk, dv = _m13_bwd_dkdv_block(
                        dk, dv, cur_delta, cur_lse, cur_q, cur_do, cur_k, cur_v, sink_col_2d, scale, USE_TILE_MIX_HINT
                    )

            for q_block_id in range(p_bot_beg, p_bot_end):
                q_block_start = q_block_id * BLOCK_M
                q_offs = q_block_start + tl.arange(0, BLOCK_M)
                band_mask = _load_narrow_sink_band(
                    sink_band_ptr, q_block_start + kv_computed_len, sk_start, BLOCK_M, BLOCK_N_SINK
                )
                mask = (band_mask & (q_offs[:, None] < q_seq_len)) & sk_valid
                cur_q = tl.make_block_ptr(
                    base=q_ptr + q_start * stride_qt + q_head_id * stride_qh,
                    shape=(q_seq_len, HEAD_DIM), strides=(stride_qt, stride_qd),
                    offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
                )
                cur_do = tl.make_block_ptr(
                    base=do_ptr + q_start * stride_dot + q_head_id * stride_doh,
                    shape=(q_seq_len, HEAD_DIM), strides=(stride_dot, stride_dod),
                    offsets=(q_block_start.to(tl.int32), 0), block_shape=(BLOCK_M, BLOCK_D), order=(1, 0),
                )
                cur_delta = tl.load(delta_i_ptr + q_offs * stride_delta_t, mask=q_offs < q_seq_len, other=0.0)
                cur_lse = tl.load(lse_i_ptr + q_offs * stride_lse_t, mask=q_offs < q_seq_len, other=0.0)
                dk, dv = _m13_bwd_dkdv_block(
                    dk, dv, cur_delta, cur_lse, cur_q, cur_do, cur_k, cur_v, mask, scale, USE_TILE_MIX_HINT
                )

        ws_off = b_id * stride_s_b + hkv * stride_s_h + out_slot * stride_s_s
        tl.store(
            tl.make_block_ptr(
                base=sink_dv_ptr + ws_off, shape=(BLOCK_N_SINK, HEAD_DIM),
                strides=(stride_s_n, stride_s_d), offsets=(0, 0),
                block_shape=(BLOCK_N_SINK, BLOCK_D), order=(1, 0),
            ),
            dv, boundary_check=(0, 1),
        )
        tl.store(
            tl.make_block_ptr(
                base=sink_dk_ptr + ws_off, shape=(BLOCK_N_SINK, HEAD_DIM),
                strides=(stride_s_n, stride_s_d), offsets=(0, 0),
                block_shape=(BLOCK_N_SINK, BLOCK_D), order=(1, 0),
            ),
            dk, boundary_check=(0, 1),
        )


# ---------------------------------------------------------------------------
# Dual-Die Serpentine ZigZag Kernel Bodies
# ---------------------------------------------------------------------------

@triton.jit
def _swa_m13_fwd_body(
    o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
    causal_mask_ptr, causal_mask_m_size: tl.constexpr, causal_mask_n_size: tl.constexpr, sink_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_ot, stride_oh, stride_od,
    stride_ot_f32, stride_oh_f32, stride_od_f32,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    OUTPUT_F32: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SINK_MODE: tl.constexpr, BLOCK_N_SINK: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
):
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

                _m13_exec_fwd_task(
                    o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
                    causal_mask_ptr, causal_mask_m_size, causal_mask_n_size, sink_band_ptr,
                    q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                    hq, hkv, q_row, scale,
                    stride_ot, stride_oh, stride_od,
                    stride_ot_f32, stride_oh_f32, stride_od_f32,
                    stride_lse_h, stride_lse_t,
                    stride_qt, stride_qh, stride_qd,
                    stride_kt, stride_kh, stride_kd,
                    stride_vt, stride_vh, stride_vd,
                    GLOBAL_WINDOW, LOCAL_WINDOW, HEAD_DIM, BLOCK_D, OUTPUT_F32,
                    BLOCK_M, BLOCK_N, SINK_MODE, BLOCK_N_SINK, USE_TILE_MIX_HINT,
                )
        die_task_cursor += tasks_per_die


@triton.jit
def _swa_m13_dq_body(
    dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
    causal_mask_ptr, causal_mask_m_size: tl.constexpr, causal_mask_n_size: tl.constexpr, sink_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_dqt, stride_dqh, stride_dqd,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SINK_MODE: tl.constexpr, BLOCK_N_SINK: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
):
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

                _m13_exec_dq_task(
                    dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
                    causal_mask_ptr, causal_mask_m_size, causal_mask_n_size, sink_band_ptr,
                    q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                    hq, hkv, q_row, scale,
                    stride_dqt, stride_dqh, stride_dqd,
                    stride_dot, stride_doh, stride_dod,
                    stride_delta_h, stride_delta_t,
                    stride_lse_h, stride_lse_t,
                    stride_qt, stride_qh, stride_qd,
                    stride_kt, stride_kh, stride_kd,
                    stride_vt, stride_vh, stride_vd,
                    GLOBAL_WINDOW, LOCAL_WINDOW, HEAD_DIM, BLOCK_D,
                    BLOCK_M, BLOCK_N, SINK_MODE, BLOCK_N_SINK, USE_TILE_MIX_HINT,
                )
        die_task_cursor += tasks_per_die


@triton.jit
def _swa_m13_dkdv_body(
    dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
    do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
    causal_mask_ptr, causal_mask_m_size: tl.constexpr, causal_mask_n_size: tl.constexpr, sink_band_ptr,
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
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SINK_MODE: tl.constexpr, BLOCK_N_SINK: tl.constexpr,
    S1_MAX_SLOTS: tl.constexpr, S2_MAX_SLOTS: tl.constexpr,
    HAS_PARTIAL_WS: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
):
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
        lw_task = tl.cdiv(LOCAL_WINDOW, BLOCK_M) + 1

        if GLOBAL_WINDOW > 0:
            if SINK_MODE == 1:
                # Route S1: Analytic Split-Q on gw_kv_chunks
                gw_kv_chunks = min(tl.cdiv(GLOBAL_WINDOW, BLOCK_N), num_kv_chunks)
                target_load = max(lw_task, tl.cdiv(num_q_chunks, S1_MAX_SLOTS))
                s_gw = min(S1_MAX_SLOTS, max(1, tl.cdiv(num_q_chunks, target_load)))
                n_gw_items = gw_kv_chunks * s_gw
                n_loc_items = num_kv_chunks - gw_kv_chunks
                items_per_head = n_gw_items + n_loc_items
                tasks_per_die = items_per_head * h_die
                gw_first = tasks_per_die >= (2 * die_cores)

                w_start = die_task_cursor // die_cores
                w_end = tl.cdiv(die_task_cursor + tasks_per_die, die_cores)
                if q_seq_len > 0 and kv_seq_len > 0:
                    for w in range(w_start, w_end):
                        slot_in_wave = tl.where(w % 2 == 0, core_local, die_cores - 1 - core_local)
                        local_task_id = w * die_cores + slot_in_wave - die_task_cursor
                        if local_task_id >= 0 and local_task_id < tasks_per_die:
                            item_idx = local_task_id // h_die
                            hkv = die_id * h_die + (local_task_id % h_die)

                            is_gw_item = tl.where(gw_first, item_idx < n_gw_items, item_idx >= n_loc_items)
                            if is_gw_item:
                                gw_item_idx = tl.where(gw_first, item_idx, item_idx - n_loc_items)
                                kv_col = gw_item_idx // s_gw
                                s_idx = gw_item_idx % s_gw
                                k0 = kv_col * BLOCK_N
                                k1 = min(k0 + BLOCK_N, kv_seq_len)
                                q_act_beg = max(k0 - kv_computed_len, 0) // BLOCK_M
                                q_act_end = num_q_chunks
                                total_q = max(0, q_act_end - q_act_beg)
                                base = total_q // s_gw
                                rem = total_q % s_gw
                                q_sl_beg = q_act_beg + s_idx * base + min(s_idx, rem)
                                q_sl_end = q_sl_beg + base + tl.where(s_idx < rem, 1, 0)

                                q_loc_end = min(tl.cdiv(max(k1 + LOCAL_WINDOW - kv_computed_len, 0), BLOCK_M), num_q_chunks)
                                q_full_limit = q_seq_len // BLOCK_M
                                b1 = min(q_sl_end, max(q_sl_beg, q_loc_end))
                                b2 = min(q_sl_end, max(b1, q_full_limit))
                                if HAS_PARTIAL_WS:
                                    out_mode = tl.where(s_gw > 1, 1, 0)
                                else:
                                    out_mode = 0
                                out_slot = kv_col * s_gw + s_idx

                                _m13_exec_dkdv_local_128(
                                    dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
                                    do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
                                    causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                                    b_id, q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                                    hkv, kv_col, q_sl_beg, b1, b1, b2, b2, q_sl_end,
                                    out_mode, out_slot, True, False, scale,
                                    stride_dkt, stride_dkh, stride_dkd, stride_dvt, stride_dvh, stride_dvd,
                                    stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
                                    stride_dot, stride_doh, stride_dod, stride_delta_h, stride_delta_t,
                                    stride_lse_h, stride_lse_t, stride_qt, stride_qh, stride_qd,
                                    stride_kt, stride_kh, stride_kd, stride_vt, stride_vh, stride_vd,
                                    GLOBAL_WINDOW, LOCAL_WINDOW, SINK_MODE, NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE,
                                    HEAD_DIM, BLOCK_D, BLOCK_M, BLOCK_N, HAS_PARTIAL_WS, USE_TILE_MIX_HINT,
                                )
                            else:
                                loc_idx = tl.where(gw_first, item_idx - n_gw_items, item_idx)
                                kv_col = gw_kv_chunks + loc_idx
                                k0 = kv_col * BLOCK_N
                                k1 = min(k0 + BLOCK_N, kv_seq_len)
                                klen = k1 - k0
                                q_act_beg = max(k0 - kv_computed_len, 0) // BLOCK_M
                                q_act_end = max(q_act_beg, min(tl.cdiv(max(k1 + LOCAL_WINDOW - kv_computed_len, 0), BLOCK_M), num_q_chunks))

                                f_beg_full = min(q_act_end, max(q_act_beg, tl.cdiv(max(k1 - 1 - kv_computed_len, 0), BLOCK_M)))
                                f_end_full = min(q_act_end, min(max(0, (k0 + LOCAL_WINDOW + 1 - kv_computed_len) // BLOCK_M), q_seq_len // BLOCK_M))
                                f_end_full = max(f_beg_full, f_end_full)
                                f_beg = tl.where(klen == BLOCK_N, f_beg_full, q_act_beg)
                                f_end = tl.where(klen == BLOCK_N, f_end_full, q_act_beg)
                                p_top_beg, p_top_end = q_act_beg, min(f_beg, q_act_end)
                                p_bot_beg, p_bot_end = max(f_end, q_act_beg), q_act_end

                                _m13_exec_dkdv_local_128(
                                    dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
                                    do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
                                    causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                                    b_id, q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                                    hkv, kv_col, p_top_beg, p_top_end, f_beg, f_end, p_bot_beg, p_bot_end,
                                    0, 0, False, False, scale,
                                    stride_dkt, stride_dkh, stride_dkd, stride_dvt, stride_dvh, stride_dvd,
                                    stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
                                    stride_dot, stride_doh, stride_dod, stride_delta_h, stride_delta_t,
                                    stride_lse_h, stride_lse_t, stride_qt, stride_qh, stride_qd,
                                    stride_kt, stride_kh, stride_kd, stride_vt, stride_vh, stride_vd,
                                    GLOBAL_WINDOW, LOCAL_WINDOW, SINK_MODE, NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE,
                                    HEAD_DIM, BLOCK_D, BLOCK_M, BLOCK_N, HAS_PARTIAL_WS, USE_TILE_MIX_HINT,
                                )
                die_task_cursor += tasks_per_die
            else:
                # Route S2: Single-launch Channel A (local 128x128 [G, L)) + Channel B (narrow sink [0, G))
                gw_sink_chunks = min(tl.cdiv(GLOBAL_WINDOW, BLOCK_N_SINK), tl.cdiv(kv_seq_len, BLOCK_N_SINK))
                s_sink_base = tl.cdiv(num_q_chunks * BLOCK_N_SINK, max(lw_task * BLOCK_N, 1))
                if BLOCK_N_SINK >= 32 and (num_kv_chunks * h_die < 2 * die_cores):
                    s_sink_base = max(s_sink_base, 2)
                s_sink = min(S2_MAX_SLOTS, max(1, s_sink_base))
                n_loc_items = num_kv_chunks
                n_sink_items = gw_sink_chunks * s_sink
                items_per_head = n_loc_items + n_sink_items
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

                            if item_idx < n_loc_items:
                                # Channel A: local pass over [G, L)
                                kv_col = item_idx
                                k0 = kv_col * BLOCK_N
                                k1 = min(k0 + BLOCK_N, kv_seq_len)
                                klen = k1 - k0
                                eff_k0 = max(k0, GLOBAL_WINDOW)
                                if eff_k0 < k1:
                                    q_act_beg = max(eff_k0 - kv_computed_len, 0) // BLOCK_M
                                    q_act_end = max(q_act_beg, min(tl.cdiv(max(k1 + LOCAL_WINDOW - kv_computed_len, 0), BLOCK_M), num_q_chunks))
                                    if kv_col * BLOCK_N < GLOBAL_WINDOW:
                                        # Col overlaps [0, G): exclude k < G via partial path
                                        _m13_exec_dkdv_local_128(
                                            dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
                                            do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
                                            causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                                            b_id, q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                                            hkv, kv_col, q_act_beg, q_act_end, q_act_end, q_act_end, q_act_end, q_act_end,
                                            0, 0, False, True, scale,
                                            stride_dkt, stride_dkh, stride_dkd, stride_dvt, stride_dvh, stride_dvd,
                                            stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
                                            stride_dot, stride_doh, stride_dod, stride_delta_h, stride_delta_t,
                                            stride_lse_h, stride_lse_t, stride_qt, stride_qh, stride_qd,
                                            stride_kt, stride_kh, stride_kd, stride_vt, stride_vh, stride_vd,
                                            GLOBAL_WINDOW, LOCAL_WINDOW, SINK_MODE, NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE,
                                            HEAD_DIM, BLOCK_D, BLOCK_M, BLOCK_N, False, USE_TILE_MIX_HINT,
                                        )
                                    else:
                                        f_beg_full = min(q_act_end, max(q_act_beg, tl.cdiv(max(k1 - 1 - kv_computed_len, 0), BLOCK_M)))
                                        f_end_full = min(q_act_end, min(max(0, (k0 + LOCAL_WINDOW + 1 - kv_computed_len) // BLOCK_M), q_seq_len // BLOCK_M))
                                        f_end_full = max(f_beg_full, f_end_full)
                                        f_beg = tl.where(klen == BLOCK_N, f_beg_full, q_act_beg)
                                        f_end = tl.where(klen == BLOCK_N, f_end_full, q_act_beg)
                                        p_top_beg, p_top_end = q_act_beg, min(f_beg, q_act_end)
                                        p_bot_beg, p_bot_end = max(f_end, q_act_beg), q_act_end

                                        _m13_exec_dkdv_local_128(
                                            dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
                                            do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
                                            causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                                            b_id, q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                                            hkv, kv_col, p_top_beg, p_top_end, f_beg, f_end, p_bot_beg, p_bot_end,
                                            0, 0, False, False, scale,
                                            stride_dkt, stride_dkh, stride_dkd, stride_dvt, stride_dvh, stride_dvd,
                                            stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
                                            stride_dot, stride_doh, stride_dod, stride_delta_h, stride_delta_t,
                                            stride_lse_h, stride_lse_t, stride_qt, stride_qh, stride_qd,
                                            stride_kt, stride_kh, stride_kd, stride_vt, stride_vh, stride_vd,
                                            GLOBAL_WINDOW, LOCAL_WINDOW, SINK_MODE, NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE,
                                            HEAD_DIM, BLOCK_D, BLOCK_M, BLOCK_N, False, USE_TILE_MIX_HINT,
                                        )
                            else:
                                # Channel B: narrow sink [0, G)
                                s_item = item_idx - n_loc_items
                                sink_col = s_item // s_sink
                                s_idx = s_item % s_sink
                                sk0 = sink_col * BLOCK_N_SINK
                                q_act_beg = max(sk0 - kv_computed_len, 0) // BLOCK_M
                                q_act_end = num_q_chunks
                                total_q = max(0, q_act_end - q_act_beg)
                                base = total_q // s_sink
                                rem = total_q % s_sink
                                q_sl_beg = q_act_beg + s_idx * base + min(s_idx, rem)
                                q_sl_end = q_sl_beg + base + tl.where(s_idx < rem, 1, 0)
                                out_slot = sink_col * s_sink + s_idx

                                _m13_exec_dkdv_narrow_sink(
                                    partial_dk_ptr, partial_dv_ptr,
                                    do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, sink_band_ptr,
                                    b_id, q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                                    hkv, sink_col, q_sl_beg, q_sl_end, out_slot, scale,
                                    stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
                                    stride_dot, stride_doh, stride_dod, stride_delta_h, stride_delta_t,
                                    stride_lse_h, stride_lse_t, stride_qt, stride_qh, stride_qd,
                                    stride_kt, stride_kh, stride_kd, stride_vt, stride_vh, stride_vd,
                                    GLOBAL_WINDOW, NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE,
                                    HEAD_DIM, BLOCK_D, BLOCK_M, BLOCK_N_SINK, USE_TILE_MIX_HINT,
                                )
                die_task_cursor += tasks_per_die
        else:
            # G == 0: 28/28 active dual-die 3-segment local SWA
            tasks_per_die = num_kv_chunks * h_die
            w_start = die_task_cursor // die_cores
            w_end = tl.cdiv(die_task_cursor + tasks_per_die, die_cores)
            if q_seq_len > 0 and kv_seq_len > 0:
                for w in range(w_start, w_end):
                    slot_in_wave = tl.where(w % 2 == 0, core_local, die_cores - 1 - core_local)
                    local_task_id = w * die_cores + slot_in_wave - die_task_cursor
                    if local_task_id >= 0 and local_task_id < tasks_per_die:
                        kv_col = local_task_id // h_die
                        hkv = die_id * h_die + (local_task_id % h_die)
                        k0 = kv_col * BLOCK_N
                        k1 = min(k0 + BLOCK_N, kv_seq_len)
                        klen = k1 - k0
                        q_act_beg = max(k0 - kv_computed_len, 0) // BLOCK_M
                        q_act_end = max(q_act_beg, min(tl.cdiv(max(k1 + LOCAL_WINDOW - kv_computed_len, 0), BLOCK_M), num_q_chunks))

                        f_beg_full = min(q_act_end, max(q_act_beg, tl.cdiv(max(k1 - 1 - kv_computed_len, 0), BLOCK_M)))
                        f_end_full = min(q_act_end, min(max(0, (k0 + LOCAL_WINDOW + 1 - kv_computed_len) // BLOCK_M), q_seq_len // BLOCK_M))
                        f_end_full = max(f_beg_full, f_end_full)
                        f_beg = tl.where(klen == BLOCK_N, f_beg_full, q_act_beg)
                        f_end = tl.where(klen == BLOCK_N, f_end_full, q_act_beg)
                        p_top_beg, p_top_end = q_act_beg, min(f_beg, q_act_end)
                        p_bot_beg, p_bot_end = max(f_end, q_act_beg), q_act_end

                        _m13_exec_dkdv_local_128(
                            dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
                            do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
                            causal_mask_ptr, causal_mask_m_size, causal_mask_n_size,
                            b_id, q_start, kv_start, q_seq_len, kv_seq_len, kv_computed_len,
                            hkv, kv_col, p_top_beg, p_top_end, f_beg, f_end, p_bot_beg, p_bot_end,
                            0, 0, False, False, scale,
                            stride_dkt, stride_dkh, stride_dkd, stride_dvt, stride_dvh, stride_dvd,
                            stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
                            stride_dot, stride_doh, stride_dod, stride_delta_h, stride_delta_t,
                            stride_lse_h, stride_lse_t, stride_qt, stride_qh, stride_qd,
                            stride_kt, stride_kh, stride_kd, stride_vt, stride_vh, stride_vd,
                            GLOBAL_WINDOW, LOCAL_WINDOW, SINK_MODE, NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE,
                            HEAD_DIM, BLOCK_D, BLOCK_M, BLOCK_N, False, USE_TILE_MIX_HINT,
                        )
            die_task_cursor += tasks_per_die


# ---------------------------------------------------------------------------
# Autotuned Kernel Wrappers & Reduction Epilogues
# ---------------------------------------------------------------------------

def _get_m13_fwd_configs():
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


def _get_m13_bwd_configs():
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


@triton.autotune(configs=_get_m13_fwd_configs(), key=["HEAD_DIM", "GLOBAL_WINDOW", "LOCAL_WINDOW", "SINK_MODE", "BLOCK_N_SINK"])
@triton.jit
def _swa_m13_fwd_kernel(
    o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
    causal_mask_ptr, causal_mask_m_size: tl.constexpr, causal_mask_n_size: tl.constexpr, sink_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_ot, stride_oh, stride_od,
    stride_ot_f32, stride_oh_f32, stride_od_f32,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    OUTPUT_F32: tl.constexpr,
    SINK_MODE: tl.constexpr, BLOCK_N_SINK: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _swa_m13_fwd_body(
        o_ptr, o_f32_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
        causal_mask_ptr, causal_mask_m_size, causal_mask_n_size, sink_band_ptr,
        bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
        stride_ot, stride_oh, stride_od, stride_ot_f32, stride_oh_f32, stride_od_f32,
        stride_lse_h, stride_lse_t, stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd, stride_vt, stride_vh, stride_vd,
        GLOBAL_WINDOW, LOCAL_WINDOW, NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE,
        HEAD_DIM, BLOCK_D, OUTPUT_F32, BLOCK_M, BLOCK_N, SINK_MODE, BLOCK_N_SINK, USE_TILE_MIX_HINT,
    )


@triton.autotune(configs=_get_m13_bwd_configs(), key=["HEAD_DIM", "GLOBAL_WINDOW", "LOCAL_WINDOW", "SINK_MODE", "BLOCK_N_SINK"])
@triton.jit
def _swa_m13_dq_kernel(
    dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
    causal_mask_ptr, causal_mask_m_size: tl.constexpr, causal_mask_n_size: tl.constexpr, sink_band_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
    stride_dqt, stride_dqh, stride_dqd,
    stride_dot, stride_doh, stride_dod,
    stride_delta_h, stride_delta_t,
    stride_lse_h, stride_lse_t,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    SINK_MODE: tl.constexpr, BLOCK_N_SINK: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _swa_m13_dq_body(
        dq_ptr, do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
        causal_mask_ptr, causal_mask_m_size, causal_mask_n_size, sink_band_ptr,
        bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
        stride_dqt, stride_dqh, stride_dqd, stride_dot, stride_doh, stride_dod,
        stride_delta_h, stride_delta_t, stride_lse_h, stride_lse_t,
        stride_qt, stride_qh, stride_qd, stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        GLOBAL_WINDOW, LOCAL_WINDOW, NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE,
        HEAD_DIM, BLOCK_D, BLOCK_M, BLOCK_N, SINK_MODE, BLOCK_N_SINK, USE_TILE_MIX_HINT,
    )


@triton.autotune(
    configs=_get_m13_bwd_configs(),
    key=["HEAD_DIM", "GLOBAL_WINDOW", "LOCAL_WINDOW", "SINK_MODE", "BLOCK_N_SINK", "HAS_PARTIAL_WS"],
)
@triton.jit
def _swa_m13_dkdv_kernel(
    dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
    do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
    causal_mask_ptr, causal_mask_m_size: tl.constexpr, causal_mask_n_size: tl.constexpr, sink_band_ptr,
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
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    GQA_INTERLEAVE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
    SINK_MODE: tl.constexpr, BLOCK_N_SINK: tl.constexpr,
    S1_MAX_SLOTS: tl.constexpr, S2_MAX_SLOTS: tl.constexpr,
    HAS_PARTIAL_WS: tl.constexpr, USE_TILE_MIX_HINT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _swa_m13_dkdv_body(
        dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
        do_ptr, delta_ptr, lse_ptr, q_ptr, k_ptr, v_ptr,
        causal_mask_ptr, causal_mask_m_size, causal_mask_n_size, sink_band_ptr,
        bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr, scale,
        stride_dkt, stride_dkh, stride_dkd, stride_dvt, stride_dvh, stride_dvd,
        stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
        stride_dot, stride_doh, stride_dod, stride_delta_h, stride_delta_t,
        stride_lse_h, stride_lse_t, stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd, stride_vt, stride_vh, stride_vd,
        GLOBAL_WINDOW, LOCAL_WINDOW, NUM_Q_HEADS, NUM_KV_HEADS, GQA_INTERLEAVE,
        HEAD_DIM, BLOCK_D, BLOCK_M, BLOCK_N, SINK_MODE, BLOCK_N_SINK,
        S1_MAX_SLOTS, S2_MAX_SLOTS, HAS_PARTIAL_WS, USE_TILE_MIX_HINT,
    )


@triton.autotune(
    configs=[triton.Config(kwargs={"BLOCK_SIZE": bs}) for bs in (64, 128, 256, 512)],
    key=["HEAD_DIM"],
)
@triton.jit
def _swa_m13_bwd_preprocess(
    d_ptr, o_ptr, do_ptr, num_tokens,
    d_stride_h, d_stride_t,
    o_stride_t, o_stride_h, o_stride_d,
    do_stride_t, do_stride_h, do_stride_d,
    NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    num_tasks = tl.cdiv(num_tokens, BLOCK_SIZE) * NUM_HEADS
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
def _swa_m13_reduce_s1_dkdv(
    dk_ptr, dv_ptr, partial_dk_ptr, partial_dv_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr,
    stride_dkt, stride_dkh, stride_dkd,
    stride_dvt, stride_dvh, stride_dvd,
    stride_p_b, stride_p_h, stride_p_s, stride_p_n, stride_p_d,
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    S1_MAX_SLOTS: tl.constexpr,
):
    """REDUCE_N=32 tiled tl.make_block_ptr S1 reduction (<= 32 KiB UB)."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    REDUCE_N: tl.constexpr = 32
    NUM_STRIPS: tl.constexpr = BLOCK_N // REDUCE_N

    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_start = tl.load(cu_total_seq_lens_ptr + b_id).to(tl.int32)
        kv_end = tl.load(cu_total_seq_lens_ptr + b_id + 1).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_seq_len = kv_end - kv_start
        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)
        num_kv_chunks = tl.cdiv(kv_seq_len, BLOCK_N)
        lw_task = tl.cdiv(LOCAL_WINDOW, BLOCK_M) + 1
        gw_kv_chunks = min(tl.cdiv(GLOBAL_WINDOW, BLOCK_N), num_kv_chunks)
        target_load = max(lw_task, tl.cdiv(num_q_chunks, S1_MAX_SLOTS))
        s_gw = min(S1_MAX_SLOTS, max(1, tl.cdiv(num_q_chunks, target_load)))

        if s_gw > 1 and gw_kv_chunks > 0:
            total_tasks = gw_kv_chunks * NUM_KV_HEADS
            for task_id in range(pid, total_tasks, n_progs):
                kv_col = task_id // NUM_KV_HEADS
                hkv = task_id % NUM_KV_HEADS
                kv_block_start = kv_col * BLOCK_N

                for n_strip in range(0, NUM_STRIPS):
                    n_off = n_strip * REDUCE_N

                    acc_dk = tl.zeros((REDUCE_N, BLOCK_D), dtype=tl.float32)
                    for s in range(0, s_gw):
                        slot = kv_col * s_gw + s
                        ws_off = b_id * stride_p_b + hkv * stride_p_h + slot * stride_p_s
                        acc_dk += tl.load(
                            tl.make_block_ptr(
                                base=partial_dk_ptr + ws_off, shape=(BLOCK_N, HEAD_DIM),
                                strides=(stride_p_n, stride_p_d), offsets=(n_off, 0),
                                block_shape=(REDUCE_N, BLOCK_D), order=(1, 0),
                            ),
                            boundary_check=(0, 1), padding_option="zero",
                        )
                    tl.store(
                        tl.make_block_ptr(
                            base=dk_ptr + kv_start * stride_dkt + hkv * stride_dkh,
                            shape=(kv_seq_len, HEAD_DIM), strides=(stride_dkt, stride_dkd),
                            offsets=(kv_block_start.to(tl.int32) + n_off, 0),
                            block_shape=(REDUCE_N, BLOCK_D), order=(1, 0),
                        ),
                        acc_dk.to(dk_ptr.type.element_ty), boundary_check=(0, 1),
                    )

                    acc_dv = tl.zeros((REDUCE_N, BLOCK_D), dtype=tl.float32)
                    for s in range(0, s_gw):
                        slot = kv_col * s_gw + s
                        ws_off = b_id * stride_p_b + hkv * stride_p_h + slot * stride_p_s
                        acc_dv += tl.load(
                            tl.make_block_ptr(
                                base=partial_dv_ptr + ws_off, shape=(BLOCK_N, HEAD_DIM),
                                strides=(stride_p_n, stride_p_d), offsets=(n_off, 0),
                                block_shape=(REDUCE_N, BLOCK_D), order=(1, 0),
                            ),
                            boundary_check=(0, 1), padding_option="zero",
                        )
                    tl.store(
                        tl.make_block_ptr(
                            base=dv_ptr + kv_start * stride_dvt + hkv * stride_dvh,
                            shape=(kv_seq_len, HEAD_DIM), strides=(stride_dvt, stride_dvd),
                            offsets=(kv_block_start.to(tl.int32) + n_off, 0),
                            block_shape=(REDUCE_N, BLOCK_D), order=(1, 0),
                        ),
                        acc_dv.to(dv_ptr.type.element_ty), boundary_check=(0, 1),
                    )


@triton.jit
def _swa_m13_reduce_s2_dkdv(
    dk_ptr, dv_ptr, sink_dk_ptr, sink_dv_ptr,
    bsz, cu_q_lens_ptr, cu_total_seq_lens_ptr,
    stride_dkt, stride_dkh, stride_dkd,
    stride_dvt, stride_dvh, stride_dvd,
    stride_s_b, stride_s_h, stride_s_s, stride_s_n, stride_s_d,
    GLOBAL_WINDOW: tl.constexpr, LOCAL_WINDOW: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_N_SINK: tl.constexpr, BLOCK_D: tl.constexpr,
    NUM_CUBE_CORES: tl.constexpr, S2_MAX_SLOTS: tl.constexpr,
):
    """Narrow-sink S2 epilogue reduction writing strictly [0, GLOBAL_WINDOW) without touching [G, L)."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    d_offs = tl.arange(0, BLOCK_D)[None, :]
    die_cores = max(1, NUM_CUBE_CORES // 2)

    for b_id in range(bsz):
        q_start = tl.load(cu_q_lens_ptr + b_id).to(tl.int32)
        q_end = tl.load(cu_q_lens_ptr + b_id + 1).to(tl.int32)
        kv_start = tl.load(cu_total_seq_lens_ptr + b_id).to(tl.int32)
        kv_end = tl.load(cu_total_seq_lens_ptr + b_id + 1).to(tl.int32)
        q_seq_len = q_end - q_start
        kv_seq_len = kv_end - kv_start
        num_q_chunks = tl.cdiv(q_seq_len, BLOCK_M)
        lw_task = tl.cdiv(LOCAL_WINDOW, BLOCK_M) + 1
        gw_sink_chunks = min(tl.cdiv(GLOBAL_WINDOW, BLOCK_N_SINK), tl.cdiv(kv_seq_len, BLOCK_N_SINK))
        h_die = NUM_KV_HEADS // 2 if (NUM_KV_HEADS >= 2 and NUM_KV_HEADS % 2 == 0) else NUM_KV_HEADS
        eff_die_cores = die_cores if (NUM_KV_HEADS >= 2 and NUM_KV_HEADS % 2 == 0) else NUM_CUBE_CORES
        num_kv_chunks = tl.cdiv(kv_seq_len, BLOCK_N)
        s_sink_base = tl.cdiv(num_q_chunks * BLOCK_N_SINK, max(lw_task * BLOCK_N, 1))
        if BLOCK_N_SINK >= 32 and (num_kv_chunks * h_die < 2 * eff_die_cores):
            s_sink_base = max(s_sink_base, 2)
        s_sink = min(S2_MAX_SLOTS, max(1, s_sink_base))

        total_tasks = gw_sink_chunks * NUM_KV_HEADS
        for task_id in range(pid, total_tasks, n_progs):
            sink_col = task_id // NUM_KV_HEADS
            hkv = task_id % NUM_KV_HEADS
            sk0 = sink_col * BLOCK_N_SINK
            sk_offs = sk0 + tl.arange(0, BLOCK_N_SINK)
            store_mask = (sk_offs < min(GLOBAL_WINDOW, kv_seq_len))[:, None]

            acc_dk = tl.zeros((BLOCK_N_SINK, BLOCK_D), dtype=tl.float32)
            for s in range(0, s_sink):
                slot = sink_col * s_sink + s
                ws_off = b_id * stride_s_b + hkv * stride_s_h + slot * stride_s_s
                acc_dk += tl.load(
                    tl.make_block_ptr(
                        base=sink_dk_ptr + ws_off, shape=(BLOCK_N_SINK, HEAD_DIM),
                        strides=(stride_s_n, stride_s_d), offsets=(0, 0),
                        block_shape=(BLOCK_N_SINK, BLOCK_D), order=(1, 0),
                    ),
                    boundary_check=(0, 1), padding_option="zero",
                )
            tl.store(
                dk_ptr + kv_start * stride_dkt + hkv * stride_dkh + sk_offs[:, None] * stride_dkt + d_offs * stride_dkd,
                acc_dk.to(dk_ptr.type.element_ty), mask=store_mask,
            )

            acc_dv = tl.zeros((BLOCK_N_SINK, BLOCK_D), dtype=tl.float32)
            for s in range(0, s_sink):
                slot = sink_col * s_sink + s
                ws_off = b_id * stride_s_b + hkv * stride_s_h + slot * stride_s_s
                acc_dv += tl.load(
                    tl.make_block_ptr(
                        base=sink_dv_ptr + ws_off, shape=(BLOCK_N_SINK, HEAD_DIM),
                        strides=(stride_s_n, stride_s_d), offsets=(0, 0),
                        block_shape=(BLOCK_N_SINK, BLOCK_D), order=(1, 0),
                    ),
                    boundary_check=(0, 1), padding_option="zero",
                )
            tl.store(
                dv_ptr + kv_start * stride_dvt + hkv * stride_dvh + sk_offs[:, None] * stride_dvt + d_offs * stride_dvd,
                acc_dv.to(dv_ptr.type.element_ty), mask=store_mask,
            )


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


def _resolve_sink_mode(sink_mode: str, global_window_size: Optional[int]) -> Tuple[int, int, int]:
    gw = 0 if global_window_size is None else int(global_window_size)
    if gw <= 0:
        return 0, 1, 16
    if sink_mode in ("s1", "split_q"):
        return gw, 1, 16
    if sink_mode in ("s2_bn16", "s2", "narrow_sink"):
        assert gw <= 128, f"Route S2 expects global_window_size <= 128, got {gw}"
        return gw, 2, 16
    if sink_mode == "s2_bn32":
        assert gw <= 128, f"Route S2 expects global_window_size <= 128, got {gw}"
        return gw, 2, 32
    raise ValueError(f"Unsupported sink_mode: {sink_mode}")


def swa_m13_fwd_impl(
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
    sink_mode: str = "s2_bn16",
    use_tile_mix_hint: bool = False,
) -> Tuple[torch.Tensor, ...]:
    assert is_causal, "swa_m13_fwd_impl expects causal SWA"
    gw, s_mode_id, bn_sink = _resolve_sink_mode(sink_mode, global_window_size)
    lw = int(q.shape[0]) if local_window_size is None else int(local_window_size)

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
    launch_kwargs = _default_cv_launch_kwargs()
    launch_kwargs["enable_buffer_insert_optimization"] = True
    launch_kwargs["enable_ub_refine_opt"] = True

    tmpl_gw = gw if (gw > 0 and s_mode_id == 1) else 0
    causal_mask = get_mask_causal_with_window(
        128, 128, local_window_size=lw, global_window_size=tmpl_gw, device=q.device
    )
    sink_band = get_narrow_sink_band(128, bn_sink, device=q.device)

    _swa_m13_fwd_kernel[(cube_num,)](
        o, o_f32, softmax_lse, q, k, v,
        causal_mask, causal_mask.shape[0], causal_mask.shape[1], sink_band,
        bsz, cu_q_lens, cu_total_seq_lens, softmax_scale,
        o.stride(0), o.stride(1), o.stride(2),
        of32_st, of32_sh, of32_sd,
        softmax_lse.stride(0), softmax_lse.stride(1),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        gw, lw, num_q_heads, num_kv_heads, gqa_interleave, head_dim, head_dim,
        output_f32, s_mode_id, bn_sink, use_tile_mix_hint,
        **launch_kwargs,
    )
    if output_f32:
        return o, softmax_lse, o_f32
    return o, softmax_lse


def swa_m13_bwd_impl(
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
    sink_mode: str = "s2_bn16",
    use_tile_mix_hint: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert is_causal, "swa_m13_bwd_impl expects causal SWA"
    gw, s_mode_id, bn_sink = _resolve_sink_mode(sink_mode, global_window_size)
    lw = int(q.shape[0]) if local_window_size is None else int(local_window_size)

    bsz = cu_q_lens.shape[0] - 1
    tot_q_toks, num_q_heads, head_dim = q.shape
    _, num_kv_heads, _ = k.shape

    delta = torch.zeros((num_q_heads, tot_q_toks), dtype=torch.float32, device=q.device)
    o = o.contiguous()
    do = do.contiguous()

    num_vecs = get_num_cores("vector")
    _swa_m13_bwd_preprocess[(num_vecs,)](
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

    has_partial_ws = gw > 0
    if has_partial_ws:
        if s_mode_id == 1:
            gw_chunks = (gw + 127) // 128
            num_slots = gw_chunks * _S1_MAX_SLOTS
            ws_n = 128
        else:
            gw_chunks = (gw + bn_sink - 1) // bn_sink
            num_slots = gw_chunks * _S2_MAX_SLOTS
            ws_n = bn_sink
        partial_dk = torch.empty((bsz, num_kv_heads, num_slots, ws_n, head_dim), dtype=torch.float32, device=q.device)
        partial_dv = torch.empty((bsz, num_kv_heads, num_slots, ws_n, head_dim), dtype=torch.float32, device=q.device)
        p_sb, p_sh, p_ss, p_sn, p_sd = (
            partial_dk.stride(0), partial_dk.stride(1), partial_dk.stride(2),
            partial_dk.stride(3), partial_dk.stride(4),
        )
    else:
        partial_dk = dk
        partial_dv = dv
        p_sb = p_sh = p_ss = p_sn = p_sd = 0

    tmpl_gw = gw if (gw > 0 and s_mode_id == 1) else 0
    causal_mask = get_mask_causal_with_window(
        128, 128, local_window_size=lw, global_window_size=tmpl_gw, device=q.device
    )
    sink_band = get_narrow_sink_band(128, bn_sink, device=q.device)

    dkdv_kwargs = _default_cv_launch_kwargs()
    dkdv_kwargs["intra_cache_num"] = 1
    dkdv_kwargs.pop("inter_cache_num", None)
    _swa_m13_dkdv_kernel[grid](
        dk, dv, partial_dk, partial_dv, do, delta, softmax_lse, q, k, v,
        causal_mask, causal_mask.shape[0], causal_mask.shape[1], sink_band,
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
        gw, lw, num_q_heads, num_kv_heads, gqa_interleave, head_dim, head_dim,
        s_mode_id, bn_sink, _S1_MAX_SLOTS, _S2_MAX_SLOTS, has_partial_ws, use_tile_mix_hint,
        **dkdv_kwargs,
    )

    if has_partial_ws:
        if s_mode_id == 1:
            _swa_m13_reduce_s1_dkdv[(num_vecs,)](
                dk, dv, partial_dk, partial_dv,
                bsz, cu_q_lens, cu_total_seq_lens,
                dk.stride(0), dk.stride(1), dk.stride(2),
                dv.stride(0), dv.stride(1), dv.stride(2),
                p_sb, p_sh, p_ss, p_sn, p_sd,
                gw, lw, num_kv_heads, head_dim, 128, 128, head_dim, _S1_MAX_SLOTS,
            )
        else:
            _swa_m13_reduce_s2_dkdv[(num_vecs,)](
                dk, dv, partial_dk, partial_dv,
                bsz, cu_q_lens, cu_total_seq_lens,
                dk.stride(0), dk.stride(1), dk.stride(2),
                dv.stride(0), dv.stride(1), dv.stride(2),
                p_sb, p_sh, p_ss, p_sn, p_sd,
                gw, lw, num_kv_heads, head_dim, 128, 128, bn_sink, head_dim, cube_num, _S2_MAX_SLOTS,
            )

    dq_kwargs = _default_cv_launch_kwargs()
    _swa_m13_dq_kernel[grid](
        dq, do, delta, softmax_lse, q, k, v,
        causal_mask, causal_mask.shape[0], causal_mask.shape[1], sink_band,
        bsz, cu_q_lens, cu_total_seq_lens, softmax_scale,
        dq.stride(0), dq.stride(1), dq.stride(2),
        do.stride(0), do.stride(1), do.stride(2),
        delta.stride(0), delta.stride(1),
        softmax_lse.stride(0), softmax_lse.stride(1),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        gw, lw, num_q_heads, num_kv_heads, gqa_interleave, head_dim, head_dim,
        s_mode_id, bn_sink, use_tile_mix_hint,
        **dq_kwargs,
    )

    return dq, dk, dv


# Standard swa.py-compatible entrypoint aliases (defaulting to S2 BN=16 for G>0)
swa_fwd_impl = swa_m13_fwd_impl
swa_bwd_impl = swa_m13_bwd_impl
