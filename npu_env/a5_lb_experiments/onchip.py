"""B=1, square packed 128 tiles, contiguous BF16 heads on the A5 Mojo path."""
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from mojo_opset.backends.ttx.kernels.npu.a5.flex_attention import (
    TILE_BLOCK_SIZE, _get_mask_block_sizes, _prepare_block_mask_attrs,
    _get_or_build_load_balance_plan, _persistent_launch_config, _get_num_aicore,
    flex_attention_backward_dq_kernel, flex_attention_fwd_impl,
)


@triton.jit
def onchip_dkdv(Q, K, V, DO, LSE, DELTA, PartialCount, PartialIdx,
                FullCount, FullIdx, Mask, MaskIndex, Items, Offsets, DK, DV, PartK, PartV,
                LENGTH: tl.constexpr, HEADS: tl.constexpr, GROUP: tl.constexpr,
                SCALE: tl.constexpr, CSR: tl.constexpr, B: tl.constexpr, SPLIT: tl.constexpr):
    pid = tl.program_id(0)
    blocks: tl.constexpr = LENGTH // B
    if CSR:
        begin = tl.load(Offsets + pid)
        end = tl.load(Offsets + pid + 1)
        step = 1
    else:
        begin = pid
        end = HEADS * blocks
        step = tl.num_programs(0)
    x = tl.arange(0, B)
    xy = x[:, None] * B + x[None, :]
    for task in range(begin, end, step):
        if SPLIT:
            h = tl.load(Items + task * 5)
            col = tl.load(Items + task * 5 + 1)
            j_begin = tl.load(Items + task * 5 + 2)
            j_end = tl.load(Items + task * 5 + 3)
            slot = tl.load(Items + task * 5 + 4)
        elif CSR:
            h = tl.load(Items + task * 2)
            col = tl.load(Items + task * 2 + 1)
        else:
            h = task // blocks
            col = task % blocks
        dest = (h * LENGTH + col * B) * B + xy
        k = tl.load(K + dest)
        v = tl.load(V + dest)
        partial = tl.load(PartialCount + col)
        total = partial + tl.load(FullCount + col)
        if not SPLIT:
            j_begin = 0
            j_end = total
        dk = tl.full((B, B), 0, tl.float32)
        dv = tl.full((B, B), 0, tl.float32)
        for g in range(GROUP):
            head_base = (h * GROUP + g) * LENGTH
            for j in range(j_begin, j_end):
                if j < partial:
                    row = tl.load(PartialIdx + col * blocks + j)
                    mask_id = tl.load(MaskIndex + row * blocks + col)
                else:
                    row = tl.load(FullIdx + col * blocks + j - partial)
                    mask_id = -1
                q_base = head_base + row * B
                q = tl.load(Q + q_base * B + xy)
                lse = tl.load(LSE + q_base + x)
                qk = tl.dot(q, tl.trans(k)) * SCALE
                p = tl.exp(qk - lse[:, None])
                visible = tl.load(Mask + tl.maximum(0, mask_id) * B * B + xy,
                                  mask=mask_id >= 0, other=1)
                p = tl.where(visible != 0, p, 0.)
                do = tl.load(DO + q_base * B + xy)
                dv = tl.dot(tl.trans(p.to(do.dtype)), do, dv)
                dp = tl.dot(do, tl.trans(v))
                delta = tl.load(DELTA + q_base + x)
                ds = p * (dp - delta[:, None]) * SCALE
                dk = tl.dot(tl.trans(ds.to(q.dtype)), q, dk)
        tl.extra.cann.extension.compile_hint(dv, "matmul_at_least_once")
        tl.extra.cann.extension.compile_hint(dk, "matmul_at_least_once")
        if SPLIT:
            if slot >= 0:
                tl.store(PartK + slot * B * B + xy, dk)
                tl.store(PartV + slot * B * B + xy, dv)
            else:
                tl.store(DK + dest, dk.to(DK.dtype.element_ty))
                tl.store(DV + dest, dv.to(DV.dtype.element_ty))
        else:
            tl.store(DK + dest, dk.to(DK.dtype.element_ty))
            tl.store(DV + dest, dv.to(DV.dtype.element_ty))


def flex_attention_bwd_impl(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    block_mask,
    sm_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Z, Hq, M, D = q.shape
    _, Hkv, N, Dv = k.shape
    GQA_SHARED_HEADS = Hq // Hkv if Hq >= Hkv else 1
    if sm_scale is None:
        sm_scale = 1.0 / (D ** 0.5)

    grad_output = grad_output.contiguous()
    delta = (output * grad_output).sum(dim=-1).to(torch.float32).contiguous()

    SPARSE_Q_BLOCK_SIZE, SPARSE_KV_BLOCK_SIZE = _get_mask_block_sizes(block_mask)
    num_q_blocks = triton.cdiv(M, SPARSE_Q_BLOCK_SIZE)
    num_kv_blocks = triton.cdiv(N, SPARSE_KV_BLOCK_SIZE)

    bm = _prepare_block_mask_attrs(block_mask, q, num_q_blocks, SPARSE_Q_BLOCK_SIZE, SPARSE_KV_BLOCK_SIZE)

    dq = torch.empty_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)

    # ========================================================================
    # 构建统一负载均衡计划 (Q 侧 + DKDV 侧, 带缓存复用)
    # forward 已预构建时直接复用, 否则首次构建并缓存
    # ========================================================================
    load_balance_plan = _get_or_build_load_balance_plan(
        block_mask, bm, Z, Hq, Hkv, num_q_blocks, num_kv_blocks,
        SPARSE_Q_BLOCK_SIZE // TILE_BLOCK_SIZE, 1,
        q.device, True,
    )

    # ========================================================================
    # Phase 1: DQ kernel — 以 Q-block 为中心, 直接写入 dq
    # ========================================================================
    BLOCK_M_DQ = TILE_BLOCK_SIZE
    BLOCK_N_DQ = TILE_BLOCK_SIZE
    NUM_KV_SUB_BLOCKS_VAL = SPARSE_KV_BLOCK_SIZE // BLOCK_N_DQ
    grid_dq, num_tasks_dq = _persistent_launch_config(num_q_blocks * Z * Hq)
    flex_attention_backward_dq_kernel[grid_dq](
        q, k, v, grad_output, lse, delta,
        bm["kv_num_blks"], bm["kv_idx"], bm["full_kv_num_blks"], bm["full_kv_idx"],
        load_balance_plan.q_task_ids,
        bm["dense_mask"], bm["dense_mask"].stride(2), bm["dense_mask"].stride(3),
        bm["packed_partial_mask"], bm["partial_mask_offsets"], bm["partial_block_table"],
        bm["packed_partial_mask"].stride(0), bm["packed_partial_mask"].stride(1), bm["packed_partial_mask"].stride(2),
        bm["partial_mask_offsets"].stride(2),
        bm["partial_block_table"].stride(0), bm["partial_block_table"].stride(1),
        dq,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        grad_output.stride(0), grad_output.stride(1), grad_output.stride(2), grad_output.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        delta.stride(0), delta.stride(1), delta.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
        bm["kv_idx"].stride(2),
        SM_SCALE=sm_scale,
        QK_HEAD_DIM=D,
        V_HEAD_DIM=Dv,
        BLOCK_M=BLOCK_M_DQ,
        BLOCK_N=BLOCK_N_DQ,
        NUM_KV_SUB_BLOCKS=NUM_KV_SUB_BLOCKS_VAL,
        NUM_TASKS=num_tasks_dq,
        NUM_Q_BLOCKS=num_q_blocks,
        Q_HEAD=Hq,
        SPARSE_Q_BLOCK_SIZE=SPARSE_Q_BLOCK_SIZE,
        SPARSE_KV_BLOCK_SIZE=SPARSE_KV_BLOCK_SIZE,
        Q_LEN=M,
        KV_LEN=N,
        GQA_SHARED_HEADS=GQA_SHARED_HEADS,
        HAS_FULL_BLOCKS=bm["has_full_blocks"],
        USE_PACKED_PARTIAL_MASK=bm["use_packed_partial_mask"],
        USE_Q_TASK_LIST=load_balance_plan.use_q_task_list,
        limit_auto_multi_buffer_buffer="no-limit",
        hfusion_enable_multiple_consumer_fusion=True,
        enable_select_analysis=False,
        limit_auto_multi_buffer_of_local_buffer="no-l0c",
        intra_cache_num=3,
        inter_cache_num=2,
    )


    if not (Z == 1 and M == N and D == Dv == 128 and M % 128 == 0
            and SPARSE_Q_BLOCK_SIZE == SPARSE_KV_BLOCK_SIZE == 128
            and bm["use_packed_partial_mask"]
            and all(t.is_contiguous() for t in (q, k, v, grad_output, lse, delta,
                    bm["packed_partial_mask"], bm["partial_block_table"]))):
        raise ValueError("expected square packed 128 tiles and contiguous B=1 GQA")
    split = hasattr(load_balance_plan, "hot_columns")
    if split:
        slots = Hkv * load_balance_plan.hot_columns.numel() * 4
        part_k = torch.empty((slots, 128, 128), device=k.device, dtype=torch.float32)
        part_v = torch.empty_like(part_k)
    else:
        part_k, part_v = dk, dv
    onchip_dkdv[(min(_get_num_aicore(), Hkv * num_kv_blocks),)](
        q, k, v, grad_output, lse, delta, bm["q_num_blks"], bm["q_idx"],
        bm["full_q_num_blks"], bm["full_q_idx"], bm["packed_partial_mask"],
        bm["partial_block_table"], load_balance_plan.dkdv_work_items,
        load_balance_plan.dkdv_task_offsets, dk, dv, part_k, part_v, M, Hkv, GQA_SHARED_HEADS,
        sm_scale, load_balance_plan.use_dkdv_task_list, 128, split,
        multibuffer=False, intra_cache_num=1, inter_cache_num=1,
        hfusion_enable_multiple_consumer_fusion=True, enable_ub_refine_opt=True,
        limit_auto_multi_buffer_of_local_buffer="no-l0c",
    )
    if split:
        from device_plan import reduce_hot
        n_hot = load_balance_plan.hot_columns.numel()
        reduce_hot[(Hkv * n_hot, 16)](part_k, part_v, dk, dv, load_balance_plan.hot_columns,
                                     num_kv_blocks, n_hot, 1024)
    return dq, dk, dv
