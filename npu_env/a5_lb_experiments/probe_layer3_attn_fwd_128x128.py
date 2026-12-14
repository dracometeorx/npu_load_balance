#!/usr/bin/env python3
"""Layer 3 Real 128x128 (D=128) GQA Attention Fwd Piercing on Ascend A5.

Tests our Layer 3 low-level IR work-stealing mechanism (Leader AIV0 1-warp SIMT
`llvm.hivm.atom.ADD.G.s32` + 3KB on-chip SSBuffer `!llvm.ptr<11>` + Mode 4 `PIPE_S`
3-core broadcast, ZERO `sync_block_lock`) on a production-grade 128x128 (HEAD_DIM=128)
GQA FlashAttention/FlexAttention Forward kernel:
  - Per-Die dual atomic cursors (`Cursor[0]` for Die 0 cores 0..13 handling hkv in [0, H_kv/2),
    `Cursor[32]` 128B-separated for Die 1 cores 14..27 handling hkv in [H_kv/2, H_kv)) so
    A5 Dual-Die L2 affinity is 100% preserved while stealing dynamically inside each die!
  - Exact M1.2 golden Fwd compute body: `QK^T` + 48KB mask-out bool causal/sparse band +
    Online Softmax + `PV` + `LSE` writeback + `hivm.tile_mix_cube_num=2` + `multibuffer=False`.
  - Directly checks the #1 compiler feasibility question:
      1. Does real 128x128 D=128 Attention Fwd fit inside 216 KiB UB (248 KiB - 32 KiB SIMT DCache)?
      2. What is the exact device latency vs M1.2 Dual-Die Descending ZigZag and Static RR on:
           - `causal` (structured triangle)
           - `doc_skew` (varlen multi-doc: 1 long doc + many short docs)
           - `flex_burst` (irregular FlexAttention sparse bursts)

Phases:
  --phase inspect       : CPU-only; measure exact AIV UB footprint & used Mode 4 sync_ids
                          of the 128x128 D=128 Attention Fwd kernel.
  --phase compile-check : CPU-only; rewrite `_mix_aic` + `_mix_aiv`, enforce anti-deadlock
                          gate, and compile `.npubin` via `hivmc-a5`.
  --phase run           : Progressive silicon run (grid=2 -> grid=28) verifying FP32 accuracy
                          against PyTorch reference and benchmarking 3-way (Dynamic Dual-Die
                          Steal vs M1.2 Dual-Die ZigZag vs Static Dual-Die RR).
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


DEVICE = "npu:0"


# ---------------------------------------------------------------------------
# Shared 128x128 Attention Fwd compute core (aligned with swa_m12_causal.py)
# ---------------------------------------------------------------------------

def build_causal_band_table(block_m: int, block_n: int, device: str):
    """48 KiB direct-2D bool table (3*BM x BN) for mask-out causal/partial masking."""
    r = torch.arange(3 * block_m, dtype=torch.int32)[:, None] - block_m
    c = torch.arange(block_n, dtype=torch.int32)[None, :]
    return (r >= c).contiguous().to(device=device)


@triton.jit
def _attn_fwd_exec_one_task(
    O_ptr, LSE_ptr, Q_ptr, K_ptr, V_ptr,
    CausalBand_ptr,
    KvNumBlks_ptr,     # [NUM_TASKS] number of active KV blocks for this (hq, q_row) task
    KvIndices_ptr,     # [NUM_TASKS, MAX_KV_BLKS] active KV block indices
    KvIsPartial_ptr,   # [NUM_TASKS, MAX_KV_BLKS] int8: 1 -> apply causal band, 0 -> full (unmasked)
    hq, hkv, q_row, task_idx,
    q_seq_len, kv_seq_len, scale,
    MAX_KV_BLKS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    q_block_start = q_row * BLOCK_M
    stride_h = q_seq_len * HEAD_DIM
    kv_stride_h = kv_seq_len * HEAD_DIM

    cur_q_ptr = tl.make_block_ptr(
        base=Q_ptr + hq * stride_h,
        shape=(q_seq_len, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(q_block_start.to(tl.int32), 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )
    q = tl.load(cur_q_ptr, boundary_check=(0, 1), padding_option="zero")

    m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    n_kv = tl.load(KvNumBlks_ptr + task_idx)
    row_base = task_idx * MAX_KV_BLKS

    # Single continuous CV-pipelined loop (preserves inter_cache_num=2 on A5!)
    for idx in range(0, n_kv):
        kv_col = tl.load(KvIndices_ptr + row_base + idx)
        is_part = tl.load(KvIsPartial_ptr + row_base + idx)
        kv_block_start = kv_col * BLOCK_N

        # Mask-out 48 KiB table lookup: full blocks pick all-True rows (d_clamped=+BM -> r0=2*BM)
        d = tl.where(is_part != 0, q_block_start - kv_block_start, BLOCK_M)
        d_clamped = max(min(d, BLOCK_M), -BLOCK_M)
        r0 = (BLOCK_M + d_clamped).to(tl.int32)
        mask = tl.load(
            CausalBand_ptr
            + (r0 + tl.arange(0, BLOCK_M)[:, None]) * BLOCK_N
            + tl.arange(0, BLOCK_N)[None, :]
        )

        cur_k_ptr = tl.make_block_ptr(
            base=K_ptr + hkv * kv_stride_h,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(HEAD_DIM, 1),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, HEAD_DIM),
            order=(1, 0),
        )
        cur_v_ptr = tl.make_block_ptr(
            base=V_ptr + hkv * kv_stride_h,
            shape=(kv_seq_len, HEAD_DIM),
            strides=(HEAD_DIM, 1),
            offsets=(kv_block_start.to(tl.int32), 0),
            block_shape=(BLOCK_N, HEAD_DIM),
            order=(1, 0),
        )

        k = tl.load(cur_k_ptr, boundary_check=(0, 1), padding_option="zero")
        k_T = tl.trans(k)
        qk = tl.dot(q, k_T) * scale
        qk = tl.where(mask.to(tl.int1), qk, -1e6)

        m_ij = tl.maximum(m_i, tl.max(qk, 1, propagate_nan=True), propagate_nan=tl.PropagateNan.ALL)
        qk = qk - m_ij[:, None]
        p = tl.math.exp(qk)
        p_cast = p.to(k_T.dtype)

        v = tl.load(cur_v_ptr, boundary_check=(0, 1), padding_option="zero")
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        acc = tl.dot(p_cast, v, acc)
        tl.extra.cann.extension.compile_hint(acc, "hivm.tile_mix_cube_num", 2)
        m_i = m_ij

    lse_i = m_i + tl.math.log(l_i)
    lse_offs = (q_block_start + tl.arange(0, BLOCK_M)).to(tl.int32)
    tl.store(LSE_ptr + hq * q_seq_len + lse_offs, lse_i, mask=lse_offs < q_seq_len)

    cur_o_ptr = tl.make_block_ptr(
        base=O_ptr + hq * stride_h,
        shape=(q_seq_len, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(q_block_start.to(tl.int32), 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )
    out = acc / l_i[:, None]
    tl.store(cur_o_ptr, out.to(O_ptr.type.element_ty), boundary_check=(0, 1))


@triton.jit
def kernel_attn_fwd_steal_stub(
    Cursor,          # *i32: [64] -> Cursor[0] for Die 0, Cursor[32] for Die 1 (128B separated)
    O_ptr, LSE_ptr, Q_ptr, K_ptr, V_ptr, CausalBand_ptr,
    KvNumBlks_ptr, KvIndices_ptr, KvIsPartial_ptr,
    Ledger, Lengths,
    q_seq_len, kv_seq_len, scale,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_Q_CHUNKS: tl.constexpr,
    MAX_KV_BLKS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    die_id = tl.where(pid >= HALF_GRID, 1, 0)
    cur_off = die_id * 32

    HQ_PER_DIE: tl.constexpr = NUM_Q_HEADS // 2
    HKV_PER_DIE: tl.constexpr = NUM_KV_HEADS // 2
    GQA_GROUP: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    TASKS_PER_DIE: tl.constexpr = NUM_Q_CHUNKS * HQ_PER_DIE

    i = 0
    keep = 1
    while keep == 1:
        local_tid = tl.load(Cursor + cur_off, volatile=True)
        if (local_tid >= 0) & (local_tid < TASKS_PER_DIE):
            q_row = NUM_Q_CHUNKS - 1 - (local_tid // HQ_PER_DIE)
            hq_local = local_tid % HQ_PER_DIE
            hq = die_id * HQ_PER_DIE + hq_local
            hkv = die_id * HKV_PER_DIE + (hq_local // GQA_GROUP)
            task_idx = hq * NUM_Q_CHUNKS + q_row

            _attn_fwd_exec_one_task(
                O_ptr, LSE_ptr, Q_ptr, K_ptr, V_ptr, CausalBand_ptr,
                KvNumBlks_ptr, KvIndices_ptr, KvIsPartial_ptr,
                hq, hkv, q_row, task_idx,
                q_seq_len, kv_seq_len, scale,
                MAX_KV_BLKS, HEAD_DIM, BLOCK_M, BLOCK_N,
            )
            tl.store(Ledger + pid * TASKS_PER_DIE + i, task_idx)
            i += 1
        else:
            keep = 0
    tl.store(Lengths + pid, i)


@triton.jit
def kernel_attn_fwd_static_zigzag(
    O_ptr, LSE_ptr, Q_ptr, K_ptr, V_ptr, CausalBand_ptr,
    KvNumBlks_ptr, KvIndices_ptr, KvIsPartial_ptr,
    q_seq_len, kv_seq_len, scale,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_Q_CHUNKS: tl.constexpr,
    MAX_KV_BLKS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_GRID: tl.constexpr,
):
    """M1.2 Golden Baseline: Dual-Die L2 Affinity + O(1) Descending Serpentine ZigZag."""
    pid = tl.program_id(0)
    die_id = pid // HALF_GRID
    core_local = pid % HALF_GRID

    HQ_PER_DIE: tl.constexpr = NUM_Q_HEADS // 2
    HKV_PER_DIE: tl.constexpr = NUM_KV_HEADS // 2
    GQA_GROUP: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    TASKS_PER_DIE: tl.constexpr = NUM_Q_CHUNKS * HQ_PER_DIE
    NUM_WAVES: tl.constexpr = (TASKS_PER_DIE + HALF_GRID - 1) // HALF_GRID

    for w in range(0, NUM_WAVES):
        slot = tl.where((w % 2) == 0, core_local, HALF_GRID - 1 - core_local)
        local_tid = w * HALF_GRID + slot
        if local_tid < TASKS_PER_DIE:
            q_row = NUM_Q_CHUNKS - 1 - (local_tid // HQ_PER_DIE)
            hq_local = local_tid % HQ_PER_DIE
            hq = die_id * HQ_PER_DIE + hq_local
            hkv = die_id * HKV_PER_DIE + (hq_local // GQA_GROUP)
            task_idx = hq * NUM_Q_CHUNKS + q_row
            _attn_fwd_exec_one_task(
                O_ptr, LSE_ptr, Q_ptr, K_ptr, V_ptr, CausalBand_ptr,
                KvNumBlks_ptr, KvIndices_ptr, KvIsPartial_ptr,
                hq, hkv, q_row, task_idx,
                q_seq_len, kv_seq_len, scale,
                MAX_KV_BLKS, HEAD_DIM, BLOCK_M, BLOCK_N,
            )


@triton.jit
def kernel_attn_fwd_static_rr(
    O_ptr, LSE_ptr, Q_ptr, K_ptr, V_ptr, CausalBand_ptr,
    KvNumBlks_ptr, KvIndices_ptr, KvIsPartial_ptr,
    q_seq_len, kv_seq_len, scale,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_Q_CHUNKS: tl.constexpr,
    MAX_KV_BLKS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_GRID: tl.constexpr,
):
    """Naive Static Dual-Die Round-Robin Baseline (ascending q_row, no serpentine)."""
    pid = tl.program_id(0)
    die_id = pid // HALF_GRID
    core_local = pid % HALF_GRID

    HQ_PER_DIE: tl.constexpr = NUM_Q_HEADS // 2
    HKV_PER_DIE: tl.constexpr = NUM_KV_HEADS // 2
    GQA_GROUP: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    TASKS_PER_DIE: tl.constexpr = NUM_Q_CHUNKS * HQ_PER_DIE

    local_tid = core_local
    while local_tid < TASKS_PER_DIE:
        hq_local = local_tid // NUM_Q_CHUNKS
        q_row = local_tid % NUM_Q_CHUNKS
        hq = die_id * HQ_PER_DIE + hq_local
        hkv = die_id * HKV_PER_DIE + (hq_local // GQA_GROUP)
        task_idx = hq * NUM_Q_CHUNKS + q_row
        _attn_fwd_exec_one_task(
            O_ptr, LSE_ptr, Q_ptr, K_ptr, V_ptr, CausalBand_ptr,
            KvNumBlks_ptr, KvIndices_ptr, KvIsPartial_ptr,
            hq, hkv, q_row, task_idx,
            q_seq_len, kv_seq_len, scale,
            MAX_KV_BLKS, HEAD_DIM, BLOCK_M, BLOCK_N,
        )
        local_tid += HALF_GRID


# ---------------------------------------------------------------------------
# Toolchain, UB & sync_id analysis, Layer 3 SSBuffer IR rewriter
# ---------------------------------------------------------------------------

def locate_bins():
    import triton.backends.ascend as ascend_pkg

    root = Path(ascend_pkg.__file__).resolve().parent / "bishengir"
    lib_dir = root / "lib"
    mix_aic_bc = lib_dir / "meta_op.mix.aic.c310.O2.bc"
    mix_aiv_bc = lib_dir / "meta_op.mix.aiv.c310.O2.bc"
    if not mix_aic_bc.exists():
        mix_aic_bc = lib_dir / "meta_op.mix.aic.c310.bc"
    if not mix_aiv_bc.exists():
        mix_aiv_bc = lib_dir / "meta_op.mix.aiv.c310.bc"
    return (
        root / "bin" / "bishengir-compile",
        root / "bin" / "bishengir-opt",
        root / "bin" / "hivmc-a5",
        mix_aic_bc,
        mix_aiv_bc,
    )


def detect_ssbuf_addrspace():
    _, bishengir_opt, _, _, _ = locate_bins()
    src = "module { func.func @t(%p: memref<1xi32, #hivm.address_space<ssbuf>>) { return } }\n"
    proc = subprocess.run(
        [str(bishengir_opt), "--convert-hivm-to-llvm", "--convert-func-to-llvm"],
        input=src, capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ssbuf probe failed: {proc.stderr[-600:]}")
    m = re.search(r"!llvm\.ptr<(\d+)>", proc.stdout)
    if not m:
        raise RuntimeError(f"Could not find !llvm.ptr<N> in {proc.stdout}")
    return int(m.group(1))


def get_stub_signature():
    return {
        "Cursor": "*i32",
        "O_ptr": "*bf16",
        "LSE_ptr": "*fp32",
        "Q_ptr": "*bf16",
        "K_ptr": "*bf16",
        "V_ptr": "*bf16",
        "CausalBand_ptr": "*i1",
        "KvNumBlks_ptr": "*i32",
        "KvIndices_ptr": "*i32",
        "KvIsPartial_ptr": "*i8",
        "Ledger": "*i32",
        "Lengths": "*i32",
        "q_seq_len": "i32",
        "kv_seq_len": "i32",
        "scale": "fp32",
        "NUM_Q_HEADS": "constexpr",
        "NUM_KV_HEADS": "constexpr",
        "NUM_Q_CHUNKS": "constexpr",
        "MAX_KV_BLKS": "constexpr",
        "HEAD_DIM": "constexpr",
        "BLOCK_M": "constexpr",
        "BLOCK_N": "constexpr",
        "HALF_GRID": "constexpr",
    }


def capture_attn_fwd_llvm_mlir(
    arch: str,
    num_q_heads: int,
    num_kv_heads: int,
    num_q_chunks: int,
    max_kv_blks: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    half_grid: int,
    workdir: Path,
    inter_cache_num=None,
    intra_cache_num=None,
    cv_pipeline_mode=None,
):
    from triton._C.libtriton import ir, ascend as ascend_ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.ascend.compiler import (
        AscendBackend,
        make_ttir,
        ttir_to_linalg,
        linalg_to_bc_by_triton_mlir_opt,
        bc_to_linalg_by_bishengir_opt,
    )
    from triton.compiler.compiler import ASTSource

    target = GPUTarget("npu", arch, 0)
    backend = AscendBackend(target)
    consts = {
        "NUM_Q_HEADS": num_q_heads,
        "NUM_KV_HEADS": num_kv_heads,
        "NUM_Q_CHUNKS": num_q_chunks,
        "MAX_KV_BLKS": max_kv_blks,
        "HEAD_DIM": head_dim,
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "HALF_GRID": half_grid,
    }
    src = ASTSource(fn=kernel_attn_fwd_steal_stub, signature=get_stub_signature(), constexprs=consts)
    opt_dict = {
        "compile_mode": "simd_simt_template",
        "multibuffer": False,
        "enable_dynamic_cv_pipeline": False,
        "enable_ubuf_saving": True,
        "debug": False,
    }
    if inter_cache_num is not None:
        opt_dict["buf_slot_num_of_crosscore"] = inter_cache_num
    if intra_cache_num is not None:
        opt_dict["buf_slot_num_of_veccore"] = intra_cache_num
    opts = backend.parse_options(opt_dict)

    ctx = ir.context()
    ir.load_dialects(ctx)
    ascend_ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = src.make_ir(
        target, opts, backend.get_codegen_implementation(opts), backend.get_module_map(), ctx
    )
    meta = {"target": target, **opts.__dict__}
    mod = make_ttir(mod, meta, opts)
    ttadapter = ttir_to_linalg(mod, meta, opts)
    mlirbc = linalg_to_bc_by_triton_mlir_opt(ttadapter, meta, opts)
    bcmlir = bc_to_linalg_by_bishengir_opt(mlirbc, meta, opts)
    bc_path = workdir / "attn_fwd.bcmlir"
    bc_path.write_text(bcmlir)

    bishengir_compile, _, _, _, _ = locate_bins()
    cmd = [
        str(bishengir_compile),
        str(bc_path),
        f"--target={arch}",
        "--disable-ffts",
        "--enable-auto-multi-buffer=False",
        "--multibuffer-mode=[(gm,2),(l1,2),(l0c,1),(ub,1)]",
        "--enable-ubuf-saving",
        "--disable-size-align-for-cast",
        "--enable-lazy-loading",
        "--enable-auto-bind-sub-block=True",
        "--enable-hfusion-compile=true",
        "--enable-triton-kernel-compile=true",
        "--enable-simd-simt-mix-compile",
        "--enable-print-memory-allocated-size",
        "--mlir-print-ir-after=convert-hivm-to-llvm",
        "-o",
        str(workdir / "attn_fwd_orig"),
    ]
    if cv_pipeline_mode is not None:
        cmd.insert(-2, f"--set-cv-pipeline-mode={cv_pipeline_mode}")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(f"bishengir-compile 128x128 Attn Fwd failed:\n{proc.stderr[-2500:]}")

    # Parse compiler-reported exact UB allocation size in bits
    alloc_ub_bits = None
    for ln in (proc.stdout + "\n" + proc.stderr).splitlines():
        mm = re.search(r"Allocated UB size\s*=\s*(\d+)\s*bits", ln)
        if mm:
            alloc_ub_bits = int(mm.group(1))
    mem_lines = [
        ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines()
        if any(k in ln.lower() for k in ("allocated", "ub_size", "memory size", "total size"))
        and not ln.strip().startswith("//")
        and len(ln.strip()) < 160
    ]

    m = re.search(r"// -----// IR Dump After [^\n]*HIVMToLLVM[^\n]*", proc.stderr)
    if not m:
        raise RuntimeError(f"ConvertHIVMToLLVM marker missing:\n{proc.stderr[:1200]}")
    after_marker = proc.stderr[m.start():]
    mod_idx = after_marker.find("module ")
    if mod_idx == -1:
        raise RuntimeError("Missing `module ` in ConvertHIVMToLLVM dump")
    ir_lines = after_marker[mod_idx:].splitlines()
    end_line = None
    for i_l, ln in enumerate(ir_lines):
        if i_l > 0 and ln == "}":
            end_line = i_l
            break
    if end_line is None:
        raise RuntimeError("Missing top-level module closing `}`")
    mlir_text = "\n".join(ir_lines[: end_line + 1]) + "\n"
    before_path = workdir / "attn_fwd.before.mlir"
    before_path.write_text(mlir_text)
    return mlir_text, before_path, mem_lines[:20], alloc_ub_bits


def analyze_attn_mlir(mlir_text: str):
    """Measure exact AIV UB footprint (offsets + buffer sizes) and used Mode 4 sync_ids."""
    aiv_idx = mlir_text.find("llvm.func @kernel_attn_fwd_steal_stub_mix_aiv(")
    aic_idx = mlir_text.find("llvm.func @kernel_attn_fwd_steal_stub_mix_aic(")
    if aiv_idx == -1 or aic_idx == -1:
        raise RuntimeError(f"Missing _mix_aic or _mix_aiv (aic={aic_idx}, aiv={aiv_idx})")

    aiv_text = mlir_text[aiv_idx:]
    aic_text = mlir_text[aic_idx:aiv_idx]

    consts = {}
    for cm in re.finditer(r"(%\d+)\s*=\s*llvm\.mlir\.constant\((\d+)\s*:\s*i64\)\s*:\s*i64", aiv_text):
        consts[cm.group(1)] = int(cm.group(2))
    ub_offsets = []
    for pm in re.finditer(r"llvm\.inttoptr\s+(%\d+)\s*:\s*i64\s+to\s+!llvm\.ptr<6>", aiv_text):
        ub_offsets.append(consts.get(pm.group(1), 0))
    ub_offsets_sorted = sorted(set(ub_offsets))

    # Also find memref<... #hivm.address_space<ub>> sizes near inttoptr to estimate upper end of last UB buffer
    last_ub_off = ub_offsets_sorted[-1] if ub_offsets_sorted else 0
    # Conservative buffer tail estimate from all memref<...ub> shapes in aiv_text
    max_buf_bytes = 0
    for mm in re.finditer(r"memref<([0-9x]+)x(f32|bf16|f16|i32|i16|i8|i1),[^>]*#hivm\.address_space<ub>", aiv_text):
        dims = [int(x) for x in mm.group(1).split("x")]
        dt = mm.group(2)
        bpe = {"f32": 4, "i32": 4, "bf16": 2, "f16": 2, "i16": 2, "i8": 1, "i1": 1}[dt]
        sz = bpe
        for d in dims:
            sz *= d
        if sz > max_buf_bytes:
            max_buf_bytes = sz

    used_aic_syncs = sorted(set(int(x) for x in re.findall(r"INTRA\.BLOCKI\.mode\"[^\n]*sync_id = (\d+)", aic_text)))
    used_aiv_syncs = sorted(set(int(x) for x in re.findall(r"INTRA\.BLOCKI\.mode\"[^\n]*sync_id = (\d+)", aiv_text)))
    used_aiv_events = sorted(set(int(x) for x in re.findall(r"(?:SET|WAIT)\.FLAG\.IMM\"[^\n]*event_id = (\d+)", aiv_text)))

    # Pick two consecutive unused AIV sync_ids (and their +16 AIC counterparts)
    free_sync_pair = None
    for s in range(2, 15):
        if s not in used_aiv_syncs and (s + 1) not in used_aiv_syncs and s not in used_aic_syncs and (s + 1) not in used_aic_syncs and (s + 16) not in used_aic_syncs and (s + 17) not in used_aic_syncs:
            free_sync_pair = (s, s + 1)
            break
    # Pick an unused event_id on AIV for PIPE_V -> PIPE_S wait
    free_event = next((e for e in range(0, 6) if e not in used_aiv_events), 5)

    return {
        "ub_offsets": ub_offsets_sorted,
        "max_ub_offset": last_ub_off,
        "max_single_ub_buf_bytes": max_buf_bytes,
        "estimated_ub_top_bytes": last_ub_off + max_buf_bytes,
        "simt_216k_limit_bytes": 221184,
        "fits_216k_simt_ub": (last_ub_off + 4096) < 221184,
        "used_aic_sync_ids": used_aic_syncs,
        "used_aiv_sync_ids": used_aiv_syncs,
        "used_aiv_event_ids": used_aiv_events,
        "chosen_sync_pair": free_sync_pair,
        "chosen_aiv_event_id": free_event,
    }


def rewrite_attn_fwd_mlir(mlir_text: str, ssbuf_as: int, info: dict, alloc_ub_bits=None, atomic_mode: str = "scalar"):
    """Patch `_mix_aic` and `_mix_aiv` of the 128x128 Attention Fwd kernel for Dual-Die
    lock-free hardware atomic work-stealing via SSBuffer (!llvm.ptr<11>) + Mode 4 PIPE_S.

    atomic_mode:
      - "scalar": Call `llvm.hivm.atom.ADD.G.s32` DIRECTLY on AIV0's PIPE_S Scalar unit!
                  Keeps pure SIMD CV-Mix (`hivm.vf_mode<SIMD>`), ZERO SIMT VF, ZERO 32 KiB
                  SIMT DCache tax -> full 248 KiB UB available for full 128x128 D=128 Attention!
      - "simt"  : Legacy Layer 2/3 1-warp SIMT VF fallback (216 KiB UB limit).
    """
    alloc_ub_bytes = (alloc_ub_bits // 8) if alloc_ub_bits is not None else info["estimated_ub_top_bytes"]
    if atomic_mode == "simt" and alloc_ub_bytes + 512 > 221184:
        raise RuntimeError(
            f"UB COLLISION WITH 32 KiB SIMT DCACHE: kernel uses {alloc_ub_bytes} B "
            f"({alloc_ub_bytes/1024:.2f} KiB) > 216 KiB (221184 B) limit! "
            f"Use --atomic-mode scalar (0 UB tax) or smaller tile."
        )
    if atomic_mode == "scalar" and alloc_ub_bytes > 253952:
        raise RuntimeError(f"Kernel UB {alloc_ub_bytes} B exceeds 248 KiB hardware limit")
    _, _, _, mix_aic_bc, mix_aiv_bc = locate_bins()
    lib_dir = mix_aic_bc.parent
    aic_bc = lib_dir / "meta_op.aic.c310.O2.bc"
    aiv_bc = lib_dir / "meta_op.aiv.c310.O2.bc"
    host_bc = lib_dir / "host.O2.bc"

    extra_attrs = []
    if atomic_mode == "simt" and "bishengir.shared-mem-dynamic-size" not in mlir_text:
        extra_attrs.append('"bishengir.shared-mem-dynamic-size" = 221184 : i32')
    if "hivm.mix_aic_bitcode" not in mlir_text:
        extra_attrs.append(f'hivm.mix_aic_bitcode = #hivm.mix_aic_bitcode<"{mix_aic_bc}">')
    if "hivm.mix_aiv_bitcode" not in mlir_text:
        extra_attrs.append(f'hivm.mix_aiv_bitcode = #hivm.mix_aiv_bitcode<"{mix_aiv_bc}">')
    if "hivm.aic_bitcode" not in mlir_text and aic_bc.exists():
        extra_attrs.append(f'hivm.aic_bitcode = #hivm.aic_bitcode<"{aic_bc}">')
    if "hivm.aiv_bitcode" not in mlir_text and aiv_bc.exists():
        extra_attrs.append(f'hivm.aiv_bitcode = #hivm.aiv_bitcode<"{aiv_bc}">')
    if "hivm.host_bitcode" not in mlir_text and host_bc.exists():
        extra_attrs.append(f'hivm.host_bitcode = #hivm.host_bitcode<"{host_bc}">')
    if extra_attrs:
        mlir_text = mlir_text.replace(
            "module attributes {",
            "module attributes {" + ", ".join(extra_attrs) + ", ",
            1,
        )

    sync_req, sync_ack = info["chosen_sync_pair"]
    ev_id = info["chosen_aiv_event_id"]
    ub_slot_off = ((alloc_ub_bytes + 255) // 256) * 256 if atomic_mode == "simt" else None
    smem_off = (ub_slot_off + 256) if ub_slot_off is not None else None
    ssbuf_off = 2560

    aic_start = mlir_text.find("llvm.func @kernel_attn_fwd_steal_stub_mix_aic(")
    aiv_start = mlir_text.find("llvm.func @kernel_attn_fwd_steal_stub_mix_aiv(")
    if aic_start == -1 or aiv_start == -1 or not (aic_start < aiv_start):
        raise RuntimeError("Missing _mix_aic / _mix_aiv functions")

    prefix = mlir_text[:aic_start]
    aic_chunk = mlir_text[aic_start:aiv_start]
    aiv_chunk = mlir_text[aiv_start:]

    if atomic_mode == "simt":
        aiv_chunk = aiv_chunk.replace("hivm.vf_mode = #hivm.vf_mode<SIMD>", "hivm.vf_mode = #hivm.vf_mode<MIX>", 1)
        aiv_chunk = aiv_chunk.replace('parallel_mode = "simd"', 'parallel_mode = "mix_simd_simt"', 1)

    anchor_pat = re.compile(
        r'^(\s*)(%\d+)\s*=\s*llvm\.load\s+(%\d+)\s*:\s*!llvm\.ptr<1>\s*->\s*i32\s*\n'
        r'(\s*%\d+\s*=\s*llvm\.icmp\s+"sge"\s+\2,)',
        re.MULTILINE,
    )

    m_aic = anchor_pat.search(aic_chunk)
    if not m_aic:
        raise RuntimeError("Could not locate Cursor anchor load in _mix_aic")
    ind_c, tid_c, _, next_c = m_aic.group(1), m_aic.group(2), m_aic.group(3), m_aic.group(4)

    aic_repl = (
        f"{ind_c}%l3c_ssoff = llvm.mlir.constant({ssbuf_off} : i64) : i64\n"
        f"{ind_c}%l3c_ssptr = llvm.inttoptr %l3c_ssoff : i64 to !llvm.ptr<{ssbuf_as}>\n"
        f'{ind_c}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = {sync_req} : i64}}> : () -> ()\n'
        f"{ind_c}{tid_c} = llvm.load volatile %l3c_ssptr : !llvm.ptr<{ssbuf_as}> -> i32\n"
        f'{ind_c}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = {sync_req + 16} : i64}}> : () -> ()\n'
        f'{ind_c}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = {sync_ack + 16} : i64}}> : () -> ()\n'
        f'{ind_c}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = {sync_ack} : i64}}> : () -> ()\n'
        f"{next_c}"
    )
    aic_chunk = aic_chunk[: m_aic.start()] + aic_repl + aic_chunk[m_aic.end() :]

    m_aiv = anchor_pat.search(aiv_chunk)
    if not m_aiv:
        raise RuntimeError("Could not locate Cursor anchor load in _mix_aiv")
    ind_v, tid_v, cur_ptr_v, next_v = m_aiv.group(1), m_aiv.group(2), m_aiv.group(3), m_aiv.group(4)

    if atomic_mode == "scalar":
        vf_simt = ""
        aiv0_claim_body = (
            f"{ind_v}%l3v_c1 = llvm.mlir.constant(1 : i32) : i32\n"
            f"{ind_v}%l3v_c0 = llvm.mlir.constant(0 : i32) : i32\n"
            f'{ind_v}%l3v_tid0 = llvm.call_intrinsic "llvm.hivm.atom.ADD.G.s32"({cur_ptr_v}, %l3v_c1, %l3v_c0) : (!llvm.ptr<1>, i32, i32) -> i32\n'
        )
    else:
        vf_simt = """  llvm.func @claim_one_vf_simt(%cursor: !llvm.ptr<1>, %ub_slot: !llvm.ptr<6>, %smem: !llvm.ptr<6> {hivm.shared_memory}) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<32>, noinline = false, nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 32>} {
    %t = hivm_regbaseintrins.thread_id_x
    %z = llvm.mlir.constant(0 : i32) : i32
    %is0 = llvm.icmp "eq" %t, %z : i32
    llvm.cond_br %is0, ^bb_do, ^bb_done
  ^bb_do:
    %one = llvm.mlir.constant(1 : i32) : i32
    %tid = llvm.call_intrinsic "llvm.hivm.atom.ADD.G.s32"(%cursor, %one, %z) : (!llvm.ptr<1>, i32, i32) -> i32
    llvm.store %tid, %ub_slot : i32, !llvm.ptr<6>
    llvm.br ^bb_done
  ^bb_done:
    llvm.return
  }
"""
        aiv0_claim_body = (
            f"{ind_v}%l3v_t32 = llvm.mlir.constant(32 : i64) : i64\n"
            f"{ind_v}%l3v_t1 = llvm.mlir.constant(1 : i64) : i64\n"
            f"{ind_v}%l3v_uboff = llvm.mlir.constant({ub_slot_off} : i64) : i64\n"
            f"{ind_v}%l3v_ubslot = llvm.inttoptr %l3v_uboff : i64 to !llvm.ptr<6>\n"
            f"{ind_v}%l3v_smoff = llvm.mlir.constant({smem_off} : i64) : i64\n"
            f"{ind_v}%l3v_smem = llvm.inttoptr %l3v_smoff {{hivm.shared_memory}} : i64 to !llvm.ptr<6>\n"
            f"{ind_v}hivm_regbaseintrins.intrins.launch_func @claim_one_vf_simt threads in (%l3v_t32, %l3v_t1, %l3v_t1) args({cur_ptr_v}, %l3v_ubslot, %l3v_smem) : !llvm.ptr<1>, !llvm.ptr<6>, !llvm.ptr<6>\n"
            f'{ind_v}"hivm.intr.hivm.SET.FLAG.IMM"() <{{event_id = {ev_id} : i64, set_pipe = 1 : i64, wait_pipe = 0 : i64}}> : () -> ()\n'
            f'{ind_v}"hivm.intr.hivm.WAIT.FLAG.IMM"() <{{event_id = {ev_id} : i64, set_pipe = 1 : i64, wait_pipe = 0 : i64}}> : () -> ()\n'
            f"{ind_v}%l3v_tid0 = llvm.load %l3v_ubslot : !llvm.ptr<6> -> i32\n"
        )

    aiv_repl = (
        f'{ind_v}%l3v_sub = "hivm.intr.hivm.GET.SUBBLOCKID"() : () -> i64\n'
        f"{ind_v}%l3v_z64 = llvm.mlir.constant(0 : i64) : i64\n"
        f'{ind_v}%l3v_is0 = llvm.icmp "eq" %l3v_sub, %l3v_z64 : i64\n'
        f"{ind_v}%l3v_ssoff = llvm.mlir.constant({ssbuf_off} : i64) : i64\n"
        f"{ind_v}%l3v_ssptr = llvm.inttoptr %l3v_ssoff : i64 to !llvm.ptr<{ssbuf_as}>\n"
        f"{ind_v}llvm.cond_br %l3v_is0, ^bb_l3_aiv0, ^bb_l3_aiv1\n"
        f"  ^bb_l3_aiv0:\n"
        f"{aiv0_claim_body}"
        f"{ind_v}llvm.store volatile %l3v_tid0, %l3v_ssptr : i32, !llvm.ptr<{ssbuf_as}>\n"
        f'{ind_v}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = {sync_req} : i64}}> : () -> ()\n'
        f'{ind_v}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = {sync_ack} : i64}}> : () -> ()\n'
        f"{ind_v}llvm.br ^bb_l3_merge(%l3v_tid0 : i32)\n"
        f"  ^bb_l3_aiv1:\n"
        f'{ind_v}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = {sync_req} : i64}}> : () -> ()\n'
        f"{ind_v}%l3v_tid1 = llvm.load volatile %l3v_ssptr : !llvm.ptr<{ssbuf_as}> -> i32\n"
        f'{ind_v}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = {sync_ack} : i64}}> : () -> ()\n'
        f"{ind_v}llvm.br ^bb_l3_merge(%l3v_tid1 : i32)\n"
        f"  ^bb_l3_merge({tid_v}: i32):\n"
        f"{next_v}"
    )
    aiv_chunk = aiv_chunk[: m_aiv.start()] + aiv_repl + aiv_chunk[m_aiv.end() :]

    patched = prefix + aic_chunk + vf_simt + aiv_chunk
    rw_meta = {
        "atomic_mode": atomic_mode,
        "ssbuf_addrspace": ssbuf_as,
        "ssbuf_offset": ssbuf_off,
        "ub_slot_offset": ub_slot_off,
        "smem_offset": smem_off,
        "sync_req": sync_req,
        "sync_ack": sync_ack,
        "aiv_event_id": ev_id,
    }
    return patched, rw_meta


def static_safety_gate_attn(mlir_text: str, sync_req: int, sync_ack: int):
    # Also guard against BiShengIR DelayedCrossCoreGSS hoisting post-loop WAIT.INTRA.BLOCKI
    # into AIC ^bb0 before ^bb1 (causes AB-BA deadlock with AIV entering ^bb1).
    aic_s = mlir_text.find("llvm.func @kernel_attn_fwd_steal_stub_mix_aic(")
    aic_bb1 = mlir_text.find("^bb1(", aic_s) if aic_s != -1 else -1
    aic_bb0 = mlir_text[aic_s:aic_bb1] if (aic_s != -1 and aic_bb1 != -1) else ""
    aiv_s = mlir_text.find("llvm.func @kernel_attn_fwd_steal_stub_mix_aiv(")
    aiv_bb1 = mlir_text.find("^bb1(", aiv_s) if aiv_s != -1 else -1
    aiv_bb0 = mlir_text[aiv_s:aiv_bb1] if (aiv_s != -1 and aiv_bb1 != -1) else ""
    aic_bb0_waits = set(int(x) for x in re.findall(r"WAIT\.INTRA\.BLOCKI\.mode\"[^\n]*sync_id = (\d+)", aic_bb0))
    aiv_bb0_sets = set(int(x) for x in re.findall(r"SET\.INTRA\.BLOCKI\.mode\"[^\n]*sync_id = (\d+)", aiv_bb0))
    # Every sync_id waited by AIC in ^bb0 (mod 16) MUST be set by AIV in ^bb0 before ^bb1!
    no_abba_prologue_deadlock = all((w % 16) in aiv_bb0_sets for w in aic_bb0_waits)

    checks = {
        "zero_sync_block_lock": ("hivm.hir.sync_block_lock" not in mlir_text and "SYNC.BLOCK.LOCK" not in mlir_text),
        "has_mix_aic": ("@kernel_attn_fwd_steal_stub_mix_aic(" in mlir_text),
        "has_mix_aiv": ("@kernel_attn_fwd_steal_stub_mix_aiv(" in mlir_text),
        "has_simt_hw_atom_add": ('"llvm.hivm.atom.ADD.G.s32"' in mlir_text),
        "has_aiv0_leader_split": ("^bb_l3_aiv0:" in mlir_text and "^bb_l3_aiv1:" in mlir_text),
        "has_mode4_handshake": (
            f"sync_id = {sync_req} : i64" in mlir_text
            and f"sync_id = {sync_ack} : i64" in mlir_text
            and f"sync_id = {sync_req + 16} : i64" in mlir_text
            and f"sync_id = {sync_ack + 16} : i64" in mlir_text
        ),
        "no_abba_prologue_deadlock": no_abba_prologue_deadlock,
    }
    return all(checks.values()), checks


def compile_attn_mlir_to_npubin(patched_mlir: str, arch: str, workdir: Path, tag: str):
    after_path = workdir / f"attn_l3_{tag}.after.mlir"
    after_path.write_text(patched_mlir)
    _, bishengir_opt, hivmc, _, _ = locate_bins()

    lowered_path = workdir / f"attn_l3_{tag}.lowered.mlir"
    opt_proc = subprocess.run(
        [str(bishengir_opt), str(after_path), "--reconcile-unrealized-casts", "-o", str(lowered_path)],
        capture_output=True, text=True, timeout=120,
    )
    src_for_hivmc = lowered_path if (opt_proc.returncode == 0 and lowered_path.exists()) else after_path

    out_prefix = workdir / f"attn_l3_{tag}"
    cmd = [
        str(hivmc), str(src_for_hivmc),
        f"--target={arch}",
        "--enable-triton-kernel-compile",
        "--enable-simd-simt-mix-compile",
        "-o", str(out_prefix),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    obj_path = Path(f"{out_prefix}.o")
    if proc.returncode != 0 or not obj_path.exists():
        raise RuntimeError(f"hivmc-a5 failed (rc={proc.returncode}):\n{proc.stderr[-2500:]}")
    npubin_path = workdir / f"attn_l3_{tag}.npubin"
    npubin_path.write_bytes(obj_path.read_bytes())
    return npubin_path, after_path, obj_path.stat().st_size


# ---------------------------------------------------------------------------
# Strict npu-smi preflight
# ---------------------------------------------------------------------------

def parse_npu_smi(output: str):
    cards = {}
    process_section = False
    process_evidence = set()
    current = None
    for line in output.splitlines():
        if "Process id" in line:
            process_section = True
            continue
        if not line.startswith("|"):
            continue
        columns = [part.strip() for part in line.split("|")[1:-1]]
        if process_section:
            if "No running processes" in line:
                match = re.search(r"in NPU (\d+)", line)
                if match:
                    process_evidence.add(int(match[1]))
                elif "No running processes found" in line:
                    process_evidence.update(cards)
            elif columns and columns[0].isdigit():
                card = int(columns[0])
                if card not in cards or len(columns) < 2 or not columns[1].isdigit():
                    raise ValueError(f"Unrecognized NPU process row: {line}")
                cards[card]["busy"] = True
                process_evidence.add(card)
            continue
        if len(columns) == 4 and columns[0].isdigit():
            current = int(columns[0])
            thermal = re.fullmatch(r"\S+\s+(\d+)\s+\d+\s*/\s*\d+", columns[3])
            if not thermal:
                raise ValueError(f"Unrecognized NPU temperature row: {line}")
            cards[current] = {
                "name": columns[1],
                "health": columns[2],
                "temperature": int(thermal[1]),
                "busy": False,
                "util": None,
                "memory": None,
            }
        elif (
            len(columns) == 4
            and current is not None
            and not columns[0]
            and not columns[1]
            and re.match(r"[0-9A-Fa-f]{4}:", columns[2])
        ):
            metrics = re.fullmatch(r"(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", columns[3])
            if not metrics:
                raise ValueError(f"Unrecognized NPU utilization/memory row: {line}")
            cards[current]["util"] = int(metrics[1])
            cards[current]["memory"] = (int(metrics[2]), int(metrics[3]))
    if not cards or not process_section or process_evidence != set(cards):
        raise ValueError("Missing device or process information in npu-smi output")
    if any(c["util"] is None or c["memory"] is None for c in cards.values()):
        raise ValueError("Incomplete device metrics in npu-smi output")
    return cards


def select_idle_card(device_arg: str, allow_alarm: bool):
    status = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, check=True)
    cards = parse_npu_smi(status.stdout)
    retry_after = json.loads(os.environ.get("NPU_PREFLIGHT_RETRY_AFTER", "{}"))
    now = time.time()
    skipped = {cid for cid in cards if now < float(retry_after.get(str(cid), 0))}
    allowed_health = {"OK", "Alarm"} if allow_alarm else {"OK"}
    eligible = [
        cid for cid, info in cards.items()
        if cid not in skipped
        and info["health"] in allowed_health
        and info["util"] == 0
        and not info["busy"]
        and info["memory"][0] < info["memory"][1] * 0.15
    ]
    eligible.sort(key=lambda cid: (0 if cards[cid]["health"] == "OK" else 1, cards[cid]["temperature"], cid))
    if device_arg == "auto":
        if not eligible:
            raise RuntimeError(f"No eligible idle card (allow_alarm={allow_alarm}, skipped={sorted(skipped)})")
        selected = eligible[0]
    else:
        selected = int(device_arg)
        if selected not in eligible:
            raise RuntimeError(f"Card {selected} not eligible: {cards.get(selected)}")
    return selected, cards[selected]


# ---------------------------------------------------------------------------
# BlockMask generators & exact CPU FP32 Attention reference
# ---------------------------------------------------------------------------

def build_sparse_mask_tables(mask_type: str, num_q_heads: int, num_q_chunks: int, num_kv_chunks: int, block_m: int = 128, block_n: int = 128):
    """Build (kv_num_blks, kv_indices, kv_is_partial) for 3 Attention patterns (supports BM != BN)."""
    total_tasks = num_q_heads * num_q_chunks
    kv_num = torch.zeros((total_tasks,), dtype=torch.int32)
    kv_idx = torch.zeros((total_tasks, num_kv_chunks), dtype=torch.int32)
    kv_part = torch.zeros((total_tasks, num_kv_chunks), dtype=torch.int8)

    for hq in range(num_q_heads):
        for qr in range(num_q_chunks):
            t = hq * num_q_chunks + qr
            q_start_tok = qr * block_m
            q_end_tok = (qr + 1) * block_m  # exclusive
            if mask_type == "causal":
                # Active KV blocks: all kc where kc * block_n < q_end_tok
                cols, parts = [], []
                for kc in range(num_kv_chunks):
                    k_start_tok = kc * block_n
                    k_end_tok = (kc + 1) * block_n
                    if k_start_tok >= q_end_tok:
                        break
                    cols.append(kc)
                    parts.append(0 if k_end_tok <= q_start_tok else 1)
            elif mask_type == "doc_skew":
                # First half of sequence is ONE long causal doc; second half is independent 128-token short docs
                half_tok = (num_q_chunks // 2) * block_m
                cols, parts = [], []
                if q_start_tok < half_tok:
                    for kc in range(num_kv_chunks):
                        k_start_tok = kc * block_n
                        k_end_tok = (kc + 1) * block_n
                        if k_start_tok >= q_end_tok:
                            break
                        cols.append(kc)
                        parts.append(0 if k_end_tok <= q_start_tok else 1)
                else:
                    for kc in range(num_kv_chunks):
                        k_start_tok = kc * block_n
                        k_end_tok = (kc + 1) * block_n
                        if k_end_tok > q_start_tok and k_start_tok < q_end_tok:
                            cols.append(kc)
                            parts.append(1)
            elif mask_type == "flex_burst":
                # Irregular FlexAttention sparse mask: burst tasks attend to ALL KV blocks (full),
                # non-burst tasks attend to local ~128-token window (2 blocks)
                hq_local = hq % (num_q_heads // 2)
                local_tid = (num_q_chunks - 1 - qr) * (num_q_heads // 2) + hq_local
                if (local_tid % 14) < 2:
                    cols = list(range(0, num_kv_chunks))
                    parts = [0] * num_kv_chunks
                else:
                    kc_hi = min(num_kv_chunks - 1, (q_end_tok - 1) // block_n)
                    kc_lo = max(0, kc_hi - 1)
                    cols = [kc_lo, kc_hi] if kc_lo != kc_hi else [kc_hi]
                    parts = [0 if (c + 1) * block_n <= q_start_tok else 1 for c in cols]
            else:
                raise ValueError(mask_type)
            kv_num[t] = len(cols)
            for k, (c, p) in enumerate(zip(cols, parts)):
                kv_idx[t, k] = c
                kv_part[t, k] = p
    return kv_num, kv_idx, kv_part


def cpu_attn_reference(q_cpu, k_cpu, v_cpu, kv_num, kv_idx, kv_part, block_m, block_n, scale):
    """Exact FP32 reference matching _attn_fwd_exec_one_task (supports BM != BN)."""
    hq_total, seq_len, d = q_cpu.shape
    hkv_total = k_cpu.shape[0]
    gqa = hq_total // hkv_total
    nq = seq_len // block_m
    out = torch.zeros((hq_total, seq_len, d), dtype=torch.float32)
    lse = torch.zeros((hq_total, seq_len), dtype=torch.float32)

    q_f = q_cpu.float()
    k_f = k_cpu.float()
    v_f = v_cpu.float()
    r_offs = torch.arange(block_m, dtype=torch.int32)[:, None]
    c_offs = torch.arange(block_n, dtype=torch.int32)[None, :]

    for hq in range(hq_total):
        hkv = hq // gqa
        for qr in range(nq):
            t = hq * nq + qr
            n_blks = int(kv_num[t].item())
            q_start_tok = qr * block_m
            q_blk = q_f[hq, q_start_tok : q_start_tok + block_m]
            scores_list = []
            v_list = []
            for k_i in range(n_blks):
                kc = int(kv_idx[t, k_i].item())
                is_p = int(kv_part[t, k_i].item())
                k_start_tok = kc * block_n
                k_blk = k_f[hkv, k_start_tok : k_start_tok + block_n]
                v_blk = v_f[hkv, k_start_tok : k_start_tok + block_n]
                s = (q_blk @ k_blk.T) * scale
                if is_p != 0:
                    m_tok = (q_start_tok + r_offs) >= (k_start_tok + c_offs)
                    s = s.masked_fill(~m_tok, -1e6)
                scores_list.append(s)
                v_list.append(v_blk)
            all_s = torch.cat(scores_list, dim=-1)
            all_v = torch.cat(v_list, dim=0)
            m = all_s.max(dim=-1, keepdim=True).values
            p = torch.exp(all_s - m)
            l = p.sum(dim=-1, keepdim=True)
            out[hq, q_start_tok : q_start_tok + block_m] = (p / l) @ all_v
            lse[hq, q_start_tok : q_start_tok + block_m] = (m + torch.log(l)).squeeze(-1)
    return out, lse


def launch_attn_steal_hybrid(npubin_path: Path, grid_size: int, args_tuple, inter_cache_num=None, intra_cache_num=None, atomic_mode: str = "scalar"):
    extra = {}
    if inter_cache_num is not None:
        extra["buf_slot_num_of_crosscore"] = inter_cache_num
    if intra_cache_num is not None:
        extra["buf_slot_num_of_veccore"] = intra_cache_num

    if atomic_mode == "scalar":
        # Pure SIMD CV-Mix! No SIMT launcher override, no 32 KiB SIMT DCache tax -> FULL 248 KiB UB!
        kernel_attn_fwd_steal_stub[(grid_size,)](
            *args_tuple,
            compile_mode="simd_simt_template",
            multibuffer=False,
            enable_dynamic_cv_pipeline=False,
            enable_ubuf_saving=True,
            ir_override=str(npubin_path),
            **extra,
        )
        return

    from triton.runtime import driver

    orig_launcher_cls = driver.active.launcher_cls

    class _AttnMixSimtLauncher(orig_launcher_cls):
        def __init__(self, src, metadata):
            if hasattr(metadata, "_replace"):
                metadata = metadata._replace(
                    parallel_mode="mix_simd_simt", shared_mem_dynamic_size=221184
                )
            elif hasattr(metadata, "_data") and isinstance(metadata._data, dict):
                metadata._data["parallel_mode"] = "mix_simd_simt"
                metadata._data["shared_mem_dynamic_size"] = 221184
            super().__init__(src, metadata)

    driver.active.launcher_cls = _AttnMixSimtLauncher
    try:
        kernel_attn_fwd_steal_stub[(grid_size,)](
            *args_tuple,
            compile_mode="simd_simt_template",
            multibuffer=False,
            enable_dynamic_cv_pipeline=False,
            enable_ubuf_saving=True,
            shared_mem_dynamic_size=221184,
            ir_override=str(npubin_path),
            **extra,
        )
    finally:
        driver.active.launcher_cls = orig_launcher_cls


def run_silicon(
    workdir: Path,
    seq_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    full_grid: int,
    bench_iters: int,
    inter_cache_num=None,
    intra_cache_num=None,
    cv_pipeline_mode=None,
    atomic_mode: str = "scalar",
):
    target = triton.runtime.driver.active.get_current_target()
    arch = str(getattr(target, "arch", target))
    if not arch.startswith("Ascend950"):
        raise RuntimeError(f"Expected Ascend950* target, got {arch}")

    assert seq_len % block_m == 0 and seq_len % block_n == 0
    num_q_chunks = seq_len // block_m
    num_kv_chunks = seq_len // block_n
    scale = 1.0 / math.sqrt(head_dim)
    ssbuf_as = detect_ssbuf_addrspace()

    report = {
        "arch": arch,
        "seq_len": seq_len,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "block_m": block_m,
        "block_n": block_n,
        "atomic_mode": atomic_mode,
        "ssbuf_addrspace": ssbuf_as,
        "stages": {},
    }

    # Progressive safety stages: grid=2 (1 core/die) smoke first, then grid=28 full 3-way bench!
    stages = [
        ("smoke_g2_causal", 2, "causal", 1),
        ("full_g28_causal", full_grid, "causal", bench_iters),
        ("full_g28_doc_skew", full_grid, "doc_skew", bench_iters),
        ("full_g28_flex_burst", full_grid, "flex_burst", bench_iters),
    ]

    torch.manual_seed(42)
    q_cpu = (torch.randn((num_q_heads, seq_len, head_dim), dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    k_cpu = (torch.randn((num_kv_heads, seq_len, head_dim), dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    v_cpu = (torch.randn((num_kv_heads, seq_len, head_dim), dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    q_dev = q_cpu.to(DEVICE)
    k_dev = k_cpu.to(DEVICE)
    v_dev = v_cpu.to(DEVICE)
    causal_band = build_causal_band_table(block_m, block_n, DEVICE)

    compiled_by_grid = {}
    for sname, g, mask_type, iters in stages:
        half_grid = g // 2
        sdir = workdir / f"g{g}"
        sdir.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(sdir / "triton_cache")

        if g not in compiled_by_grid:
            before_mlir, _, mem_lines, alloc_ub_bits = capture_attn_fwd_llvm_mlir(
                arch, num_q_heads, num_kv_heads, num_q_chunks, num_kv_chunks,
                head_dim, block_m, block_n, half_grid, sdir,
                inter_cache_num=inter_cache_num, intra_cache_num=intra_cache_num,
                cv_pipeline_mode=cv_pipeline_mode,
            )
            info = analyze_attn_mlir(before_mlir)
            info["alloc_ub_bytes"] = (alloc_ub_bits // 8) if alloc_ub_bits is not None else None
            patched_mlir, rw_meta = rewrite_attn_fwd_mlir(
                before_mlir, ssbuf_as, info, alloc_ub_bits=alloc_ub_bits, atomic_mode=atomic_mode
            )
            safe, checks = static_safety_gate_attn(patched_mlir, rw_meta["sync_req"], rw_meta["sync_ack"])
            if not safe:
                report["stages"][sname] = {"status": "gate_rejected", "checks": checks, "info": info}
                break
            npubin_path, _, nbytes = compile_attn_mlir_to_npubin(patched_mlir, arch, sdir, tag=f"g{g}")
            compiled_by_grid[g] = (npubin_path, nbytes, info, rw_meta, mem_lines)

        npubin_path, nbytes, info, rw_meta, mem_lines = compiled_by_grid[g]

        kv_num_cpu, kv_idx_cpu, kv_part_cpu = build_sparse_mask_tables(
            mask_type, num_q_heads, num_q_chunks, num_kv_chunks, block_m=block_m, block_n=block_n
        )
        kv_num_dev = kv_num_cpu.to(DEVICE)
        kv_idx_dev = kv_idx_cpu.to(DEVICE)
        kv_part_dev = kv_part_cpu.to(DEVICE)

        tasks_per_die = num_q_chunks * (num_q_heads // 2)
        total_tasks = num_q_heads * num_q_chunks

        cursor = torch.zeros((64,), dtype=torch.int32, device=DEVICE)
        o_dyn = torch.full_like(q_dev, float("nan"))
        lse_dyn = torch.full((num_q_heads, seq_len), float("nan"), dtype=torch.float32, device=DEVICE)
        ledger = torch.full((g, tasks_per_die), -1, dtype=torch.int32, device=DEVICE)
        lengths = torch.full((g,), -1, dtype=torch.int32, device=DEVICE)

        common_consts = (
            num_q_heads, num_kv_heads, num_q_chunks, num_kv_chunks,
            head_dim, block_m, block_n, half_grid,
        )

        dyn_args = (
            cursor, o_dyn, lse_dyn, q_dev, k_dev, v_dev, causal_band,
            kv_num_dev, kv_idx_dev, kv_part_dev, ledger, lengths,
            seq_len, seq_len, scale, *common_consts,
        )

        # Warmup + correctness check
        launch_attn_steal_hybrid(
            npubin_path, g, dyn_args,
            inter_cache_num=inter_cache_num, intra_cache_num=intra_cache_num,
            atomic_mode=atomic_mode,
        )
        torch.npu.synchronize()

        # Verify task claims (0 dup, 0 miss, 100% Die-0/Die-1 affinity!)
        used = lengths.cpu().tolist()
        rows = ledger.cpu().tolist()
        claimed = []
        die_affinity_ok = True
        hq_half = num_q_heads // 2
        for cid, (r, sz) in enumerate(zip(rows, used)):
            if 0 <= sz <= tasks_per_die:
                for tid in r[:sz]:
                    claimed.append(tid)
                    hq_t = tid // num_q_chunks
                    expected_die = 0 if cid < half_grid else 1
                    actual_die = 0 if hq_t < hq_half else 1
                    if expected_die != actual_die:
                        die_affinity_ok = False
        claims = Counter(claimed)
        dup = sum(1 for v in claims.values() if v > 1)
        miss = sum(1 for t in range(total_tasks) if claims[t] == 0)

        # Compare against static ZigZag on-device AND exact CPU FP32 reference!
        o_zz = torch.full_like(q_dev, float("nan"))
        lse_zz = torch.full_like(lse_dyn, float("nan"))
        zz_args = (
            o_zz, lse_zz, q_dev, k_dev, v_dev, causal_band,
            kv_num_dev, kv_idx_dev, kv_part_dev,
            seq_len, seq_len, scale, *common_consts,
        )
        kernel_attn_fwd_static_zigzag[(g,)](*zz_args, multibuffer=False)
        torch.npu.synchronize()

        # Exact bitwise match between Dynamic Steal and Static ZigZag (same inner compute!)
        o_dyn_cpu = o_dyn.cpu().float()
        o_zz_cpu = o_zz.cpu().float()
        lse_dyn_cpu = lse_dyn.cpu()
        lse_zz_cpu = lse_zz.cpu()
        vs_zz_max_err = float((o_dyn_cpu - o_zz_cpu).abs().max().item()) if torch.isfinite(o_dyn_cpu).all() else float("inf")
        lse_vs_zz_err = float((lse_dyn_cpu - lse_zz_cpu).abs().max().item()) if torch.isfinite(lse_dyn_cpu).all() else float("inf")

        # Also check CPU FP32 reference on smoke (and full_g28_causal / doc_skew / flex_burst)
        ref_o, ref_lse = cpu_attn_reference(
            q_cpu, k_cpu, v_cpu, kv_num_cpu, kv_idx_cpu, kv_part_cpu, block_m, block_n, scale
        )
        vs_cpu_max_err = float((o_dyn_cpu - ref_o).abs().max().item()) if torch.isfinite(o_dyn_cpu).all() else float("inf")
        lse_vs_cpu_err = float((lse_dyn_cpu - ref_lse).abs().max().item()) if torch.isfinite(lse_dyn_cpu).all() else float("inf")

        correct = (
            (claims == Counter(range(total_tasks)))
            and die_affinity_ok
            and (vs_zz_max_err == 0.0)
            and (vs_cpu_max_err < 1e-2)
        )

        srec = {
            "grid": g,
            "mask_type": mask_type,
            "total_tasks": total_tasks,
            "active_kv_blocks_total": int(kv_num_cpu.sum().item()),
            "npubin_bytes": nbytes,
            "ub_info": {
                "max_ub_offset": info["max_ub_offset"],
                "estimated_ub_top_bytes": info["estimated_ub_top_bytes"],
                "ub_slot_offset": rw_meta["ub_slot_offset"],
                "mem_lines": mem_lines[:6],
            },
            "status": "passed" if correct else "incorrect",
            "die_affinity_ok": die_affinity_ok,
            "active_cores": sum(1 for s in used if s > 0),
            "min_core_tasks": min(used),
            "max_core_tasks": max(used),
            "lengths": used,
            "dup": dup,
            "miss": miss,
            "final_cursors": [int(cursor[0].cpu().item()), int(cursor[32].cpu().item())],
            "vs_zigzag_max_abs_err": vs_zz_max_err,
            "lse_vs_zigzag_max_abs_err": lse_vs_zz_err,
            "vs_cpu_fp32_max_abs_err": vs_cpu_max_err,
            "lse_vs_cpu_fp32_max_abs_err": lse_vs_cpu_err,
        }

        if not correct:
            report["stages"][sname] = srec
            break

        if iters > 1:
            o_rr = torch.empty_like(q_dev)
            lse_rr = torch.empty_like(lse_dyn)
            rr_args = (
                o_rr, lse_rr, q_dev, k_dev, v_dev, causal_band,
                kv_num_dev, kv_idx_dev, kv_part_dev,
                seq_len, seq_len, scale, *common_consts,
            )
            kernel_attn_fwd_static_rr[(g,)](*rr_args, multibuffer=False)
            torch.npu.synchronize()

            def _bench_event(fn_run, pre_fn=None):
                ts = []
                for _ in range(iters):
                    if pre_fn is not None:
                        pre_fn()
                    e0 = torch.npu.Event(enable_timing=True)
                    e1 = torch.npu.Event(enable_timing=True)
                    e0.record()
                    fn_run()
                    e1.record()
                    torch.npu.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1000.0)
                return round(sorted(ts)[len(ts) // 2], 2)

            dyn_p50 = _bench_event(
                lambda: launch_attn_steal_hybrid(
                    npubin_path, g, dyn_args,
                    inter_cache_num=inter_cache_num, intra_cache_num=intra_cache_num,
                    atomic_mode=atomic_mode,
                ),
                pre_fn=lambda: cursor.zero_(),
            )
            zz_p50 = _bench_event(
                lambda: kernel_attn_fwd_static_zigzag[(g,)](*zz_args, multibuffer=False)
            )
            rr_p50 = _bench_event(
                lambda: kernel_attn_fwd_static_rr[(g,)](*rr_args, multibuffer=False)
            )
            srec.update({
                "bench_iters": iters,
                "dyn_dualdie_steal_p50_us": dyn_p50,
                "static_m12_zigzag_p50_us": zz_p50,
                "static_dualdie_rr_p50_us": rr_p50,
                "speedup_vs_zigzag": round(zz_p50 / dyn_p50, 3),
                "speedup_vs_rr": round(rr_p50 / dyn_p50, 3),
                "delta_us_per_task_vs_zigzag": round((dyn_p50 - zz_p50) / (total_tasks / g), 2),
            })

        report["stages"][sname] = srec
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=["inspect", "compile-check", "run"], required=True)
    parser.add_argument("--arch", default="Ascend950PR_9579")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-alarm", action="store_true")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--num-q-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--block-m", type=int, default=128)
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--inter-cache-num", type=int, default=None)
    parser.add_argument("--intra-cache-num", type=int, default=None)
    parser.add_argument("--cv-pipeline-mode", default=None, help="Optional --set-cv-pipeline-mode value (e.g. off)")
    parser.add_argument(
        "--atomic-mode",
        choices=["scalar", "simt"],
        default="scalar",
        help="'scalar': direct PIPE_S llvm.hivm.atom.ADD.G.s32 (pure SIMD, 0 UB tax, full 248 KiB UB); 'simt': 1-warp SIMT VF (216 KiB UB limit)",
    )
    parser.add_argument("--grid", type=int, default=28)
    parser.add_argument("--bench-iters", type=int, default=15)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "layer3_attn_128x128",
    )
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    nq = args.seq_len // args.block_m
    nk = args.seq_len // args.block_n

    if args.phase in ("inspect", "compile-check"):
        ssbuf_as = detect_ssbuf_addrspace()
        before_mlir, before_path, mem_lines, alloc_ub_bits = capture_attn_fwd_llvm_mlir(
            args.arch, args.num_q_heads, args.num_kv_heads, nq, nk,
            args.head_dim, args.block_m, args.block_n, args.grid // 2, out_dir,
            inter_cache_num=args.inter_cache_num, intra_cache_num=args.intra_cache_num,
            cv_pipeline_mode=args.cv_pipeline_mode,
        )
        info = analyze_attn_mlir(before_mlir)
        alloc_ub_bytes = (alloc_ub_bits // 8) if alloc_ub_bits is not None else None
        info["alloc_ub_bytes"] = alloc_ub_bytes
        print(f"[{args.phase}] ssbuf_addrspace = {ssbuf_as}")
        print(
            f"[{args.phase}] compiler Allocated UB = {alloc_ub_bytes} B "
            f"({(alloc_ub_bytes or 0)/1024:.2f} KiB) vs 216 KiB (221184 B) SIMT+SIMD limit"
        )
        print(f"[{args.phase}] used_aic_syncs={info['used_aic_sync_ids']}, used_aiv_syncs={info['used_aiv_sync_ids']}, chosen_pair={info['chosen_sync_pair']}, chosen_ev={info['chosen_aiv_event_id']}")
        if args.phase == "inspect":
            return 0

        patched_mlir, rw_meta = rewrite_attn_fwd_mlir(
            before_mlir, ssbuf_as, info, alloc_ub_bits=alloc_ub_bits, atomic_mode=args.atomic_mode
        )
        safe, checks = static_safety_gate_attn(patched_mlir, rw_meta["sync_req"], rw_meta["sync_ack"])
        print(f"[compile-check] safety_gate={safe} checks={checks}")
        if not safe:
            return 1
        npubin_path, after_path, nbytes = compile_attn_mlir_to_npubin(patched_mlir, args.arch, out_dir, tag="128x128")
        print(f"[compile-check] COMPILED_OK npubin={npubin_path} ({nbytes} bytes)")
        (out_dir / "attn_l3_compile_check.json").write_text(
            json.dumps({"info": info, "rewrite": rw_meta, "checks": checks, "npubin_bytes": nbytes, "mem_lines": mem_lines}, indent=2) + "\n"
        )
        return 0

    if not args._worker:
        card_id, card_info = select_idle_card(args.device, args.allow_alarm)
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(card_id)
        env["ASCEND_DEVICE_ID"] = "0"
        env["NPU_PREFLIGHT_DEVICE"] = str(card_id)
        env["NPU_PREFLIGHT_HEALTH"] = card_info["health"]
        env["MAX_JOBS"] = "4"
        env["TORCHINDUCTOR_COMPILE_THREADS"] = "4"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--phase", "run",
            "--_worker",
            "--seq-len", str(args.seq_len),
            "--num-q-heads", str(args.num_q_heads),
            "--num-kv-heads", str(args.num_kv_heads),
            "--head-dim", str(args.head_dim),
            "--block-m", str(args.block_m),
            "--block-n", str(args.block_n),
            "--grid", str(args.grid),
            "--bench-iters", str(args.bench_iters),
            "--atomic-mode", str(args.atomic_mode),
            "--out-dir", str(out_dir),
        ]
        if args.inter_cache_num is not None:
            cmd += ["--inter-cache-num", str(args.inter_cache_num)]
        if args.intra_cache_num is not None:
            cmd += ["--intra-cache-num", str(args.intra_cache_num)]
        if args.cv_pipeline_mode is not None:
            cmd += ["--cv-pipeline-mode", str(args.cv_pipeline_mode)]
        print(
            f"[layer3-attn] Launching {args.block_m}x{args.block_n} (D={args.head_dim}, L={args.seq_len}, atomic={args.atomic_mode}) Attention Fwd on physical NPU {card_id} "
            f"(health={card_info['health']}, temp={card_info['temperature']}C)",
            flush=True,
        )
        return subprocess.call(cmd, env=env)

    report = run_silicon(
        workdir=out_dir / "run_work",
        seq_len=args.seq_len,
        num_q_heads=args.num_q_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        block_m=args.block_m,
        block_n=args.block_n,
        full_grid=args.grid,
        bench_iters=args.bench_iters,
        inter_cache_num=args.inter_cache_num,
        intra_cache_num=args.intra_cache_num,
        cv_pipeline_mode=args.cv_pipeline_mode,
        atomic_mode=args.atomic_mode,
    )
    report["physical_card"] = int(os.environ["NPU_PREFLIGHT_DEVICE"])
    report["card_health"] = os.environ.get("NPU_PREFLIGHT_HEALTH", "unknown")
    report["triton_version"] = triton.__version__
    report["torch_version"] = torch.__version__
    report["torch_npu_version"] = torch_npu.__version__
    report["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")

    out_file = out_dir / f"layer3_attn_128x128_L{args.seq_len}_silicon.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== Layer 3 Real {args.block_m}x{args.block_n} (D={args.head_dim}, L={args.seq_len}) Attention Fwd Summary ===")
    for sname, srec in report["stages"].items():
        base = (
            f"  {sname:22s} status={srec['status']:9s} "
            f"active={srec.get('active_cores')}/{srec.get('grid')} die_ok={srec.get('die_affinity_ok')} "
            f"tasks=[{srec.get('min_core_tasks')}..{srec.get('max_core_tasks')}] "
            f"dup={srec.get('dup')} miss={srec.get('miss')} "
            f"vs_zz={srec.get('vs_zigzag_max_abs_err', 0):.1e} vs_cpu={srec.get('vs_cpu_fp32_max_abs_err', 0):.2e}"
        )
        if "dyn_dualdie_steal_p50_us" in srec:
            base += (
                f" | dyn={srec['dyn_dualdie_steal_p50_us']}us "
                f"m12_zz={srec['static_m12_zigzag_p50_us']}us ({srec['speedup_vs_zigzag']}x) "
                f"rr={srec['static_dualdie_rr_p50_us']}us ({srec['speedup_vs_rr']}x)"
            )
        print(base)
    print("\nSaved:", out_file)
    return 0 if all(s["status"] == "passed" for s in report["stages"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
