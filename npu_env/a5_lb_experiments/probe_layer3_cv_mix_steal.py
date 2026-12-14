#!/usr/bin/env python3
"""Layer 3 low-level IR piercing: 1 AIC : 2 AIV CV-Mix (Cube tl.dot + SIMD Vector + SIMT HW Atomic Work-Stealing).

Proves on Ascend A5 (dav-3510) that a real 1 AIC : 2 AIV CV-Mix kernel (Cube mmad +
direct L0C->UB Fixpipe + 256B/cycle RegBase SIMD post-processing) can execute lock-free
dynamic work-stealing across all 28 core groups with ZERO `sync_block_lock`:
  1. Only Leader AIV0 (`GET.SUBBLOCKID == 0`) launches 1-warp SIMT `@claim_one_vf_simt`
     (`llvm.hivm.atom.ADD.G.s32`) -> writes `tid` into AIV0's on-chip UB slot -> Scalar reads `tid`.
  2. AIV0 broadcasts `tid` to its paired AIC and sibling AIV1 via A5's 3KB on-chip SSBuffer
     (`__ssbuf__`, or L2/GM per-group slot fallback) using Mode 4 `PIPE_S` hardware sync
     (`SET/WAIT.INTRA.BLOCKI.mode` with free `sync_id = 4, 5, 20, 21`).
  3. All 3 cores (AIC + AIV0 + AIV1) receive the exact same `tid` every iteration (including
     the exit sentinel `tid >= N`), run real Cube `tl.dot` + L0C->UB Fixpipe + SIMD `exp`,
     and exit in strict lockstep (0 desync, 0 deadlock).

Phases:
  --phase inspect       : CPU-only; detect `__ssbuf__` LLVM addrspace via `bisheng` and inspect
                          `_mix_aic` / `_mix_aiv` UB footprint and sync IDs.
  --phase compile-check : CPU-only; rewrite `_mix_aic` + `_mix_aiv` + inject `@claim_one_vf_simt`,
                          enforce static anti-deadlock gate, and compile `.npubin` via `hivmc-a5`.
  --phase run           : Progressive silicon verification (`grid=1 -> 2 -> 28`) on uniform and
                          skewed Cube matmul workloads, benchmarking dynamic CV-Mix stealing vs
                          static CV-Mix RR / Chunk baselines via `torch.npu.Event`.
"""
import argparse
from collections import Counter
import json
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
# Triton CV-Mix kernels (identical Cube mmad + SIMD Vector math across all 3)
# ---------------------------------------------------------------------------

@triton.jit
def kernel_cv_mix_steal_stub(
    Cursor,       # *i32: global atomic counter (live anchor; also [32..32+grid) for gm channel)
    WorkLoads,    # *i32: [N] Cube matmul inner-loop repeats per task
    A,            # *fp16: [N, BM, BK]
    B,            # *fp16: [N, BK, BN]
    Out,          # *fp32: [N, BM, BN]
    Ledger,       # *i32: [grid, N] claimed task IDs
    Lengths,      # *i32: [grid] tasks claimed per core group
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    i = 0
    keep = 1
    while (keep == 1) & (i < N):
        tid = tl.load(Cursor, volatile=True)
        if (tid >= 0) & (tid < N):
            iters = tl.load(WorkLoads + tid)
            a_ptrs = A + tid * (BM * BK) + offs_m[:, None] * BK + offs_k[None, :]
            b_ptrs = B + tid * (BK * BN) + offs_k[:, None] * BN + offs_n[None, :]
            a_tile = tl.load(a_ptrs)
            b_tile = tl.load(b_ptrs)
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            k = 0
            while k < iters:
                acc = tl.dot(a_tile, b_tile, acc)
                k += 1
            out_tile = tl.exp(acc * 0.001) + acc * 0.25
            out_ptrs = Out + tid * (BM * BN) + offs_m[:, None] * BN + offs_n[None, :]
            tl.store(out_ptrs, out_tile)
            tl.store(Ledger + pid * N + i, tid)
            i += 1
        else:
            keep = 0
    tl.store(Lengths + pid, i)


@triton.jit
def kernel_cv_mix_static_rr(
    WorkLoads, A, B, Out,
    N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    tid = pid
    while tid < N:
        iters = tl.load(WorkLoads + tid)
        a_ptrs = A + tid * (BM * BK) + offs_m[:, None] * BK + offs_k[None, :]
        b_ptrs = B + tid * (BK * BN) + offs_k[:, None] * BN + offs_n[None, :]
        a_tile = tl.load(a_ptrs)
        b_tile = tl.load(b_ptrs)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        k = 0
        while k < iters:
            acc = tl.dot(a_tile, b_tile, acc)
            k += 1
        out_tile = tl.exp(acc * 0.001) + acc * 0.25
        out_ptrs = Out + tid * (BM * BN) + offs_m[:, None] * BN + offs_n[None, :]
        tl.store(out_ptrs, out_tile)
        tid += GRID


@triton.jit
def kernel_cv_mix_static_chunk(
    WorkLoads, A, B, Out,
    N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    chunk = (N + GRID - 1) // GRID
    start = pid * chunk
    end = tl.minimum(start + chunk, N)
    tid = start
    while tid < end:
        iters = tl.load(WorkLoads + tid)
        a_ptrs = A + tid * (BM * BK) + offs_m[:, None] * BK + offs_k[None, :]
        b_ptrs = B + tid * (BK * BN) + offs_k[:, None] * BN + offs_n[None, :]
        a_tile = tl.load(a_ptrs)
        b_tile = tl.load(b_ptrs)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        k = 0
        while k < iters:
            acc = tl.dot(a_tile, b_tile, acc)
            k += 1
        out_tile = tl.exp(acc * 0.001) + acc * 0.25
        out_ptrs = Out + tid * (BM * BN) + offs_m[:, None] * BN + offs_n[None, :]
        tl.store(out_ptrs, out_tile)
        tid += 1


# ---------------------------------------------------------------------------
# Toolchain discovery, __ssbuf__ addrspace detection & IR capture/rewriting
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
    """Lower `#hivm.address_space<ssbuf>` via `bishengir-opt --convert-hivm-to-llvm` on CPU
    to obtain the authoritative LLVM address-space integer for SSBuffer on dav-c310 (11)."""
    _, bishengir_opt, _, _, _ = locate_bins()
    src = "module { func.func @t(%p: memref<1xi32, #hivm.address_space<ssbuf>>) { return } }\n"
    proc = subprocess.run(
        [str(bishengir_opt), "--convert-hivm-to-llvm", "--convert-func-to-llvm"],
        input=src,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"bishengir-opt ssbuf probe failed:\n{proc.stderr[-1000:]}")
    m = re.search(r"!llvm\.ptr<(\d+)>", proc.stdout)
    if not m:
        raise RuntimeError(f"Could not find !llvm.ptr<N> in bishengir-opt output:\n{proc.stdout[:1000]}")
    return int(m.group(1)), proc.stdout


def capture_cv_mix_llvm_mlir(arch: str, n: int, bm: int, bn: int, bk: int, workdir: Path):
    """Compile `kernel_cv_mix_steal_stub` and capture MLIR right after `convert-hivm-to-llvm`."""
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
    sig = {
        "Cursor": "*i32",
        "WorkLoads": "*i32",
        "A": "*fp16",
        "B": "*fp16",
        "Out": "*fp32",
        "Ledger": "*i32",
        "Lengths": "*i32",
        "N": "constexpr",
        "BM": "constexpr",
        "BN": "constexpr",
        "BK": "constexpr",
    }
    consts = {"N": n, "BM": bm, "BN": bn, "BK": bk}
    src = ASTSource(fn=kernel_cv_mix_steal_stub, signature=sig, constexprs=consts)
    opts = backend.parse_options({"compile_mode": "simd_simt_template", "debug": False})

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
    bc_path = workdir / "cv_stub.bcmlir"
    bc_path.write_text(bcmlir)

    bishengir_compile, _, _, _, _ = locate_bins()
    cmd = [
        str(bishengir_compile),
        str(bc_path),
        f"--target={arch}",
        "--disable-ffts",
        "--enable-hfusion-compile=true",
        "--enable-triton-kernel-compile=true",
        "--enable-simd-simt-mix-compile",
        "--mlir-print-ir-after=convert-hivm-to-llvm",
        "-o",
        str(workdir / "cv_stub_orig"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"bishengir-compile CV-Mix failed:\n{proc.stderr[-2000:]}")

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
    before_path = workdir / "layer3.before.mlir"
    before_path.write_text(mlir_text)
    return mlir_text, before_path


def find_max_ub_offset(mlir_text: str):
    """Find largest integer constant cast to `!llvm.ptr<6>` (UB) in `_mix_aiv` so our
    AIV0 UB scratch slot never overlaps any compiler-allocated UB tensor."""
    aiv_idx = mlir_text.find("llvm.func @kernel_cv_mix_steal_stub_mix_aiv(")
    if aiv_idx == -1:
        return 0
    aiv_text = mlir_text[aiv_idx:]
    consts = {}
    for cm in re.finditer(r"(%\d+)\s*=\s*llvm\.mlir\.constant\((\d+)\s*:\s*i64\)\s*:\s*i64", aiv_text):
        consts[cm.group(1)] = int(cm.group(2))
    max_off = 0
    for pm in re.finditer(r"llvm\.inttoptr\s+(%\d+)\s*:\s*i64\s+to\s+!llvm\.ptr<6>", aiv_text):
        v = consts.get(pm.group(1), 0)
        if v > max_off:
            max_off = v
    return max_off


def rewrite_cv_mix_mlir(mlir_text: str, channel: str, ssbuf_as: int):
    """Patch both `_mix_aic` and `_mix_aiv` in the post-ConvertHIVMToLLVM MLIR module:
      - Inject `@claim_one_vf_simt` (1-warp `thread_id_x == 0` executing `llvm.hivm.atom.ADD.G.s32`).
      - Mark `_mix_aiv` with `hivm.vf_mode = #hivm.vf_mode<MIX>`, `parallel_mode = "mix_simd_simt"`,
        and module `"bishengir.shared-mem-dynamic-size" = 221184 : i32` (216KB UB + 32KB SIMT DCache).
      - Replace the `Cursor` anchor load in `_mix_aiv` with Leader AIV0 atomic claim + broadcast
        via `SSBuffer` (or GM slot) + Mode 4 `PIPE_S` (`sync_id = 4, 5`).
      - Replace the `Cursor` anchor load in `_mix_aic` with Mode 4 `PIPE_S` receive (`sync_id = 4`)
        + read `tid` + forward to AIV1 (`sync_id = 20`) + wait AIV1 ACK (`sync_id = 21`) +
        ACK AIV0 (`sync_id = 5`).
    """
    _, _, _, mix_aic_bc, mix_aiv_bc = locate_bins()
    lib_dir = mix_aic_bc.parent
    aic_bc = lib_dir / "meta_op.aic.c310.O2.bc"
    aiv_bc = lib_dir / "meta_op.aiv.c310.O2.bc"
    host_bc = lib_dir / "host.O2.bc"
    extra_attrs = []
    if "bishengir.shared-mem-dynamic-size" not in mlir_text:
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

    max_ub = find_max_ub_offset(mlir_text)
    # Place AIV0's 4B UB slot safely above existing UB buffers (aligned to 4KB) and well inside 216KB.
    ub_slot_off = max(65536, ((max_ub + 32768) // 4096) * 4096)
    smem_off = ub_slot_off + 4096
    if smem_off + 4096 > 210000:
        raise RuntimeError(f"Insufficient free UB for SIMT scratch: max_ub={max_ub}, ub_slot_off={ub_slot_off}")

    # SSBuffer offset: 2560 bytes (inside 3KB hardware capacity, clear of low offsets)
    ssbuf_off = 2560

    aic_start = mlir_text.find("llvm.func @kernel_cv_mix_steal_stub_mix_aic(")
    aiv_start = mlir_text.find("llvm.func @kernel_cv_mix_steal_stub_mix_aiv(")
    if aic_start == -1 or aiv_start == -1 or not (aic_start < aiv_start):
        raise RuntimeError(f"Expected _mix_aic before _mix_aiv (aic={aic_start}, aiv={aiv_start})")

    prefix = mlir_text[:aic_start]
    aic_chunk = mlir_text[aic_start:aiv_start]
    aiv_chunk = mlir_text[aiv_start:]

    # Mark _mix_aiv as MIX (SIMD + SIMT hybrid on AIV); keep _mix_aic pure SIMD/Cube.
    aiv_chunk = aiv_chunk.replace(
        "hivm.vf_mode = #hivm.vf_mode<SIMD>",
        "hivm.vf_mode = #hivm.vf_mode<MIX>",
        1,
    )
    aiv_chunk = aiv_chunk.replace(
        'parallel_mode = "simd"',
        'parallel_mode = "mix_simd_simt"',
        1,
    )

    anchor_pat = re.compile(
        r'^(\s*)(%\d+)\s*=\s*llvm\.load\s+(%\d+)\s*:\s*!llvm\.ptr<1>\s*->\s*i32\s*\n'
        r'(\s*%\d+\s*=\s*llvm\.icmp\s+"sge"\s+\2,)',
        re.MULTILINE,
    )

    # --- Patch _mix_aic ---
    m_aic = anchor_pat.search(aic_chunk)
    if not m_aic:
        raise RuntimeError("Could not find Cursor anchor load in _mix_aic")
    ind_c, tid_c, cur_ptr_c, next_c = m_aic.group(1), m_aic.group(2), m_aic.group(3), m_aic.group(4)

    if channel == "ssbuf":
        aic_repl = (
            f"{ind_c}%l3c_ssoff = llvm.mlir.constant({ssbuf_off} : i64) : i64\n"
            f"{ind_c}%l3c_ssptr = llvm.inttoptr %l3c_ssoff : i64 to !llvm.ptr<{ssbuf_as}>\n"
            f'{ind_c}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 4 : i64}}> : () -> ()\n'
            f"{ind_c}{tid_c} = llvm.load volatile %l3c_ssptr : !llvm.ptr<{ssbuf_as}> -> i32\n"
            f'{ind_c}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 20 : i64}}> : () -> ()\n'
            f'{ind_c}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 21 : i64}}> : () -> ()\n'
            f'{ind_c}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 5 : i64}}> : () -> ()\n'
            f"{next_c}"
        )
    elif channel == "gm":
        # Per-core-group GM slot at Cursor[32 + block_idx * 32] (128B cache-line separated)
        aic_repl = (
            f'{ind_c}%l3c_bid = "hivm.intr.hivm.GET.BLOCK.IDX"() : () -> i64\n'
            f"{ind_c}%l3c_c32 = llvm.mlir.constant(32 : i64) : i64\n"
            f"{ind_c}%l3c_b1 = llvm.add %l3c_bid, %l3c_c32 : i64\n"
            f"{ind_c}%l3c_sidx = llvm.mul %l3c_b1, %l3c_c32 : i64\n"
            f"{ind_c}%l3c_slot = llvm.getelementptr {cur_ptr_c}[%l3c_sidx] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i32\n"
            f'{ind_c}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 4 : i64}}> : () -> ()\n'
            f"{ind_c}{tid_c} = llvm.load volatile %l3c_slot : !llvm.ptr<1> -> i32\n"
            f'{ind_c}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 20 : i64}}> : () -> ()\n'
            f'{ind_c}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 21 : i64}}> : () -> ()\n'
            f'{ind_c}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 5 : i64}}> : () -> ()\n'
            f"{next_c}"
        )
    else:
        raise ValueError(f"Unknown channel {channel}")

    aic_chunk = aic_chunk[: m_aic.start()] + aic_repl + aic_chunk[m_aic.end() :]

    # --- Patch _mix_aiv ---
    m_aiv = anchor_pat.search(aiv_chunk)
    if not m_aiv:
        raise RuntimeError("Could not find Cursor anchor load in _mix_aiv")
    ind_v, tid_v, cur_ptr_v, next_v = m_aiv.group(1), m_aiv.group(2), m_aiv.group(3), m_aiv.group(4)

    # 1-warp SIMT VF injected right before `_mix_aiv` (AIV core type)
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

    if channel == "ssbuf":
        aiv_repl = (
            f'{ind_v}%l3v_sub = "hivm.intr.hivm.GET.SUBBLOCKID"() : () -> i64\n'
            f"{ind_v}%l3v_z64 = llvm.mlir.constant(0 : i64) : i64\n"
            f'{ind_v}%l3v_is0 = llvm.icmp "eq" %l3v_sub, %l3v_z64 : i64\n'
            f"{ind_v}%l3v_ssoff = llvm.mlir.constant({ssbuf_off} : i64) : i64\n"
            f"{ind_v}%l3v_ssptr = llvm.inttoptr %l3v_ssoff : i64 to !llvm.ptr<{ssbuf_as}>\n"
            f"{ind_v}llvm.cond_br %l3v_is0, ^bb_l3_aiv0, ^bb_l3_aiv1\n"
            f"  ^bb_l3_aiv0:\n"
            f"{ind_v}%l3v_t32 = llvm.mlir.constant(32 : i64) : i64\n"
            f"{ind_v}%l3v_t1 = llvm.mlir.constant(1 : i64) : i64\n"
            f"{ind_v}%l3v_uboff = llvm.mlir.constant({ub_slot_off} : i64) : i64\n"
            f"{ind_v}%l3v_ubslot = llvm.inttoptr %l3v_uboff : i64 to !llvm.ptr<6>\n"
            f"{ind_v}%l3v_smoff = llvm.mlir.constant({smem_off} : i64) : i64\n"
            f"{ind_v}%l3v_smem = llvm.inttoptr %l3v_smoff {{hivm.shared_memory}} : i64 to !llvm.ptr<6>\n"
            f"{ind_v}hivm_regbaseintrins.intrins.launch_func @claim_one_vf_simt threads in (%l3v_t32, %l3v_t1, %l3v_t1) args({cur_ptr_v}, %l3v_ubslot, %l3v_smem) : !llvm.ptr<1>, !llvm.ptr<6>, !llvm.ptr<6>\n"
            f'{ind_v}"hivm.intr.hivm.SET.FLAG.IMM"() <{{event_id = 3 : i64, set_pipe = 1 : i64, wait_pipe = 0 : i64}}> : () -> ()\n'
            f'{ind_v}"hivm.intr.hivm.WAIT.FLAG.IMM"() <{{event_id = 3 : i64, set_pipe = 1 : i64, wait_pipe = 0 : i64}}> : () -> ()\n'
            f"{ind_v}%l3v_tid0 = llvm.load %l3v_ubslot : !llvm.ptr<6> -> i32\n"
            f"{ind_v}llvm.store volatile %l3v_tid0, %l3v_ssptr : i32, !llvm.ptr<{ssbuf_as}>\n"
            f'{ind_v}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 4 : i64}}> : () -> ()\n'
            f'{ind_v}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 5 : i64}}> : () -> ()\n'
            f"{ind_v}llvm.br ^bb_l3_merge(%l3v_tid0 : i32)\n"
            f"  ^bb_l3_aiv1:\n"
            f'{ind_v}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 4 : i64}}> : () -> ()\n'
            f"{ind_v}%l3v_tid1 = llvm.load volatile %l3v_ssptr : !llvm.ptr<{ssbuf_as}> -> i32\n"
            f'{ind_v}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 5 : i64}}> : () -> ()\n'
            f"{ind_v}llvm.br ^bb_l3_merge(%l3v_tid1 : i32)\n"
            f"  ^bb_l3_merge({tid_v}: i32):\n"
            f"{next_v}"
        )
    elif channel == "gm":
        aiv_repl = (
            f'{ind_v}%l3v_sub = "hivm.intr.hivm.GET.SUBBLOCKID"() : () -> i64\n'
            f"{ind_v}%l3v_z64 = llvm.mlir.constant(0 : i64) : i64\n"
            f'{ind_v}%l3v_is0 = llvm.icmp "eq" %l3v_sub, %l3v_z64 : i64\n'
            f'{ind_v}%l3v_bid = "hivm.intr.hivm.GET.BLOCK.IDX"() : () -> i64\n'
            f"{ind_v}%l3v_c32 = llvm.mlir.constant(32 : i64) : i64\n"
            f"{ind_v}%l3v_b1 = llvm.add %l3v_bid, %l3v_c32 : i64\n"
            f"{ind_v}%l3v_sidx = llvm.mul %l3v_b1, %l3v_c32 : i64\n"
            f"{ind_v}%l3v_slot = llvm.getelementptr {cur_ptr_v}[%l3v_sidx] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i32\n"
            f"{ind_v}llvm.cond_br %l3v_is0, ^bb_l3_aiv0, ^bb_l3_aiv1\n"
            f"  ^bb_l3_aiv0:\n"
            f"{ind_v}%l3v_t32 = llvm.mlir.constant(32 : i64) : i64\n"
            f"{ind_v}%l3v_t1 = llvm.mlir.constant(1 : i64) : i64\n"
            f"{ind_v}%l3v_uboff = llvm.mlir.constant({ub_slot_off} : i64) : i64\n"
            f"{ind_v}%l3v_ubslot = llvm.inttoptr %l3v_uboff : i64 to !llvm.ptr<6>\n"
            f"{ind_v}%l3v_smoff = llvm.mlir.constant({smem_off} : i64) : i64\n"
            f"{ind_v}%l3v_smem = llvm.inttoptr %l3v_smoff {{hivm.shared_memory}} : i64 to !llvm.ptr<6>\n"
            f"{ind_v}hivm_regbaseintrins.intrins.launch_func @claim_one_vf_simt threads in (%l3v_t32, %l3v_t1, %l3v_t1) args({cur_ptr_v}, %l3v_ubslot, %l3v_smem) : !llvm.ptr<1>, !llvm.ptr<6>, !llvm.ptr<6>\n"
            f'{ind_v}"hivm.intr.hivm.SET.FLAG.IMM"() <{{event_id = 3 : i64, set_pipe = 1 : i64, wait_pipe = 0 : i64}}> : () -> ()\n'
            f'{ind_v}"hivm.intr.hivm.WAIT.FLAG.IMM"() <{{event_id = 3 : i64, set_pipe = 1 : i64, wait_pipe = 0 : i64}}> : () -> ()\n'
            f"{ind_v}%l3v_tid0 = llvm.load %l3v_ubslot : !llvm.ptr<6> -> i32\n"
            f"{ind_v}llvm.store volatile %l3v_tid0, %l3v_slot : i32, !llvm.ptr<1>\n"
            f'{ind_v}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 4 : i64}}> : () -> ()\n'
            f'{ind_v}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 5 : i64}}> : () -> ()\n'
            f"{ind_v}llvm.br ^bb_l3_merge(%l3v_tid0 : i32)\n"
            f"  ^bb_l3_aiv1:\n"
            f'{ind_v}"hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 4 : i64}}> : () -> ()\n'
            f"{ind_v}%l3v_tid1 = llvm.load volatile %l3v_slot : !llvm.ptr<1> -> i32\n"
            f'{ind_v}"hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{{pipe = 0 : i64, sync_id = 5 : i64}}> : () -> ()\n'
            f"{ind_v}llvm.br ^bb_l3_merge(%l3v_tid1 : i32)\n"
            f"  ^bb_l3_merge({tid_v}: i32):\n"
            f"{next_v}"
        )

    aiv_chunk = aiv_chunk[: m_aiv.start()] + aiv_repl + aiv_chunk[m_aiv.end() :]
    patched = prefix + aic_chunk + vf_simt + aiv_chunk
    meta = {
        "channel": channel,
        "ssbuf_addrspace": ssbuf_as,
        "ssbuf_offset": ssbuf_off,
        "max_existing_ub_offset": max_ub,
        "aiv0_ub_slot_offset": ub_slot_off,
        "aiv0_smem_offset": smem_off,
    }
    return patched, meta


def static_safety_gate_layer3(mlir_text: str):
    checks = {
        "zero_sync_block_lock_op": ("hivm.hir.sync_block_lock" not in mlir_text and "SYNC.BLOCK.LOCK" not in mlir_text),
        "has_mix_aic": ("@kernel_cv_mix_steal_stub_mix_aic(" in mlir_text),
        "has_mix_aiv": ("@kernel_cv_mix_steal_stub_mix_aiv(" in mlir_text),
        "has_direct_fixpipe_l0c_to_ub": ("fixpipe_nz2nd_dual_float_to_float_4d_to_2d_ubuf" in mlir_text),
        "has_simt_hw_atom_add": ('"llvm.hivm.atom.ADD.G.s32"' in mlir_text),
        "has_subblock0_leader_guard": ("^bb_l3_aiv0:" in mlir_text and "^bb_l3_aiv1:" in mlir_text),
        "has_mode4_pipe_s_handshake": (
            'sync_id = 4 : i64' in mlir_text
            and 'sync_id = 5 : i64' in mlir_text
            and 'sync_id = 20 : i64' in mlir_text
            and 'sync_id = 21 : i64' in mlir_text
        ),
    }
    return all(checks.values()), checks


def compile_cv_mix_mlir_to_npubin(patched_mlir: str, arch: str, workdir: Path, tag: str):
    after_path = workdir / f"layer3_{tag}.after.mlir"
    after_path.write_text(patched_mlir)
    _, bishengir_opt, hivmc, mix_aic_bc, mix_aiv_bc = locate_bins()

    lowered_path = workdir / f"layer3_{tag}.lowered.mlir"
    opt_proc = subprocess.run(
        [str(bishengir_opt), str(after_path), "--reconcile-unrealized-casts", "-o", str(lowered_path)],
        capture_output=True, text=True, timeout=120,
    )
    src_for_hivmc = lowered_path if (opt_proc.returncode == 0 and lowered_path.exists()) else after_path

    out_prefix = workdir / f"layer3_{tag}"
    attempts = [
        [
            str(hivmc), str(src_for_hivmc),
            f"--target={arch}",
            "--enable-triton-kernel-compile",
            "--enable-simd-simt-mix-compile",
            "-o", str(out_prefix),
        ],
        [
            str(hivmc), str(src_for_hivmc),
            f"--target={arch}",
            "--enable-triton-kernel-compile",
            "-o", str(out_prefix),
        ],
    ]
    errors = []
    for cmd in attempts:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        obj_path = Path(f"{out_prefix}.o")
        if proc.returncode == 0 and obj_path.exists():
            npubin_path = workdir / f"layer3_{tag}.npubin"
            npubin_path.write_bytes(obj_path.read_bytes())
            return npubin_path, after_path, cmd, obj_path.stat().st_size
        errors.append(f"cmd={cmd}\nrc={proc.returncode}\n{proc.stderr[-1800:]}")
    raise RuntimeError("hivmc-a5 failed for Layer 3 CV-Mix MLIR:\n" + "\n---\n".join(errors))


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
        and info["memory"][0] < info["memory"][1] * 0.10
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
# Reference math & progressive silicon verification
# ---------------------------------------------------------------------------

def cpu_reference(a_cpu: torch.Tensor, b_cpu: torch.Tensor, w_cpu: torch.Tensor):
    # Each task tid computes acc = iters * (A[tid] @ B[tid]), then exp(acc*0.001) + acc*0.25
    mm = torch.bmm(a_cpu.float(), b_cpu.float())  # [N, BM, BN]
    acc = mm * w_cpu.float().view(-1, 1, 1)
    return torch.exp(acc * 0.001) + acc * 0.25


def make_workloads(n: int, mode: str, heavy_iters: int = 800):
    if mode == "uniform_light":
        return torch.full((n,), 4, dtype=torch.int32)
    if mode == "uniform_attn":
        return torch.full((n,), max(8, heavy_iters // 10), dtype=torch.int32)
    if mode == "skewed_cluster":
        w = torch.full((n,), 4, dtype=torch.int32)
        heavy = max(1, int(n * 0.15))
        w[:heavy] = heavy_iters
        return w
    if mode == "skewed_stride28":
        w = torch.full((n,), 4, dtype=torch.int32)
        for t in range(n):
            if (t % 28) < 4:
                w[t] = heavy_iters
        return w
    raise ValueError(mode)


def launch_cv_mix_hybrid(npubin_path: Path, g: int, cursor, w_dev, a_dev, b_dev, out_dev, ledger, lengths, n: int, bm: int, bn: int, bk: int):
    from triton.runtime import driver

    orig_launcher_cls = driver.active.launcher_cls

    class _CvMixSimtLauncher(orig_launcher_cls):
        def __init__(self, src, metadata):
            if hasattr(metadata, "_replace"):
                metadata = metadata._replace(
                    parallel_mode="mix_simd_simt", shared_mem_dynamic_size=221184
                )
            elif hasattr(metadata, "_data") and isinstance(metadata._data, dict):
                metadata._data["parallel_mode"] = "mix_simd_simt"
                metadata._data["shared_mem_dynamic_size"] = 221184
            super().__init__(src, metadata)

    driver.active.launcher_cls = _CvMixSimtLauncher
    try:
        kernel_cv_mix_steal_stub[(g,)](
            cursor, w_dev, a_dev, b_dev, out_dev, ledger, lengths, n, bm, bn, bk,
            compile_mode="simd_simt_template",
            shared_mem_dynamic_size=221184,
            ir_override=str(npubin_path),
        )
    finally:
        driver.active.launcher_cls = orig_launcher_cls


def run_silicon(channel: str, workdir: Path, full_grid: int, bm: int, bn: int, bk: int, bench_iters: int, heavy_iters: int):
    target = triton.runtime.driver.active.get_current_target()
    arch = str(getattr(target, "arch", target))
    if not arch.startswith("Ascend950"):
        raise RuntimeError(f"Expected Ascend950* target, got {arch}")

    ssbuf_as, _ = detect_ssbuf_addrspace()
    report = {
        "arch": arch,
        "channel": channel,
        "ssbuf_addrspace": ssbuf_as,
        "tile": [bm, bn, bk],
        "heavy_iters": heavy_iters,
        "stages": {},
    }
    stages = [
        ("smoke_g1", 1, 8, "uniform_light", 1),
        ("dual_g2", 2, 32, "uniform_light", 1),
        ("full_uniform_light", full_grid, 256, "uniform_light", bench_iters),
        ("full_uniform_attn", full_grid, 256, "uniform_attn", bench_iters),
        ("full_skewed_cluster", full_grid, 256, "skewed_cluster", bench_iters),
        ("full_skewed_stride28", full_grid, 256, "skewed_stride28", bench_iters),
    ]

    compiled_cache = {}
    for sname, g, n, wmode, iters in stages:
        sdir = workdir / f"n{n}_{channel}"
        sdir.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(sdir / "triton_cache")
        if n not in compiled_cache:
            before_mlir, _ = capture_cv_mix_llvm_mlir(arch, n=n, bm=bm, bn=bn, bk=bk, workdir=sdir)
            patched_mlir, rw_meta = rewrite_cv_mix_mlir(before_mlir, channel=channel, ssbuf_as=ssbuf_as)
            safe, checks = static_safety_gate_layer3(patched_mlir)
            if not safe:
                report["stages"][sname] = {"status": "gate_rejected", "checks": checks}
                break
            npubin_path, _, _, nbytes = compile_cv_mix_mlir_to_npubin(
                patched_mlir, arch, sdir, tag=f"{channel}_n{n}"
            )
            compiled_cache[n] = (npubin_path, nbytes, rw_meta)
        npubin_path, nbytes, rw_meta = compiled_cache[n]

        torch.manual_seed(42)
        # Keep A/B small so repeated accumulation stays well-conditioned in FP32
        a_cpu = ((torch.randn((n, bm, bk), dtype=torch.float32) * 0.05)).half().contiguous()
        b_cpu = ((torch.randn((n, bk, bn), dtype=torch.float32) * 0.05)).half().contiguous()
        # Inject unique task fingerprint on element [0,0] to detect any AIC/AIV tid mismatch immediately!
        a_cpu[:, 0, 0] = (torch.arange(n, dtype=torch.float32) * 0.001 + 0.1).half()
        b_cpu[:, 0, 0] = 1.0
        w_cpu = make_workloads(n, wmode, heavy_iters=heavy_iters)
        ref = cpu_reference(a_cpu, b_cpu, w_cpu)

        a_dev = a_cpu.to(DEVICE)
        b_dev = b_cpu.to(DEVICE)
        w_dev = w_cpu.to(DEVICE)
        # Allocate generous Cursor buffer for both Cursor[0] and per-group GM slots [32..]
        cursor = torch.zeros((4096,), dtype=torch.int32, device=DEVICE)
        out_dev = torch.full((n, bm, bn), float("nan"), dtype=torch.float32, device=DEVICE)
        ledger = torch.full((g, n), -1, dtype=torch.int32, device=DEVICE)
        lengths = torch.full((g,), -1, dtype=torch.int32, device=DEVICE)

        launch_cv_mix_hybrid(
            npubin_path, g, cursor, w_dev, a_dev, b_dev, out_dev, ledger, lengths, n, bm, bn, bk
        )
        torch.npu.synchronize()

        out_cpu = out_dev.cpu()
        used = lengths.cpu().tolist()
        rows = ledger.cpu().tolist()
        claimed = []
        for r, sz in zip(rows, used):
            if 0 <= sz <= n:
                claimed.extend(r[:sz])
        claims = Counter(claimed)
        dup = sum(1 for v in claims.values() if v > 1)
        miss = sum(1 for t in range(n) if claims[t] == 0)
        diff = (out_cpu - ref).abs()
        max_err = float(diff.max().item()) if torch.isfinite(out_cpu).all() else float("inf")
        allclose_ok = bool(torch.isfinite(out_cpu).all() and torch.allclose(out_cpu, ref, atol=2e-3, rtol=2e-3))
        correct = (claims == Counter(range(n))) and allclose_ok

        srec = {
            "grid": g,
            "n": n,
            "workload": wmode,
            "npubin_bytes": nbytes,
            "rewrite": rw_meta,
            "status": "passed" if correct else "incorrect",
            "active_cores": sum(1 for s in used if s > 0),
            "min_core_tasks": min(used),
            "max_core_tasks": max(used),
            "lengths": used,
            "dup": dup,
            "miss": miss,
            "final_cursor": int(cursor[0].cpu().item()),
            "max_abs_err": max_err,
            "allclose_ok": allclose_ok,
        }
        if not correct:
            report["stages"][sname] = srec
            break

        if iters > 1:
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
                lambda: launch_cv_mix_hybrid(
                    npubin_path, g, cursor, w_dev, a_dev, b_dev, out_dev, ledger, lengths, n, bm, bn, bk
                ),
                pre_fn=lambda: cursor[0].zero_(),
            )

            out_rr = torch.empty_like(out_dev)
            kernel_cv_mix_static_rr[(g,)](w_dev, a_dev, b_dev, out_rr, n, bm, bn, bk, g)
            torch.npu.synchronize()
            rr_err = float((out_rr.cpu() - ref).abs().max().item())
            rr_p50 = _bench_event(
                lambda: kernel_cv_mix_static_rr[(g,)](w_dev, a_dev, b_dev, out_rr, n, bm, bn, bk, g)
            )

            out_ck = torch.empty_like(out_dev)
            kernel_cv_mix_static_chunk[(g,)](w_dev, a_dev, b_dev, out_ck, n, bm, bn, bk, g)
            torch.npu.synchronize()
            ck_err = float((out_ck.cpu() - ref).abs().max().item())
            ck_p50 = _bench_event(
                lambda: kernel_cv_mix_static_chunk[(g,)](w_dev, a_dev, b_dev, out_ck, n, bm, bn, bk, g)
            )

            srec.update({
                "bench_iters": iters,
                "dyn_cv_mix_p50_us": dyn_p50,
                "static_rr_p50_us": rr_p50,
                "static_chunk_p50_us": ck_p50,
                "speedup_vs_rr": round(rr_p50 / dyn_p50, 3),
                "speedup_vs_chunk": round(ck_p50 / dyn_p50, 3),
                "static_rr_max_err": rr_err,
                "static_chunk_max_err": ck_err,
            })

        report["stages"][sname] = srec
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=["inspect", "compile-check", "run"], required=True)
    parser.add_argument("--channel", choices=["ssbuf", "gm"], default="ssbuf")
    parser.add_argument("--arch", default="Ascend950PR_9579")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-alarm", action="store_true")
    parser.add_argument("--grid", type=int, default=28)
    parser.add_argument("--bm", type=int, default=32)
    parser.add_argument("--bn", type=int, default=32)
    parser.add_argument("--bk", type=int, default=16)
    parser.add_argument("--heavy-iters", type=int, default=800)
    parser.add_argument("--bench-iters", type=int, default=15)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "layer3_cv_mix",
    )
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "inspect":
        ssbuf_as, ll_txt = detect_ssbuf_addrspace()
        print(f"[inspect] Detected __ssbuf__ LLVM addrspace = {ssbuf_as}")
        for ln in ll_txt.splitlines():
            if "define " in ln or "store " in ln:
                print(" ", ln[:160])
        before_mlir, before_path = capture_cv_mix_llvm_mlir(
            args.arch, n=64, bm=args.bm, bn=args.bn, bk=args.bk, workdir=out_dir
        )
        print(f"[inspect] Captured {before_path}, max_aiv_ub_offset={find_max_ub_offset(before_mlir)}")
        return 0

    if args.phase == "compile-check":
        ssbuf_as, _ = detect_ssbuf_addrspace()
        print(f"[compile-check] Detected __ssbuf__ LLVM addrspace = {ssbuf_as}")
        res = {}
        for ch in ("ssbuf", "gm"):
            cdir = out_dir / f"compile_{ch}"
            cdir.mkdir(parents=True, exist_ok=True)
            rec = {"channel": ch, "arch": args.arch, "ssbuf_addrspace": ssbuf_as}
            try:
                before_mlir, before_path = capture_cv_mix_llvm_mlir(
                    args.arch, n=256, bm=args.bm, bn=args.bn, bk=args.bk, workdir=cdir
                )
                patched_mlir, rw_meta = rewrite_cv_mix_mlir(before_mlir, channel=ch, ssbuf_as=ssbuf_as)
                safe, checks = static_safety_gate_layer3(patched_mlir)
                rec["rewrite"] = rw_meta
                rec["safety_gate_passed"] = safe
                rec["safety_checks"] = checks
                rec["before_mlir"] = str(before_path)
                if not safe:
                    rec["status"] = "gate_rejected"
                else:
                    npubin_path, after_path, cmd, nbytes = compile_cv_mix_mlir_to_npubin(
                        patched_mlir, args.arch, cdir, tag=ch
                    )
                    rec["after_mlir"] = str(after_path)
                    rec["npubin"] = str(npubin_path)
                    rec["npubin_bytes"] = nbytes
                    rec["hivmc_cmd"] = cmd
                    rec["status"] = "compiled_ok"
            except Exception as exc:
                rec["status"] = "compile_error"
                rec["error"] = f"{type(exc).__name__}: {exc}"
                rec["traceback"] = traceback.format_exc()
            res[ch] = rec
            print(
                f"[layer3 compile-check] channel={ch:5s} status={rec['status']} "
                f"gate={rec.get('safety_gate_passed')} bytes={rec.get('npubin_bytes')} err={rec.get('error')}"
            )
        out_file = out_dir / "layer3_compile_check.json"
        out_file.write_text(json.dumps(res, indent=2) + "\n")
        print("Saved:", out_file)
        return 0 if any(r["status"] == "compiled_ok" for r in res.values()) else 1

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
            "--channel", args.channel,
            "--grid", str(args.grid),
            "--bm", str(args.bm),
            "--bn", str(args.bn),
            "--bk", str(args.bk),
            "--heavy-iters", str(args.heavy_iters),
            "--bench-iters", str(args.bench_iters),
            "--out-dir", str(out_dir),
        ]
        print(
            f"[layer3] Launching 1 AIC : 2 AIV CV-Mix work-stealing on physical NPU {card_id} "
            f"(health={card_info['health']}, temp={card_info['temperature']}C, channel={args.channel})",
            flush=True,
        )
        return subprocess.call(cmd, env=env)

    report = run_silicon(
        channel=args.channel,
        workdir=out_dir / "run_work",
        full_grid=args.grid,
        bm=args.bm,
        bn=args.bn,
        bk=args.bk,
        bench_iters=args.bench_iters,
        heavy_iters=args.heavy_iters,
    )
    report["physical_card"] = int(os.environ["NPU_PREFLIGHT_DEVICE"])
    report["card_health"] = os.environ.get("NPU_PREFLIGHT_HEALTH", "unknown")
    report["triton_version"] = triton.__version__
    report["torch_version"] = torch.__version__
    report["torch_npu_version"] = torch_npu.__version__
    report["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")

    out_file = out_dir / f"layer3_silicon_{args.channel}.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== Layer 3 1-AIC:2-AIV CV-Mix (Cube + SIMD + SIMT atom.ADD) Summary ({args.channel}) ===")
    for sname, srec in report["stages"].items():
        base = (
            f"  {sname:22s} status={srec['status']:9s} "
            f"active={srec.get('active_cores')}/{srec.get('grid')} "
            f"tasks=[{srec.get('min_core_tasks')}..{srec.get('max_core_tasks')}] "
            f"dup={srec.get('dup')} miss={srec.get('miss')} max_err={srec.get('max_abs_err', 0):.2e}"
        )
        if "dyn_cv_mix_p50_us" in srec:
            base += (
                f" | dyn={srec['dyn_cv_mix_p50_us']}us "
                f"rr={srec['static_rr_p50_us']}us ({srec['speedup_vs_rr']}x) "
                f"chunk={srec['static_chunk_p50_us']}us ({srec['speedup_vs_chunk']}x)"
            )
        print(base)
    print("\nSaved:", out_file)
    return 0 if all(s["status"] == "passed" for s in report["stages"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
