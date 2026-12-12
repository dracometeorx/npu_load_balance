#!/usr/bin/env python3
"""Layer 1 low-level IR piercing for Ascend A5 hardware atomics (triton-ascend >= 3.6).

Proves whether Ascend A5 hardware atomics (`llvm.hivm.atom.{ADD,CAS,EXCH}.G.s32`) can
implement lock-free dynamic work-stealing and mutual-exclusion spinlocks when bypassing
`triton-ascend`'s 1024-thread SIMT bug and SIMD `sync_block_lock` serialization.

Mechanism:
  1. Compile a clean Triton kernel stub with `bishengir-compile --pure-simt --num-warps=1
     --threads-per-warp=32 --mlir-print-ir-after=convert-ascend-dpx-to-hivmregbaseintrins`
     to capture the native A5 `hivm_regbaseintrins` MLIR for the current chip SKU.
  2. Rewrite the `*_vf_simt` function in MLIR:
       - Insert an entry guard `if (thread_id_x != 0) return;` so exactly ONE thread per
         AI Core executes the scalar work-stealing / spinlock loop (fixing the 1024-thread
         clobber bug without violating hardware warp alignment).
       - Strip redundant `hivm_regbaseintrins.sync_threads` inside the single-thread loop
         (prevents any warp-divergence barrier hang).
       - For `ir_spinlock_xchg`, ensure a memory barrier (`intr.hivm.mem.bar.ss.all`) is
         placed before releasing the spinlock (`EXCH(..., 0)`).
       - Optionally instrument `llvm.hivm.atom.*` calls with `hivm_regbaseintrins.clock64`
         accumulated into `Cycles[pid]` to measure per-atomic hardware latency.
  3. Enforce a mandatory static anti-deadlock IR gate:
       - Zero `sync_block_lock`
       - Zero `sync_threads`
       - Entry `thread_id_x == 0` guard present
       - Expected `llvm.hivm.atom.{ADD|CAS|EXCH}.G.s32` intrinsic present
  4. Compile the patched MLIR directly to `.npubin` via `hivmc-a5` and launch via
     Triton's native `ir_override="*.npubin"` hook.
  5. Safe progressive silicon execution: `grid=1 (N=8)` -> `grid=2 (N=64)` ->
     `grid=28 (N=256, N=1024, multi-round stress)`.

Usage:
  # CPU-only IR rewrite + hivmc-a5 compilation verification:
  python3 npu_env/a5_lb_experiments/probe_layer1_ir_atomics.py --phase compile-check

  # Silicon verification (defaults to healthy OK idle card; --allow-alarm for non-benchmark):
  python3 npu_env/a5_lb_experiments/probe_layer1_ir_atomics.py --phase run --out-dir results/layer1
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import traceback

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


DEVICE = "npu:0"
MAX_SPINS = tl.constexpr(1024)
MAX_LOCK_SPINS = tl.constexpr(8192)
MAX_TOTAL_SPINS = tl.constexpr(131072)

ALL_LAYER1_PROBES = [
    "ir_atom_add",
    "ir_atom_cas",
    "ir_spinlock_xchg",
    "ir_atom_add_dualdie",
]

EXPECTED_INTRINSIC = {
    "ir_atom_add": "llvm.hivm.atom.ADD.G.s32",
    "ir_atom_cas": "llvm.hivm.atom.CAS.G.s32",
    "ir_spinlock_xchg": "llvm.hivm.atom.EXCH.G.s32",
    "ir_atom_add_dualdie": "llvm.hivm.atom.ADD.G.s32",
}


# ---------------------------------------------------------------------------
# Triton kernel stubs (matched signatures for ir_override="*.npubin")
# ---------------------------------------------------------------------------

@triton.jit
def kernel_ir_atom_add(Cursor, Ledger, Lengths, Cycles, N: tl.constexpr):
    pid = tl.program_id(0)
    i = 0
    keep = 1
    while (keep == 1) & (i < N):
        tid = tl.atomic_add(Cursor, 1, sem="acq_rel", scope="gpu")
        if (tid >= 0) & (tid < N):
            tl.store(Ledger + pid * N + i, tid)
            i += 1
        else:
            keep = 0
    tl.store(Lengths + pid, i)
    tl.store(Cycles + pid, 0)


@triton.jit
def kernel_ir_atom_add_dualdie(Cursor, Ledger, Lengths, Cycles, N: tl.constexpr, HALF_GRID: tl.constexpr):
    """Dual-die work stealing: cores [0..HALF_GRID-1] claim [0..N/2) via Cursor[0],
    cores [HALF_GRID..grid-1] claim [N/2..N) via Cursor[32] (128B cache-line separated).
    """
    pid = tl.program_id(0)
    is_die1 = pid >= HALF_GRID
    cur_off = tl.where(is_die1, 32, 0)
    base_tid = tl.where(is_die1, N // 2, 0)
    half_n = N // 2
    i = 0
    keep = 1
    while (keep == 1) & (i < half_n):
        local_tid = tl.atomic_add(Cursor + cur_off, 1, sem="acq_rel", scope="gpu")
        if (local_tid >= 0) & (local_tid < half_n):
            tl.store(Ledger + pid * N + i, base_tid + local_tid)
            i += 1
        else:
            keep = 0
    tl.store(Lengths + pid, i)
    tl.store(Cycles + pid, 0)


@triton.jit
def kernel_ir_atom_cas(Cursor, Ledger, Lengths, Spins, Cycles, N: tl.constexpr):
    pid = tl.program_id(0)
    i = 0
    total_spins = 0
    keep = 1
    while (keep == 1) & (i < N) & (total_spins < MAX_TOTAL_SPINS):
        claimed = 0
        tid = -1
        spins = 0
        cur = tl.load(Cursor, volatile=True)
        while (claimed == 0) & (spins < MAX_SPINS) & (cur >= 0) & (cur < N):
            old = tl.atomic_cas(Cursor, cur, cur + 1, sem="acq_rel", scope="gpu")
            if old == cur:
                tid = old
                claimed = 1
            else:
                cur = old
                spins += 1
                total_spins += 1
        if claimed == 1:
            tl.store(Ledger + pid * N + i, tid)
            i += 1
        else:
            keep = 0
    tl.store(Lengths + pid, i)
    tl.store(Spins + pid, total_spins)
    tl.store(Cycles + pid, 0)


@triton.jit
def kernel_ir_spinlock_xchg(Lock, Cursor, Ledger, Lengths, Spins, Cycles, N: tl.constexpr):
    pid = tl.program_id(0)
    i = 0
    total_spins = 0
    keep = 1
    while (keep == 1) & (i < N) & (total_spins < MAX_TOTAL_SPINS):
        got_lock = 0
        spins = 0
        while (got_lock == 0) & (spins < MAX_LOCK_SPINS):
            prev = tl.atomic_xchg(Lock, 1, sem="acq_rel", scope="gpu")
            if prev == 0:
                got_lock = 1
            else:
                spins += 1
                total_spins += 1
        if got_lock == 1:
            tid = tl.load(Cursor, volatile=True)
            valid = (tid >= 0) & (tid < N)
            if valid:
                tl.store(Cursor, tid + 1)
            else:
                keep = 0
            tl.atomic_xchg(Lock, 0, sem="acq_rel", scope="gpu")
            if valid:
                tl.store(Ledger + pid * N + i, tid)
                i += 1
        else:
            keep = 0
    tl.store(Lengths + pid, i)
    tl.store(Spins + pid, total_spins)
    tl.store(Cycles + pid, 0)


# ---------------------------------------------------------------------------
# Toolchain discovery & IR capture/rewrite/compile
# ---------------------------------------------------------------------------

def locate_bishengir_bins():
    import triton.backends.ascend as ascend_pkg

    root = Path(ascend_pkg.__file__).resolve().parent / "bishengir"
    base = root / "bin"
    lib_dir = root / "lib"
    bishengir_compile = base / "bishengir-compile"
    bishengir_opt = base / "bishengir-opt"
    hivmc = base / "hivmc-a5"
    aiv_bc = lib_dir / "meta_op.aiv.c310.O2.bc"
    if not aiv_bc.exists():
        aiv_bc = lib_dir / "meta_op.aiv.c310.bc"
    if not bishengir_compile.exists():
        raise FileNotFoundError(f"bishengir-compile not found at {bishengir_compile}")
    if not bishengir_opt.exists():
        raise FileNotFoundError(f"bishengir-opt not found at {bishengir_opt}")
    if not hivmc.exists():
        raise FileNotFoundError(f"hivmc-a5 not found at {hivmc}")
    if not aiv_bc.exists():
        raise FileNotFoundError(f"meta_op.aiv.c310 bitcode not found under {lib_dir}")
    return bishengir_compile, bishengir_opt, hivmc, aiv_bc


def get_probe_spec(probe_name: str, n: int, grid_size: int):
    if probe_name == "ir_atom_add":
        return (
            kernel_ir_atom_add,
            {"Cursor": "*i32", "Ledger": "*i32", "Lengths": "*i32", "Cycles": "*i64", "N": "constexpr"},
            {"N": n},
        )
    if probe_name == "ir_atom_add_dualdie":
        half_grid = max(1, grid_size // 2)
        return (
            kernel_ir_atom_add_dualdie,
            {
                "Cursor": "*i32", "Ledger": "*i32", "Lengths": "*i32", "Cycles": "*i64",
                "N": "constexpr", "HALF_GRID": "constexpr",
            },
            {"N": n, "HALF_GRID": half_grid},
        )
    if probe_name == "ir_atom_cas":
        return (
            kernel_ir_atom_cas,
            {
                "Cursor": "*i32", "Ledger": "*i32", "Lengths": "*i32",
                "Spins": "*i32", "Cycles": "*i64", "N": "constexpr",
            },
            {"N": n},
        )
    if probe_name == "ir_spinlock_xchg":
        return (
            kernel_ir_spinlock_xchg,
            {
                "Lock": "*i32", "Cursor": "*i32", "Ledger": "*i32", "Lengths": "*i32",
                "Spins": "*i32", "Cycles": "*i64", "N": "constexpr",
            },
            {"N": n},
        )
    raise ValueError(f"Unknown Layer 1 probe: {probe_name}")


def generate_baseline_regbase_mlir(probe_name: str, arch: str, n: int, grid_size: int, workdir: Path):
    """Compile Triton stub through TTIR -> bishengir-compile --pure-simt and extract the
    HIVM RegBase MLIR right after ConvertAscendDPXToHIVMRegbaseIntrins.
    """
    from triton._C.libtriton import ir, ascend as ascend_ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.ascend.compiler import AscendBackend, make_ttir, _serialize_module
    from triton.compiler.compiler import ASTSource

    fn, sig, consts = get_probe_spec(probe_name, n, grid_size)
    target = GPUTarget("npu", arch, 0)
    backend = AscendBackend(target)
    src = ASTSource(fn=fn, signature=sig, constexprs=consts)
    opts = backend.parse_options({
        "compile_mode": "simt_only",
        "num_warps": 1,
        "debug": False,
    })

    ctx = ir.context()
    ir.load_dialects(ctx)
    ascend_ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = src.make_ir(
        target, opts, backend.get_codegen_implementation(opts), backend.get_module_map(), ctx
    )
    meta = {"target": target, **opts.__dict__}
    mod = make_ttir(mod, meta, opts)
    ttir = _serialize_module(mod, opts)

    ttir_path = workdir / f"{probe_name}.ttir.mlir"
    ttir_path.write_text(ttir)
    bishengir_compile, _, _, _ = locate_bishengir_bins()

    out_prefix = workdir / f"{probe_name}_orig"
    cmd = [
        str(bishengir_compile),
        str(ttir_path),
        f"--target={arch}",
        "--enable-hivm-compile=false",
        "--enable-triton-ir-compile",
        "--pure-simt",
        "--num-warps=1",
        "--threads-per-warp=32",
        "--mlir-print-ir-after=convert-ascend-dpx-to-hivmregbaseintrins",
        "-o",
        str(out_prefix),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(
            f"bishengir-compile failed for {probe_name} (rc={proc.returncode}):\n"
            f"STDERR:\n{proc.stderr[-2500:]}"
        )

    marker = "// -----// IR Dump After ConvertAscendDPXToHIVMRegbaseIntrins"
    idx = proc.stderr.find(marker)
    if idx == -1:
        raise RuntimeError(
            f"Could not find RegBase IR dump marker in stderr for {probe_name}.\n"
            f"STDERR head:\n{proc.stderr[:1200]}"
        )
    after_marker = proc.stderr[idx:]
    mod_idx = after_marker.find("module ")
    if mod_idx == -1:
        raise RuntimeError(f"Could not locate `module ` in IR dump for {probe_name}")
    ir_tail = after_marker[mod_idx:]

    # Extract complete top-level `module ... { ... }` block cleanly:
    # Note `module attributes { ... } { ... }` has an attributes `{...}` before the body `{...}`,
    # so find the top-level closing `}` at column 0.
    ir_lines = ir_tail.splitlines()
    end_line = None
    for idx_l, ln in enumerate(ir_lines):
        if idx_l > 0 and ln == "}":
            end_line = idx_l
            break
    if end_line is None:
        raise RuntimeError(f"Could not locate top-level module closing `}}` for {probe_name}")

    mlir_text = "\n".join(ir_lines[: end_line + 1]) + "\n"
    before_path = workdir / f"{probe_name}.before.mlir"
    before_path.write_text(mlir_text)
    return mlir_text, before_path


def rewrite_regbase_mlir_single_thread(
    mlir_text: str,
    probe_name: str,
    add_clock: bool = True,
):
    """Patch the captured HIVM RegBase MLIR so that:
      1. Only `thread_id_x == 0` executes the `*_vf_simt` body (all other warp lanes return
         immediately at function entry).
      2. All `hivm_regbaseintrins.sync_threads` inside `*_vf_simt` are removed (unsafe when
         other lanes exited early, and unnecessary for 1 active lane).
      3. For `ir_spinlock_xchg`, insert a store-to-store/global memory barrier before lock
         release (`llvm.hivm.atom.EXCH.G.s32` writing 0) and after lock acquire so the
         critical section `Cursor` read/write is strictly ordered across AI Cores.
      4. Optionally instrument `clock64` around the entire loop body in `*_vf_simt` and store
         elapsed cycles into the `Cycles[pid]` pointer (last non-pid/non-smem GM pointer arg).
    """
    # Locate the `_vf_simt` function header.
    vf_pat = re.compile(
        r"(llvm\.func\s+@\w+_vf_simt\(([^)]*)\)\s+attributes\s+\{[^}]*\}\s*\{\n)",
        re.MULTILINE,
    )
    m = vf_pat.search(mlir_text)
    if not m:
        raise RuntimeError(f"Could not find *_vf_simt function in MLIR for {probe_name}")

    header_end = m.end()
    params_str = m.group(2)

    # Identify Cycles pointer arg and pid (i64) arg in `_vf_simt` signature.
    # For our stubs:
    #   ir_atom_add / dualdie: (%arg0: Cursor, %arg1: Ledger, %arg2: Lengths, %arg3: Cycles, %arg4: pid_i64, %arg5: smem)
    #   ir_atom_cas:           (%arg0: Cursor, %arg1: Ledger, %arg2: Lengths, %arg3: Spins, %arg4: Cycles, %arg5: pid_i64, %arg6: smem)
    #   ir_spinlock_xchg:      (%arg0: Lock, %arg1: Cursor, %arg2: Ledger, %arg3: Lengths, %arg4: Spins, %arg5: Cycles, %arg6: pid_i64, %arg7: smem)
    param_tokens = [tok.strip() for tok in params_str.split(",") if tok.strip()]
    gm_ptr_args = []
    pid_i64_arg = None
    for tok in param_tokens:
        name = tok.split(":")[0].strip()
        ty = tok.split(":", 1)[1].strip()
        if ty.startswith("!llvm.ptr<1>"):
            gm_ptr_args.append(name)
        elif ty.startswith("i64") and pid_i64_arg is None:
            pid_i64_arg = name
    cycles_ptr_arg = gm_ptr_args[-1] if gm_ptr_args else None

    # Split prefix, vf_simt body, and suffix.
    body_start = header_end
    depth = 1
    body_end = None
    for pos in range(body_start, len(mlir_text)):
        ch = mlir_text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                body_end = pos
                break
    if body_end is None:
        raise RuntimeError(f"Could not locate end of *_vf_simt body for {probe_name}")

    prefix = mlir_text[:body_start]
    body = mlir_text[body_start:body_end]
    suffix = mlir_text[body_end:]

    # 1. Remove `hivm_regbaseintrins.sync_threads` inside `_vf_simt`.
    sync_removed = len(re.findall(r"^\s*hivm_regbaseintrins\.sync_threads\s*$", body, re.MULTILINE))
    body = re.sub(r"^\s*hivm_regbaseintrins\.sync_threads\s*\n?", "", body, flags=re.MULTILINE)

    # 2. For spinlock, add device-scope acquire/release fences around EXCH calls and make
    #    critical-section Cursor store volatile so updates bypass stale per-core cache.
    barriers_inserted = 0
    if probe_name == "ir_spinlock_xchg":
        body = re.sub(
            r"llvm\.store\s+(%\S+),\s*(%arg1)\s*:",
            r"llvm.store volatile \1, \2 :",
            body,
        )
        exch_pat = re.compile(
            r'^(\s*)(%\S+\s*=\s*llvm\.call_intrinsic\s+"llvm\.hivm\.atom\.EXCH\.G\.s32".*)$',
            re.MULTILINE,
        )
        exch_matches = list(exch_pat.finditer(body))
        if len(exch_matches) >= 2:
            for idx_m in range(len(exch_matches) - 1, -1, -1):
                em = exch_matches[idx_m]
                indent = em.group(1)
                stmt = em.group(2)
                if idx_m == len(exch_matches) - 1:
                    repl = f"{indent}hivm_regbaseintrins.thread_fence_block\n{indent}{stmt}"
                else:
                    repl = f"{indent}{stmt}\n{indent}hivm_regbaseintrins.thread_fence_block"
                body = body[: em.start()] + repl + body[em.end() :]
                barriers_inserted += 1

    # 3. Insert entry guard `if (thread_id_x != 0) return;` + optional clock64 timing.
    # Wrap entry block by inserting guard before original first instruction and branching to ^bb_t0.
    guard_lines = [
        "    %g_tid = hivm_regbaseintrins.thread_id_x",
        "    %g_zero = llvm.mlir.constant(0 : i32) : i32",
        "    %g_is_t0 = llvm.icmp \"eq\" %g_tid, %g_zero : i32",
        "    llvm.cond_br %g_is_t0, ^bb_t0_entry, ^bb_t0_exit",
        "  ^bb_t0_exit:",
        "    llvm.return",
        "  ^bb_t0_entry:",
    ]
    if add_clock and cycles_ptr_arg and pid_i64_arg:
        guard_lines.append("    %g_clk_start = hivm_regbaseintrins.clock64")

    # Replace the final `llvm.return` in the original body (not our ^bb_t0_exit return) with clock64 store + return.
    if add_clock and cycles_ptr_arg and pid_i64_arg:
        ret_matches = list(re.finditer(r"^(\s*)llvm\.return\s*$", body, re.MULTILINE))
        if not ret_matches:
            raise RuntimeError(f"No llvm.return found in *_vf_simt body for {probe_name}")
        last_ret = ret_matches[-1]
        indent = last_ret.group(1)
        clk_epilogue = (
            f"{indent}%g_clk_end = hivm_regbaseintrins.clock64\n"
            f"{indent}%g_clk_diff = llvm.sub %g_clk_end, %g_clk_start : i64\n"
            f"{indent}%g_cyc_ptr = llvm.getelementptr {cycles_ptr_arg}[{pid_i64_arg}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i64\n"
            f"{indent}llvm.store %g_clk_diff, %g_cyc_ptr : i64, !llvm.ptr<1>\n"
            f"{indent}llvm.return"
        )
        body = body[: last_ret.start()] + clk_epilogue + body[last_ret.end() :]

    patched_body = "\n".join(guard_lines) + "\n" + body
    patched_mlir = prefix + patched_body + suffix
    meta = {
        "sync_threads_removed": sync_removed,
        "mem_barriers_inserted": barriers_inserted,
        "clock64_instrumented": bool(add_clock and cycles_ptr_arg and pid_i64_arg),
        "cycles_ptr_arg": cycles_ptr_arg,
        "pid_i64_arg": pid_i64_arg,
    }
    return patched_mlir, meta


def static_safety_gate(mlir_text: str, probe_name: str):
    """Mandatory anti-deadlock gate BEFORE compiling/running on silicon."""
    expected_atom = EXPECTED_INTRINSIC[probe_name]
    checks = {
        "zero_sync_block_lock": ("sync_block_lock" not in mlir_text),
        "zero_sync_threads": ("sync_threads" not in mlir_text),
        "has_thread0_entry_guard": ("^bb_t0_entry:" in mlir_text and "%g_is_t0" in mlir_text),
        "has_expected_hw_atomic": (expected_atom in mlir_text),
        "has_spin_bound_if_needed": (
            True
            if probe_name in ("ir_atom_add", "ir_atom_add_dualdie")
            else ("1024 : i32" in mlir_text or "8192 : i32" in mlir_text)
        ),
    }
    passed = all(checks.values())
    return passed, checks


def compile_patched_mlir_to_npubin(patched_mlir: str, probe_name: str, arch: str, workdir: Path):
    """Lower remaining SCF ops to LLVM CFG via `bishengir-opt`, then compile to `.npubin` via `hivmc-a5`."""
    after_path = workdir / f"{probe_name}.after.mlir"
    after_path.write_text(patched_mlir)
    _, bishengir_opt, hivmc, aiv_bc = locate_bishengir_bins()

    lowered_path = workdir / f"{probe_name}.lowered.mlir"
    opt_cmd = [
        str(bishengir_opt),
        str(after_path),
        "--convert-scf-to-cf",
        "--convert-cf-to-llvm",
        "--reconcile-unrealized-casts",
        "-o",
        str(lowered_path),
    ]
    opt_proc = subprocess.run(opt_cmd, capture_output=True, text=True, timeout=120)
    if opt_proc.returncode != 0 or not lowered_path.exists():
        raise RuntimeError(
            f"bishengir-opt failed for {probe_name} (rc={opt_proc.returncode}):\n"
            f"{opt_proc.stderr[-1500:]}"
        )

    out_prefix = workdir / f"{probe_name}_patched"
    cmd = [
        str(hivmc),
        str(lowered_path),
        f"--target={arch}",
        "--pure-simt",
        f"--link-aicore-bitcode={aiv_bc}",
        "-o",
        str(out_prefix),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    obj_path = Path(f"{out_prefix}.o")
    if proc.returncode != 0 or not obj_path.exists():
        cmd_retry = [
            str(hivmc),
            str(lowered_path),
            f"--target={arch}",
            f"--link-aicore-bitcode={aiv_bc}",
            "-o",
            str(out_prefix),
        ]
        proc2 = subprocess.run(cmd_retry, capture_output=True, text=True, timeout=180)
        if proc2.returncode != 0 or not obj_path.exists():
            raise RuntimeError(
                f"hivmc-a5 failed for {probe_name}.\n"
                f"Attempt1 ({cmd}): rc={proc.returncode}\n{proc.stderr[-1500:]}\n"
                f"Attempt2 ({cmd_retry}): rc={proc2.returncode}\n{proc2.stderr[-1500:]}"
            )
        used_cmd = cmd_retry
    else:
        used_cmd = cmd

    npubin_path = workdir / f"{probe_name}.npubin"
    npubin_path.write_bytes(obj_path.read_bytes())
    return npubin_path, after_path, used_cmd, obj_path.stat().st_size


# ---------------------------------------------------------------------------
# Strict npu-smi preflight (self-contained, identical safety policy to batch runner)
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
# Silicon execution & verification
# ---------------------------------------------------------------------------

def launch_patched_probe(probe_name: str, npubin_path: Path, grid_size: int, n: int):
    cursor_len = 64 if probe_name == "ir_atom_add_dualdie" else 1
    cursor = torch.zeros((cursor_len,), dtype=torch.int32, device=DEVICE)
    ledger = torch.full((grid_size, n), -1, dtype=torch.int32, device=DEVICE)
    lengths = torch.full((grid_size,), -1, dtype=torch.int32, device=DEVICE)
    cycles = torch.zeros((grid_size,), dtype=torch.int64, device=DEVICE)
    kwargs = {
        "compile_mode": "simt_only",
        "num_warps": 1,
        "ir_override": str(npubin_path),
    }

    if probe_name == "ir_atom_add":
        kernel_ir_atom_add[(grid_size,)](cursor, ledger, lengths, cycles, n, **kwargs)
        bufs = dict(cursor=cursor, ledger=ledger, lengths=lengths, cycles=cycles)
    elif probe_name == "ir_atom_add_dualdie":
        half_grid = max(1, grid_size // 2)
        kernel_ir_atom_add_dualdie[(grid_size,)](
            cursor, ledger, lengths, cycles, n, half_grid, **kwargs
        )
        bufs = dict(cursor=cursor, ledger=ledger, lengths=lengths, cycles=cycles)
    elif probe_name == "ir_atom_cas":
        spins = torch.full((grid_size,), -1, dtype=torch.int32, device=DEVICE)
        kernel_ir_atom_cas[(grid_size,)](cursor, ledger, lengths, spins, cycles, n, **kwargs)
        bufs = dict(cursor=cursor, ledger=ledger, lengths=lengths, spins=spins, cycles=cycles)
    elif probe_name == "ir_spinlock_xchg":
        lock = torch.zeros((1,), dtype=torch.int32, device=DEVICE)
        spins = torch.full((grid_size,), -1, dtype=torch.int32, device=DEVICE)
        kernel_ir_spinlock_xchg[(grid_size,)](
            lock, cursor, ledger, lengths, spins, cycles, n, **kwargs
        )
        bufs = dict(
            lock=lock, cursor=cursor, ledger=ledger, lengths=lengths, spins=spins, cycles=cycles
        )
    else:
        raise ValueError(f"Unknown probe {probe_name}")

    torch.npu.synchronize()
    return bufs


def evaluate_run(probe_name: str, bufs: dict, grid_size: int, n: int):
    rows = bufs["ledger"].cpu().tolist()
    used = bufs["lengths"].cpu().tolist()
    claimed_list = []
    for row, size in zip(rows, used):
        if 0 <= size <= n:
            claimed_list.extend(row[:size])
    claims = Counter(claimed_list)
    duplicates = {str(k): v for k, v in sorted(claims.items()) if v > 1}
    missing = [t for t in range(n) if claims[t] == 0]
    out_of_range = [t for t in claimed_list if t < 0 or t >= n]
    cursor_vals = bufs["cursor"].cpu().tolist()
    cycles_vals = bufs["cycles"].cpu().tolist()

    lengths_ok = all(0 <= s <= n for s in used)
    claims_ok = (claims == Counter(range(n)))
    if probe_name == "ir_atom_add":
        # With `while (keep == 1) & (i < N)`, a core stops without an extra fetch-add if i reaches N (e.g. grid=1).
        cursor_ok = (n <= cursor_vals[0] <= n + grid_size)
    elif probe_name == "ir_atom_add_dualdie":
        half_n = n // 2
        half_g = max(1, grid_size // 2)
        g_die1 = grid_size - half_g
        cursor_ok = (
            (half_n <= cursor_vals[0] <= half_n + half_g)
            and (half_n <= cursor_vals[32] <= half_n + g_die1)
        )
    else:
        cursor_ok = (cursor_vals[0] == n)

    active_cores = sum(1 for s in used if s > 0)
    # Approximate cycles per atomic op (for atom_add: each core does lengths[c]+1 atomic calls)
    per_op_cycles = []
    for c_idx, (cyc, cnt) in enumerate(zip(cycles_vals, used)):
        ops = (cnt + 1) if probe_name in ("ir_atom_add", "ir_atom_add_dualdie") else max(1, cnt)
        if cyc > 0 and ops > 0:
            per_op_cycles.append(cyc / ops)

    rec = {
        "grid": grid_size,
        "n": n,
        "status": "passed" if (lengths_ok and claims_ok and cursor_ok) else "incorrect",
        "lengths_ok": lengths_ok,
        "claims_ok": claims_ok,
        "cursor_ok": cursor_ok,
        "active_cores": active_cores,
        "min_core_tasks": min(used) if used else 0,
        "max_core_tasks": max(used) if used else 0,
        "lengths": used,
        "duplicate_task_count": len(duplicates),
        "missing_task_count": len(missing),
        "out_of_range_count": len(out_of_range),
        "final_cursor": [cursor_vals[0], cursor_vals[32]] if probe_name == "ir_atom_add_dualdie" else cursor_vals[0],
        "cycles_max": max(cycles_vals) if cycles_vals else 0,
        "cycles_median": sorted(cycles_vals)[len(cycles_vals) // 2] if cycles_vals else 0,
        "cycles_per_claim_median": (
            round(sorted(per_op_cycles)[len(per_op_cycles) // 2], 1) if per_op_cycles else None
        ),
    }
    if "spins" in bufs:
        sp = bufs["spins"].cpu().tolist()
        rec["spins_total"] = sum(sp)
        rec["spins_max"] = max(sp)
    if "lock" in bufs:
        rec["final_lock"] = int(bufs["lock"].cpu().item())
        if rec["final_lock"] != 0:
            rec["status"] = "incorrect"
    return rec


def run_compile_check(probes: list[str], arch: str, workdir: Path, add_clock: bool):
    out = {}
    for pname in probes:
        pdir = workdir / pname
        pdir.mkdir(parents=True, exist_ok=True)
        rec = {"probe": pname, "arch": arch}
        try:
            before_mlir, before_path = generate_baseline_regbase_mlir(pname, arch, n=256, grid_size=28, workdir=pdir)
            patched_mlir, rw_meta = rewrite_regbase_mlir_single_thread(before_mlir, pname, add_clock=add_clock)
            safe, checks = static_safety_gate(patched_mlir, pname)
            rec["rewrite"] = rw_meta
            rec["safety_gate_passed"] = safe
            rec["safety_checks"] = checks
            rec["before_mlir"] = str(before_path)
            if not safe:
                rec["status"] = "gate_rejected"
            else:
                npubin_path, after_path, used_cmd, size_bytes = compile_patched_mlir_to_npubin(
                    patched_mlir, pname, arch, pdir
                )
                rec["after_mlir"] = str(after_path)
                rec["npubin"] = str(npubin_path)
                rec["npubin_bytes"] = size_bytes
                rec["hivmc_cmd"] = used_cmd
                rec["status"] = "compiled_ok"
        except Exception as exc:
            rec["status"] = "compile_error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()
        out[pname] = rec
    return out


def run_silicon_progressive(
    probes: list[str],
    workdir: Path,
    add_clock: bool,
    stress_rounds: int,
    full_grid: int,
):
    target = triton.runtime.driver.active.get_current_target()
    arch = str(getattr(target, "arch", target))
    if not arch.startswith("Ascend950"):
        raise RuntimeError(f"Expected Ascend950* target, got {arch}")

    stages = [
        ("smoke_g1", 1, 8, 1),
        ("dual_g2", 2, 64, 1),
        ("full_n256", full_grid, 256, 1),
        ("full_n1024_stress", full_grid, 1024, stress_rounds),
    ]

    results = {}
    for pname in probes:
        pdir = workdir / pname
        pdir.mkdir(parents=True, exist_ok=True)
        prec = {"probe": pname, "arch": arch, "stages": {}}
        aborted = False
        for stage_name, g, n, rounds in stages:
            if aborted:
                prec["stages"][stage_name] = {"status": "skipped_prior_failure"}
                continue
            if pname == "ir_atom_add_dualdie" and g == 1:
                prec["stages"][stage_name] = {"status": "skipped_dualdie_needs_g>=2"}
                continue

            sdir = pdir / stage_name
            sdir.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_CACHE_DIR"] = str(sdir / "triton_cache")
            try:
                before_mlir, _ = generate_baseline_regbase_mlir(pname, arch, n=n, grid_size=g, workdir=sdir)
                patched_mlir, rw_meta = rewrite_regbase_mlir_single_thread(
                    before_mlir, pname, add_clock=add_clock
                )
                safe, checks = static_safety_gate(patched_mlir, pname)
                if not safe:
                    prec["stages"][stage_name] = {
                        "status": "gate_rejected",
                        "safety_checks": checks,
                    }
                    aborted = True
                    continue
                npubin_path, _, _, size_bytes = compile_patched_mlir_to_npubin(
                    patched_mlir, pname, arch, sdir
                )

                # Warmup launch (compiles wrapper + caches ir_override npubin)
                t0 = time.perf_counter()
                bufs = launch_patched_probe(pname, npubin_path, g, n)
                first_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                first_eval = evaluate_run(pname, bufs, g, n)

                # Stress rounds (steady-state timing & zero-race verification)
                round_times_us = []
                active_cores_hist = []
                cycles_per_claim_hist = []
                failures = 0
                if first_eval["status"] != "passed":
                    failures += 1

                if rounds > 1 and failures == 0:
                    for _ in range(rounds):
                        ts = time.perf_counter()
                        b = launch_patched_probe(pname, npubin_path, g, n)
                        dt_us = (time.perf_counter() - ts) * 1e6
                        ev = evaluate_run(pname, b, g, n)
                        round_times_us.append(round(dt_us, 2))
                        active_cores_hist.append(ev["active_cores"])
                        if ev["cycles_per_claim_median"] is not None:
                            cycles_per_claim_hist.append(ev["cycles_per_claim_median"])
                        if ev["status"] != "passed":
                            failures += 1
                            first_eval["stress_failure_sample"] = ev
                            break

                stage_rec = {
                    "npubin_bytes": size_bytes,
                    "rewrite": rw_meta,
                    "first_launch_ms": first_ms,
                    "first_eval": first_eval,
                    "rounds": rounds,
                    "failures": failures,
                    "status": "passed" if failures == 0 else "failed",
                }
                if round_times_us:
                    sorted_t = sorted(round_times_us)
                    stage_rec["steady_wall_us_p50"] = sorted_t[len(sorted_t) // 2]
                    stage_rec["steady_wall_us_min"] = sorted_t[0]
                    stage_rec["steady_active_cores_min"] = min(active_cores_hist)
                    stage_rec["steady_active_cores_max"] = max(active_cores_hist)
                    if cycles_per_claim_hist:
                        sc = sorted(cycles_per_claim_hist)
                        stage_rec["steady_cycles_per_claim_p50"] = sc[len(sc) // 2]
                        stage_rec["steady_ns_per_claim_at_1650mhz"] = round(
                            sc[len(sc) // 2] / 1.65, 1
                        )
                prec["stages"][stage_name] = stage_rec
                if failures > 0:
                    aborted = True
            except Exception as exc:
                prec["stages"][stage_name] = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                aborted = True
        results[pname] = prec
    return arch, results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=["compile-check", "run"], required=True)
    parser.add_argument("--probes", nargs="+", choices=ALL_LAYER1_PROBES, default=list(ALL_LAYER1_PROBES))
    parser.add_argument("--arch", default="Ascend950PR_9579", help="Target arch for --phase compile-check")
    parser.add_argument("--device", default="auto", help="Physical NPU ID or 'auto' for --phase run")
    parser.add_argument("--allow-alarm", action="store_true", help="Allow idle 0-process Alarm card")
    parser.add_argument("--grid", type=int, default=28, help="Full grid size (default: 28)")
    parser.add_argument("--stress-rounds", type=int, default=20, help="Stress rounds for N=1024 (default: 20)")
    parser.add_argument("--no-clock", action="store_true", help="Disable clock64 instrumentation")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "layer1_ir_atomics",
    )
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    add_clock = not args.no_clock

    if args.phase == "compile-check":
        res = run_compile_check(args.probes, args.arch, out_dir / "compile_work", add_clock=add_clock)
        payload = {
            "phase": "compile-check",
            "arch": args.arch,
            "triton_version": triton.__version__,
            "torch_version": torch.__version__,
            "torch_npu_version": torch_npu.__version__,
            "probes": res,
        }
        out_file = out_dir / "layer1_compile_check.json"
        out_file.write_text(json.dumps(payload, indent=2) + "\n")
        for pname, r in res.items():
            print(
                f"[compile-check] {pname:22s} status={r['status']} "
                f"gate={r.get('safety_gate_passed')} npubin_bytes={r.get('npubin_bytes')} "
                f"err={r.get('error')}"
            )
        print("Saved:", out_file)
        return 0 if all(r["status"] == "compiled_ok" for r in res.values()) else 1

    # --phase run: spawn isolated child after live npu-smi preflight so ASCEND_RT_VISIBLE_DEVICES
    # is set BEFORE torch_npu initializes the runtime.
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
            "--grid", str(args.grid),
            "--stress-rounds", str(args.stress_rounds),
            "--out-dir", str(out_dir),
            "--probes", *args.probes,
        ]
        if args.no_clock:
            cmd.append("--no-clock")
        print(
            f"[layer1] Launching progressive silicon run on physical NPU {card_id} "
            f"(health={card_info['health']}, temp={card_info['temperature']}C)",
            flush=True,
        )
        return subprocess.call(cmd, env=env)

    # Inside worker subprocess (device visibility already restricted)
    arch, res = run_silicon_progressive(
        probes=args.probes,
        workdir=out_dir / "run_work",
        add_clock=add_clock,
        stress_rounds=args.stress_rounds,
        full_grid=args.grid,
    )
    payload = {
        "phase": "run",
        "physical_card": int(os.environ["NPU_PREFLIGHT_DEVICE"]),
        "card_health": os.environ.get("NPU_PREFLIGHT_HEALTH", "unknown"),
        "target": arch,
        "triton_version": triton.__version__,
        "torch_version": torch.__version__,
        "torch_npu_version": torch_npu.__version__,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "probes": res,
    }
    out_file = out_dir / "layer1_silicon_summary.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== Layer 1 Low-Level IR Hardware Atomics Silicon Summary ===")
    for pname, prec in res.items():
        print(f"\nProbe: {pname} ({arch})")
        for sname, srec in prec["stages"].items():
            fe = srec.get("first_eval", {})
            if not fe:
                print(f"  {sname:18s} status={srec.get('status')} err={srec.get('error')}")
                continue
            print(
                f"  {sname:18s} status={srec['status']:7s} "
                f"active_cores={fe.get('active_cores')}/{fe.get('grid')} "
                f"tasks=[{fe.get('min_core_tasks')}..{fe.get('max_core_tasks')}] "
                f"dup={fe.get('duplicate_task_count')} miss={fe.get('missing_task_count')} "
                f"spins={fe.get('spins_total', 0)} "
                f"cyc/claim={srec.get('steady_cycles_per_claim_p50', fe.get('cycles_per_claim_median'))} "
                f"ns@1650={srec.get('steady_ns_per_claim_at_1650mhz')} "
                f"wall_p50_us={srec.get('steady_wall_us_p50')}"
            )
    print("\nSaved:", out_file)
    all_ok = all(
        all(
            srec.get("status") in ("passed", "skipped_dualdie_needs_g>=2")
            for srec in prec["stages"].values()
        )
        for prec in res.values()
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
