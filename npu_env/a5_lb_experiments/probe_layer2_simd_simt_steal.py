#!/usr/bin/env python3
"""Layer 2 low-level IR piercing: SIMD Vector Kernel + 1-warp SIMT HW Atomic Work-Stealing on A5.

Proves whether a full-speed RegBase SIMD AIV kernel (256B/cycle `vldsx1.v64f32` / `vexp.x` /
`vadd.s.x`) can invoke a minimal 1-warp (`thread_id_x == 0`) SIMT VF executing hardware
`llvm.hivm.atom.ADD.G.s32` to steal tasks dynamically across 28 AI Cores with ZERO
`sync_block_lock`, and quantifies:
  1. Exact per-tile SIMD<->SIMT VF switching + atomic claim overhead (uniform workload).
  2. Real speedup of lock-free SIMD work-stealing over static chunk/RR scheduling on a
     heavily skewed vector workload (simulating irregular FlexAttention tile costs).

Phases:
  --phase compile-check : CPU-only; compile stub -> patch LLVM+RegBase MLIR -> enforce static
                          0-sync_block_lock gate -> compile `.npubin` via `hivmc-a5`.
  --phase run           : Progressive silicon run (grid=1 -> grid=2 -> grid=28) verifying
                          exact fp32 output vs CPU reference, 0 dup / 0 miss, and benchmarking
                          dynamic SIMD+SIMT stealing vs static SIMD baselines.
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
# Triton kernels: SIMD steal stub + static SIMD baselines (identical vector math)
# ---------------------------------------------------------------------------

@triton.jit
def kernel_simd_steal_stub(
    Cursor,       # *i32: global atomic counter (live anchor arg)
    WorkLoads,    # *i32: [N] vector inner-iters per task
    X,            # *fp32: [N, BLOCK] input
    Out,          # *fp32: [N, BLOCK] output
    Ledger,       # *i32: [grid, N] claimed task IDs
    Lengths,      # *i32: [grid] tasks claimed per core
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    i = 0
    keep = 1
    while (keep == 1) & (i < N):
        # Anchor load on Cursor (keeps Cursor live in ABI); replaced in IR by 1-warp SIMT
        # `llvm.hivm.atom.ADD.G.s32(Cursor, 1, 0)` -> on-chip UB slot (offset 4096) -> Scalar load.
        tid = tl.load(Cursor, volatile=True)
        if (tid >= 0) & (tid < N):
            iters = tl.load(WorkLoads + tid)
            acc = tl.load(X + tid * BLOCK + offs)
            k = 0
            while k < iters:
                acc = tl.exp(acc * 0.01) + acc * 0.5
                k += 1
            tl.store(Out + tid * BLOCK + offs, acc)
            tl.store(Ledger + pid * N + i, tid)
            i += 1
        else:
            keep = 0
    tl.store(Lengths + pid, i)


@triton.jit
def kernel_native_mix_sample(Idx, X, Out, N: tl.constexpr):
    """Minimal Triton kernel with discrete indirect gather + vector exp to trigger native
    Ascend 950 `mix_simd_simt` lowering in triton-ascend 3.6.0.post2."""
    offs = tl.arange(0, N)
    idx = tl.load(Idx + offs)
    x = tl.load(X + idx)
    y = tl.exp(x) + 1.0
    tl.store(Out + offs, y)


@triton.jit
def kernel_simd_static_rr(
    WorkLoads, X, Out, N: tl.constexpr, BLOCK: tl.constexpr, GRID: tl.constexpr
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    tid = pid
    while tid < N:
        iters = tl.load(WorkLoads + tid)
        acc = tl.load(X + tid * BLOCK + offs)
        k = 0
        while k < iters:
            acc = tl.exp(acc * 0.01) + acc * 0.5
            k += 1
        tl.store(Out + tid * BLOCK + offs, acc)
        tid += GRID


@triton.jit
def kernel_simd_static_chunk(
    WorkLoads, X, Out, N: tl.constexpr, BLOCK: tl.constexpr, GRID: tl.constexpr
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    chunk = (N + GRID - 1) // GRID
    start = pid * chunk
    end = tl.minimum(start + chunk, N)
    tid = start
    while tid < end:
        iters = tl.load(WorkLoads + tid)
        acc = tl.load(X + tid * BLOCK + offs)
        k = 0
        while k < iters:
            acc = tl.exp(acc * 0.01) + acc * 0.5
            k += 1
        tl.store(Out + tid * BLOCK + offs, acc)
        tid += 1


# ---------------------------------------------------------------------------
# IR capture, SIMD+SIMT hybrid injection, static safety gate & hivmc-a5 build
# ---------------------------------------------------------------------------

def locate_bins():
    import triton.backends.ascend as ascend_pkg

    root = Path(ascend_pkg.__file__).resolve().parent / "bishengir"
    aiv_bc = root / "lib" / "meta_op.aiv.c310.O2.bc"
    if not aiv_bc.exists():
        aiv_bc = root / "lib" / "meta_op.aiv.c310.bc"
    return (
        root / "bin" / "bishengir-compile",
        root / "bin" / "bishengir-opt",
        root / "bin" / "hivmc-a5",
        aiv_bc,
    )


def capture_simd_llvm_mlir(arch: str, n: int, block: int, workdir: Path):
    """Compile kernel_simd_steal_stub through TTIR -> bcmlir -> bishengir-compile and
    capture the post-`convert-hivm-to-llvm` MLIR (clean 256B/cycle RegBase SIMD, 0 locks).
    """
    from triton._C.libtriton import ir, ascend as ascend_ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.ascend.compiler import (
        AscendBackend,
        make_ttir,
        ttir_to_linalg,
        linalg_to_bc_by_triton_mlir_opt,
        bc_to_linalg_by_bishengir_opt,
        _serialize_module,
    )
    from triton.compiler.compiler import ASTSource

    target = GPUTarget("npu", arch, 0)
    backend = AscendBackend(target)
    sig = {
        "Cursor": "*i32",
        "WorkLoads": "*i32",
        "X": "*fp32",
        "Out": "*fp32",
        "Ledger": "*i32",
        "Lengths": "*i32",
        "N": "constexpr",
        "BLOCK": "constexpr",
    }
    consts = {"N": n, "BLOCK": block}
    src = ASTSource(fn=kernel_simd_steal_stub, signature=sig, constexprs=consts)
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
    bcmlir_path = workdir / "stub.bcmlir"
    bcmlir_path.write_text(bcmlir)

    bishengir_compile, _, _, _ = locate_bins()
    out_prefix = workdir / "stub_orig"
    cmd = [
        str(bishengir_compile),
        str(bcmlir_path),
        f"--target={arch}",
        "--disable-ffts",
        "--enable-hfusion-compile=true",
        "--enable-triton-kernel-compile=true",
        "--enable-simd-simt-mix-compile",
        "--mlir-print-ir-after=convert-hivm-to-llvm",
        "-o",
        str(out_prefix),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"bishengir-compile failed (rc={proc.returncode}):\n{proc.stderr[-2000:]}")

    marker = "// -----// IR Dump After ConvertHIVMToLLVM"
    idx = proc.stderr.find(marker)
    if idx == -1:
        # Case-insensitive fallback
        m = re.search(r"// -----// IR Dump After [^\n]*HIVMToLLVM[^\n]*", proc.stderr)
        if not m:
            raise RuntimeError(f"ConvertHIVMToLLVM marker missing in stderr:\n{proc.stderr[:1200]}")
        idx = m.start()
    after_marker = proc.stderr[idx:]
    mod_idx = after_marker.find("module ")
    if mod_idx == -1:
        raise RuntimeError("Could not find `module ` in ConvertHIVMToLLVM dump")
    ir_lines = after_marker[mod_idx:].splitlines()
    end_line = None
    for i_l, ln in enumerate(ir_lines):
        if i_l > 0 and ln == "}":
            end_line = i_l
            break
    if end_line is None:
        raise RuntimeError("Could not locate top-level module closing `}`")
    mlir_text = "\n".join(ir_lines[: end_line + 1]) + "\n"
    before_path = workdir / "layer2.before.mlir"
    before_path.write_text(mlir_text)
    return mlir_text, before_path


def inject_simt_atomic_into_simd_mlir(mlir_text: str, channel: str = "ub"):
    """Inject a 1-warp (thread_id_x == 0) SIMT VF executing `llvm.hivm.atom.ADD.G.s32`
    into the RegBase SIMD kernel's `while` loop header.

    channel:
      - "ub": SIMT VF stores claimed tid into on-chip UB slot (!llvm.ptr<6> at offset 65536),
              SIMD Scalar waits PIPE_V->PIPE_S and reads tid directly from UB (zero GM traffic).
      - "gm": SIMT VF stores claimed tid into SlotBuf[pid] (!llvm.ptr<1>) via volatile store,
              SIMD Scalar waits PIPE_V->PIPE_S and reads tid from SlotBuf[pid].
    """
    # 1. Advertise exact A5 legal shared-mem dynamic UB size: 221184 (216 KiB),
    #    leaving 32 KiB (= MINIMAL_D_CACHE_SIZE) for SIMT DCache within 248 KiB UB.
    if "bishengir.shared-mem-dynamic-size" not in mlir_text:
        mlir_text = mlir_text.replace(
            "module attributes {",
            'module attributes {"bishengir.shared-mem-dynamic-size" = 221184 : i32, ',
            1,
        )

    # 2. Switch entry function attributes from SIMD to MIX (SIMD + SIMT hybrid on AIV).
    mlir_text = mlir_text.replace(
        "hivm.vf_mode = #hivm.vf_mode<SIMD>",
        "hivm.vf_mode = #hivm.vf_mode<MIX>",
    )
    mlir_text = mlir_text.replace(
        'parallel_mode = "simd"',
        'parallel_mode = "mix_simd_simt"',
    )

    # 3. Locate the anchor load inside `^bb2` of `@kernel_simd_steal_stub`:
    #    %174 = llvm.load %173 : !llvm.ptr<1> -> i32
    #    followed by `%175 = llvm.icmp "sge" %174, ...`
    fn_idx = mlir_text.find("llvm.func @kernel_simd_steal_stub(")
    if fn_idx == -1:
        raise RuntimeError("Could not find @kernel_simd_steal_stub in MLIR")

    fn_prefix = mlir_text[:fn_idx]
    fn_body = mlir_text[fn_idx:]

    anchor_pat = re.compile(
        r'^(\s*)(%\d+)\s*=\s*llvm\.load\s+(%\d+)\s*:\s*!llvm\.ptr<1>\s*->\s*i32\s*\n'
        r'(\s*%\d+\s*=\s*llvm\.icmp\s+"sge"\s+\2,)',
        re.MULTILINE,
    )
    m = anchor_pat.search(fn_body)
    if not m:
        raise RuntimeError("Could not locate anchor `SlotBuf[pid]` load followed by `icmp sge`")

    indent = m.group(1)
    tid_ssa = m.group(2)
    cursor_gm_ptr = m.group(3)
    next_line = m.group(4)

    # Note: `cursor_gm_ptr` is the EXACT live GM pointer to `Cursor[0]` already extracted
    # from the kernel ABI by bishengir! And our SIMD kernel only uses UB [0..~2.2KB), so
    # UB offset 4096 (for 4B tid slot) and 8192 (for smem) sit safely inside the 64KB
    # shared UB region configured via `shared_mem_dynamic_size=65536`.
    if channel == "ub":
        vf_func = """  llvm.func @claim_one_vf_simt(%cursor: !llvm.ptr<1>, %ub_slot: !llvm.ptr<6>, %smem: !llvm.ptr<6> {hivm.shared_memory}) attributes {hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<32>, noinline = false, nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 32>} {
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
        injected_call = (
            f"{indent}%l2_t32 = llvm.mlir.constant(32 : i64) : i64\n"
            f"{indent}%l2_t1 = llvm.mlir.constant(1 : i64) : i64\n"
            f"{indent}%l2_ub_off = llvm.mlir.constant(4096 : i64) : i64\n"
            f"{indent}%l2_ub_slot = llvm.inttoptr %l2_ub_off : i64 to !llvm.ptr<6>\n"
            f"{indent}%l2_smem_off = llvm.mlir.constant(8192 : i64) : i64\n"
            f"{indent}%l2_smem = llvm.inttoptr %l2_smem_off {{hivm.shared_memory}} : i64 to !llvm.ptr<6>\n"
            f"{indent}hivm_regbaseintrins.intrins.launch_func @claim_one_vf_simt threads in (%l2_t32, %l2_t1, %l2_t1) args({cursor_gm_ptr}, %l2_ub_slot, %l2_smem) : !llvm.ptr<1>, !llvm.ptr<6>, !llvm.ptr<6>\n"
            f'{indent}"hivm.intr.hivm.SET.FLAG.IMM"() <{{event_id = 3 : i64, set_pipe = 1 : i64, wait_pipe = 0 : i64}}> : () -> ()\n'
            f'{indent}"hivm.intr.hivm.WAIT.FLAG.IMM"() <{{event_id = 3 : i64, set_pipe = 1 : i64, wait_pipe = 0 : i64}}> : () -> ()\n'
            f"{indent}{tid_ssa} = llvm.load %l2_ub_slot : !llvm.ptr<6> -> i32\n"
            f"{next_line}"
        )
    elif channel == "gm":
        # Store claimed tid into Cursor[32 + pid] (128B+ past Cursor[0]) and read back via volatile GM load.
        vf_func = """  llvm.func @claim_one_vf_simt(%cursor: !llvm.ptr<1>, %gm_slot: !llvm.ptr<1>, %smem: !llvm.ptr<6> {hivm.shared_memory}) attributes {hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<32>, noinline = false, nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 32>} {
    %t = hivm_regbaseintrins.thread_id_x
    %z = llvm.mlir.constant(0 : i32) : i32
    %is0 = llvm.icmp "eq" %t, %z : i32
    llvm.cond_br %is0, ^bb_do, ^bb_done
  ^bb_do:
    %one = llvm.mlir.constant(1 : i32) : i32
    %tid = llvm.call_intrinsic "llvm.hivm.atom.ADD.G.s32"(%cursor, %one, %z) : (!llvm.ptr<1>, i32, i32) -> i32
    llvm.store volatile %tid, %gm_slot : i32, !llvm.ptr<1>
    llvm.br ^bb_done
  ^bb_done:
    llvm.return
  }
"""
        injected_call = (
            f"{indent}%l2_t32 = llvm.mlir.constant(32 : i64) : i64\n"
            f"{indent}%l2_t1 = llvm.mlir.constant(1 : i64) : i64\n"
            f"{indent}%l2_bid = \"hivm.intr.hivm.GET.BLOCK.IDX\"() : () -> i64\n"
            f"{indent}%l2_c32 = llvm.mlir.constant(32 : i64) : i64\n"
            f"{indent}%l2_slot_idx = llvm.add %l2_bid, %l2_c32 : i64\n"
            f"{indent}%l2_gm_slot = llvm.getelementptr {cursor_gm_ptr}[%l2_slot_idx] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i32\n"
            f"{indent}%l2_smem_off = llvm.mlir.constant(8192 : i64) : i64\n"
            f"{indent}%l2_smem = llvm.inttoptr %l2_smem_off {{hivm.shared_memory}} : i64 to !llvm.ptr<6>\n"
            f"{indent}hivm_regbaseintrins.intrins.launch_func @claim_one_vf_simt threads in (%l2_t32, %l2_t1, %l2_t1) args({cursor_gm_ptr}, %l2_gm_slot, %l2_smem) : !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<6>\n"
            f'{indent}"hivm.intr.hivm.SET.FLAG.IMM"() <{{event_id = 3 : i64, set_pipe = 1 : i64, wait_pipe = 0 : i64}}> : () -> ()\n'
            f'{indent}"hivm.intr.hivm.WAIT.FLAG.IMM"() <{{event_id = 3 : i64, set_pipe = 1 : i64, wait_pipe = 0 : i64}}> : () -> ()\n'
            f"{indent}{tid_ssa} = llvm.load volatile %l2_gm_slot : !llvm.ptr<1> -> i32\n"
            f"{next_line}"
        )
    elif channel == "noop":
        # Control test: return unmodified SIMD MLIR (tests hivmc-a5 + ir_override ABI only)
        return mlir_text
    else:
        raise ValueError(f"Unknown channel {channel}")

    patched_body = fn_body[: m.start()] + injected_call + fn_body[m.end() :]
    patched_mlir = fn_prefix + vf_func + patched_body
    return patched_mlir


def static_safety_gate_layer2(mlir_text: str):
    checks = {
        "zero_sync_block_lock_op": ("hivm.hir.sync_block_lock" not in mlir_text and "SYNC.BLOCK.LOCK" not in mlir_text),
        "has_simd_256b_vexp": ("hivm_regbaseintrins.intr.hivm.vexp.x" in mlir_text),
        "has_simd_256b_vld": ("hivm_regbaseintrins.intr.hivm.vldsx1.v64f32" in mlir_text),
        "has_simt_hw_atom_add": ('"llvm.hivm.atom.ADD.G.s32"' in mlir_text),
        "has_simt_launch_func": ("hivm_regbaseintrins.intrins.launch_func @claim_one_vf_simt" in mlir_text),
        "has_thread0_guard": ('llvm.icmp "eq" %t, %z' in mlir_text),
    }
    return all(checks.values()), checks


def compile_hybrid_mlir_to_npubin(patched_mlir: str, arch: str, workdir: Path, tag: str):
    after_path = workdir / f"layer2_{tag}.after.mlir"
    after_path.write_text(patched_mlir)
    _, bishengir_opt, hivmc, aiv_bc = locate_bins()

    lowered_path = workdir / f"layer2_{tag}.lowered.mlir"
    opt_cmd = [
        str(bishengir_opt),
        str(after_path),
        "--reconcile-unrealized-casts",
        "-o",
        str(lowered_path),
    ]
    opt_proc = subprocess.run(opt_cmd, capture_output=True, text=True, timeout=120)
    src_for_hivmc = lowered_path if (opt_proc.returncode == 0 and lowered_path.exists()) else after_path

    out_prefix = workdir / f"layer2_{tag}"
    attempts = [
        [
            str(hivmc), str(src_for_hivmc),
            f"--target={arch}",
            "--enable-triton-kernel-compile",
            "--enable-simd-simt-mix-compile",
            f"--link-aicore-bitcode={aiv_bc}",
            "-o", str(out_prefix),
        ],
        [
            str(hivmc), str(src_for_hivmc),
            f"--target={arch}",
            "--enable-triton-kernel-compile",
            f"--link-aicore-bitcode={aiv_bc}",
            "-o", str(out_prefix),
        ],
    ]
    errors = []
    for cmd in attempts:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        obj_path = Path(f"{out_prefix}.o")
        if proc.returncode == 0 and obj_path.exists():
            npubin_path = workdir / f"layer2_{tag}.npubin"
            npubin_path.write_bytes(obj_path.read_bytes())
            return npubin_path, after_path, cmd, obj_path.stat().st_size
        errors.append(f"cmd={cmd}\nrc={proc.returncode}\n{proc.stderr[-1500:]}")
    raise RuntimeError("hivmc-a5 failed for Layer 2 hybrid MLIR:\n" + "\n---\n".join(errors))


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
# Reference math & silicon verification
# ---------------------------------------------------------------------------

def cpu_reference(x_cpu: torch.Tensor, workloads_cpu: torch.Tensor):
    out = x_cpu.clone()
    for t in range(x_cpu.shape[0]):
        acc = out[t]
        for _ in range(int(workloads_cpu[t].item())):
            acc = torch.exp(acc * 0.01) + acc * 0.5
        out[t] = acc
    return out


def make_workloads(n: int, mode: str, heavy_iters: int = 4000):
    if mode == "uniform_light":
        return torch.full((n,), 16, dtype=torch.int32)
    if mode == "uniform_attn_scale":
        return torch.full((n,), max(16, heavy_iters // 10), dtype=torch.int32)
    if mode == "skewed_cluster":
        # Heavy tasks (~40-60us each at heavy_iters=4000) clustered in first 15% of task IDs
        w = torch.full((n,), 20, dtype=torch.int32)
        heavy = max(1, int(n * 0.15))
        w[:heavy] = heavy_iters
        return w
    if mode == "skewed_stride28":
        # Heavy tasks fall on task_id % 28 < 4 (catastrophic for static RR!)
        w = torch.full((n,), 20, dtype=torch.int32)
        for t in range(n):
            if (t % 28) < 4:
                w[t] = heavy_iters
        return w
    raise ValueError(mode)


def launch_hybrid_kernel(npubin_path: Path, g: int, cursor, w_dev, x_dev, out_dev, ledger, lengths, n: int, block: int):
    """Launch `kernel_simd_steal_stub` via standard Triton JITFunction (guaranteed exact ABI)
    with `ir_override=npubin_path`, wrapping `driver.active.launcher_cls` so `metadata.parallel_mode`
    is guaranteed to be `'mix_simd_simt'` (causing `driver.py` to emit `cann_get_launch_kernel_cfg(221184)`).
    """
    from triton.runtime import driver

    orig_launcher_cls = driver.active.launcher_cls

    class _MixSimdSimtLauncher(orig_launcher_cls):
        def __init__(self, src, metadata):
            if hasattr(metadata, "_replace"):
                metadata = metadata._replace(
                    parallel_mode="mix_simd_simt", shared_mem_dynamic_size=221184
                )
            elif hasattr(metadata, "_data") and isinstance(metadata._data, dict):
                metadata._data["parallel_mode"] = "mix_simd_simt"
                metadata._data["shared_mem_dynamic_size"] = 221184
            super().__init__(src, metadata)

    driver.active.launcher_cls = _MixSimdSimtLauncher
    try:
        kernel_simd_steal_stub[(g,)](
            cursor, w_dev, x_dev, out_dev, ledger, lengths, n, block,
            compile_mode="simd_simt_template",
            shared_mem_dynamic_size=221184,
            ir_override=str(npubin_path),
        )
    finally:
        driver.active.launcher_cls = orig_launcher_cls


def run_silicon(channel: str, workdir: Path, full_grid: int, block: int, bench_iters: int):
    target = triton.runtime.driver.active.get_current_target()
    arch = str(getattr(target, "arch", target))
    if not arch.startswith("Ascend950"):
        raise RuntimeError(f"Expected Ascend950* target, got {arch}")

    report = {"arch": arch, "channel": channel, "block": block, "stages": {}}
    stages = [
        ("smoke_g1", 1, 8, "uniform_light", 1),
        ("dual_g2", 2, 32, "uniform_light", 1),
        ("full_uniform_light", full_grid, 256, "uniform_light", bench_iters),
        ("full_uniform_attn", full_grid, 256, "uniform_attn_scale", bench_iters),
        ("full_skewed_cluster", full_grid, 256, "skewed_cluster", bench_iters),
        ("full_skewed_stride28", full_grid, 256, "skewed_stride28", bench_iters),
    ]

    compiled_cache = {}
    for sname, g, n, wmode, iters in stages:
        sdir = workdir / f"n{n}_{channel}"
        sdir.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(sdir / "triton_cache")
        if n not in compiled_cache:
            before_mlir, _ = capture_simd_llvm_mlir(arch, n=n, block=block, workdir=sdir)
            patched_mlir = inject_simt_atomic_into_simd_mlir(before_mlir, channel=channel)
            if channel != "noop":
                safe, checks = static_safety_gate_layer2(patched_mlir)
                if not safe:
                    report["stages"][sname] = {"status": "gate_rejected", "checks": checks}
                    break
            else:
                checks = {"noop_control": True}
            npubin_path, _, _, nbytes = compile_hybrid_mlir_to_npubin(
                patched_mlir, arch, sdir, tag=f"{channel}_n{n}"
            )
            compiled_cache[n] = (npubin_path, nbytes, checks)
        npubin_path, nbytes, checks = compiled_cache[n]

        torch.manual_seed(42)
        x_cpu = (torch.randn((n, block), dtype=torch.float32) * 0.5).contiguous()
        w_cpu = make_workloads(n, wmode)
        ref = cpu_reference(x_cpu, w_cpu)

        x_dev = x_cpu.to(DEVICE)
        w_dev = w_cpu.to(DEVICE)
        cursor = torch.zeros((128,), dtype=torch.int32, device=DEVICE)
        out_dev = torch.full((n, block), float("nan"), dtype=torch.float32, device=DEVICE)
        ledger = torch.full((g, n), -1, dtype=torch.int32, device=DEVICE)
        lengths = torch.full((g,), -1, dtype=torch.int32, device=DEVICE)

        # Warmup + correctness check
        launch_hybrid_kernel(npubin_path, g, cursor, w_dev, x_dev, out_dev, ledger, lengths, n, block)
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
        max_err = float((out_cpu - ref).abs().max().item()) if torch.isfinite(out_cpu).all() else float("inf")
        correct = (claims == Counter(range(n))) and (max_err < 1e-4)

        srec = {
            "grid": g,
            "n": n,
            "workload": wmode,
            "npubin_bytes": nbytes,
            "status": "passed" if correct else "incorrect",
            "active_cores": sum(1 for s in used if s > 0),
            "min_core_tasks": min(used),
            "max_core_tasks": max(used),
            "lengths": used,
            "dup": dup,
            "miss": miss,
            "final_cursor": int(cursor[0].cpu().item()),
            "max_abs_err": max_err,
        }

        if not correct:
            report["stages"][sname] = srec
            break

        # Benchmark vs static SIMD RR and static SIMD chunk when iters > 1 using device NPU Events
        if iters > 1:
            def _bench_npu_event(fn_run, pre_fn=None):
                times_us = []
                for _ in range(iters):
                    if pre_fn is not None:
                        pre_fn()
                    ev0 = torch.npu.Event(enable_timing=True)
                    ev1 = torch.npu.Event(enable_timing=True)
                    ev0.record()
                    fn_run()
                    ev1.record()
                    torch.npu.synchronize()
                    times_us.append(ev0.elapsed_time(ev1) * 1000.0)
                return round(sorted(times_us)[len(times_us) // 2], 2)

            # 1) Dynamic SIMD+SIMT stealing (already compiled & cached after warmup)
            dyn_p50 = _bench_npu_event(
                lambda: launch_hybrid_kernel(
                    npubin_path, g, cursor, w_dev, x_dev, out_dev, ledger, lengths, n, block
                ),
                pre_fn=lambda: cursor.zero_(),
            )

            # 2) Static RR SIMD baseline (warmup + bench)
            out_rr = torch.empty_like(out_dev)
            kernel_simd_static_rr[(g,)](w_dev, x_dev, out_rr, n, block, g)
            torch.npu.synchronize()
            rr_err = float((out_rr.cpu() - ref).abs().max().item())
            rr_p50 = _bench_npu_event(
                lambda: kernel_simd_static_rr[(g,)](w_dev, x_dev, out_rr, n, block, g)
            )

            # 3) Static Chunk SIMD baseline (warmup + bench)
            out_ck = torch.empty_like(out_dev)
            kernel_simd_static_chunk[(g,)](w_dev, x_dev, out_ck, n, block, g)
            torch.npu.synchronize()
            ck_err = float((out_ck.cpu() - ref).abs().max().item())
            ck_p50 = _bench_npu_event(
                lambda: kernel_simd_static_chunk[(g,)](w_dev, x_dev, out_ck, n, block, g)
            )

            srec.update({
                "bench_iters": iters,
                "dyn_simd_simt_p50_us": dyn_p50,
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
    parser.add_argument("--phase", choices=["compile-check", "run", "diff-abi", "inspect-native-mix"], required=True)
    parser.add_argument("--channel", choices=["ub", "gm", "noop"], default="ub")
    parser.add_argument("--arch", default="Ascend950PR_9579")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-alarm", action="store_true")
    parser.add_argument("--grid", type=int, default=28)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--bench-iters", type=int, default=15)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "layer2_simd_simt",
    )
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "inspect-native-mix":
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

        mdir = out_dir / "native_mix"
        mdir.mkdir(parents=True, exist_ok=True)
        target = GPUTarget("npu", args.arch, 0)
        backend = AscendBackend(target)
        src = ASTSource(
            fn=kernel_native_mix_sample,
            signature={"Idx": "*i32", "X": "*fp32", "Out": "*fp32", "N": "constexpr"},
            constexprs={"N": 256},
        )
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
        bc_path = mdir / "native_mix.bcmlir"
        bc_path.write_text(bcmlir)
        print("metadata parallel_mode:", meta.get("parallel_mode"), "mix_mode:", meta.get("mix_mode"))

        bishengir_compile, _, _, _ = locate_bins()
        p = subprocess.run(
            [
                str(bishengir_compile), str(bc_path), f"--target={args.arch}",
                "--enable-hfusion-compile=true", "--enable-triton-kernel-compile=true",
                "--enable-simd-simt-mix-compile",
                "--mlir-print-ir-after=triton-globalkernelargs-to-llvm",
                "-o", str(mdir / "native_mix"),
            ],
            capture_output=True, text=True, timeout=180,
        )
        print("bishengir-compile rc:", p.returncode)
        (mdir / "native_mix.llvm.mlir").write_text(p.stderr)
        print(p.stderr[:12000])
        return 0

    if args.phase == "diff-abi":
        ddir = out_dir / "diff_abi"
        ddir.mkdir(parents=True, exist_ok=True)
        before_mlir, before_path = capture_simd_llvm_mlir(args.arch, n=8, block=args.block, workdir=ddir)
        bcmlir_path = ddir / "stub.bcmlir"
        bishengir_compile, _, hivmc, aiv_bc = locate_bins()

        # 1) Dump ALL pass names & entry func signatures from bishengir-compile (working stub_orig.o)
        p1 = subprocess.run(
            [
                str(bishengir_compile), str(bcmlir_path), f"--target={args.arch}",
                "--enable-hfusion-compile=true", "--enable-triton-kernel-compile=true",
                "--mlir-print-ir-after-all", "-o", str(ddir / "orig_all"),
            ],
            capture_output=True, text=True, timeout=180,
        )
        print("=== bishengir-compile passes around/after ConvertHIVMToLLVM ===")
        seen_hivm = False
        cur_pass = ""
        for ln in p1.stderr.splitlines():
            if ln.startswith("// -----// IR Dump After"):
                cur_pass = ln
                if "HIVMToLLVM" in ln or "hivm-to-llvm" in ln:
                    seen_hivm = True
                if seen_hivm:
                    print("PASS:", cur_pass)
            elif seen_hivm and ("llvm.func @kernel_simd_steal_stub(" in ln or "func.func @kernel_simd_steal_stub(" in ln):
                nargs = ln.count("%arg")
                print(f"  SIG (nargs={nargs}): {ln[:220]}...")

        # 2) Dump ALL pass names & entry func signatures from hivmc-a5 on before_path (with --enable-triton-kernel-compile)
        p2 = subprocess.run(
            [
                str(hivmc), str(before_path), f"--target={args.arch}",
                "--enable-triton-kernel-compile", f"--link-aicore-bitcode={aiv_bc}",
                "--mlir-print-ir-after-all", "-o", str(ddir / "hivmc_all"),
            ],
            capture_output=True, text=True, timeout=180,
        )
        print("\n=== hivmc-a5 passes on before.mlir ===")
        for ln in p2.stderr.splitlines():
            if ln.startswith("// -----// IR Dump After"):
                print("PASS:", ln)
            elif "llvm.func @kernel_simd_steal_stub(" in ln:
                nargs = ln.count("%arg")
                print(f"  SIG (nargs={nargs}): {ln[:220]}...")
        return 0

    if args.phase == "compile-check":
        res = {}
        for ch in ("ub", "gm"):
            cdir = out_dir / f"compile_{ch}"
            cdir.mkdir(parents=True, exist_ok=True)
            rec = {"channel": ch, "arch": args.arch}
            try:
                before_mlir, before_path = capture_simd_llvm_mlir(args.arch, n=256, block=args.block, workdir=cdir)
                patched_mlir = inject_simt_atomic_into_simd_mlir(before_mlir, channel=ch)
                safe, checks = static_safety_gate_layer2(patched_mlir)
                rec["safety_gate_passed"] = safe
                rec["safety_checks"] = checks
                rec["before_mlir"] = str(before_path)
                if not safe:
                    rec["status"] = "gate_rejected"
                else:
                    npubin_path, after_path, cmd, nbytes = compile_hybrid_mlir_to_npubin(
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
                f"[layer2 compile-check] channel={ch:2s} status={rec['status']} "
                f"gate={rec.get('safety_gate_passed')} bytes={rec.get('npubin_bytes')} err={rec.get('error')}"
            )
        out_file = out_dir / "layer2_compile_check.json"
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
            "--block", str(args.block),
            "--bench-iters", str(args.bench_iters),
            "--out-dir", str(out_dir),
        ]
        print(
            f"[layer2] Launching SIMD+SIMT hybrid work-stealing on physical NPU {card_id} "
            f"(health={card_info['health']}, temp={card_info['temperature']}C, channel={args.channel})",
            flush=True,
        )
        return subprocess.call(cmd, env=env)

    report = run_silicon(
        channel=args.channel,
        workdir=out_dir / "run_work",
        full_grid=args.grid,
        block=args.block,
        bench_iters=args.bench_iters,
    )
    report["physical_card"] = int(os.environ["NPU_PREFLIGHT_DEVICE"])
    report["card_health"] = os.environ.get("NPU_PREFLIGHT_HEALTH", "unknown")
    report["triton_version"] = triton.__version__
    report["torch_version"] = torch.__version__
    report["torch_npu_version"] = torch_npu.__version__
    report["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")

    out_file = out_dir / f"layer2_silicon_{args.channel}.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== Layer 2 SIMD (256B/cycle) + SIMT HW Atomic Work-Stealing Summary ({args.channel}) ===")
    for sname, srec in report["stages"].items():
        base = (
            f"  {sname:22s} status={srec['status']:9s} "
            f"active={srec.get('active_cores')}/{srec.get('grid')} "
            f"tasks=[{srec.get('min_core_tasks')}..{srec.get('max_core_tasks')}] "
            f"dup={srec.get('dup')} miss={srec.get('miss')} max_err={srec.get('max_abs_err', 0):.2e}"
        )
        if "dyn_simd_simt_p50_us" in srec:
            base += (
                f" | dyn={srec['dyn_simd_simt_p50_us']}us "
                f"rr={srec['static_rr_p50_us']}us ({srec['speedup_vs_rr']}x) "
                f"chunk={srec['static_chunk_p50_us']}us ({srec['speedup_vs_chunk']}x)"
            )
        print(base)
    print("\nSaved:", out_file)
    return 0 if all(s["status"] == "passed" for s in report["stages"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
