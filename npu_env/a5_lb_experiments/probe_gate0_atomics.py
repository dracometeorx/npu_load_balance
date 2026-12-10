"""Gate 0 atomic work-stealing probes for Ascend A5 (Ascend950PR_9579).

Two-phase execution enforced for deadlock safety:
  --phase ir  : compile & launch grid=(1,) on tiny N=4 into a clean per-probe
                TRITON_CACHE_DIR, then inspect .ttadapter (and .llir if present)
                for non-atomic lowering or ordered sync_block_lock in loops.
  --phase run : launch grid=(28,) on N=256 ONLY for explicitly listed --probes,
                verifying exact claims == Counter(range(N)), cursor, duplicates,
                missing tasks, spin counts, and CV tl.dot exactness.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


DEVICE = "npu:0"
CORES = 28
MAX_SPINS = tl.constexpr(1024)
MAX_TOTAL_SPINS = tl.constexpr(65536)

ALL_PROBES = ["smoke", "cas_vec", "cas_mix", "xchg_lock", "add_masked", "cas_simt", "cas_simt_only"]

IR_PATTERNS = {
    "memref.copy": re.compile(r"\bmemref\.copy\b"),
    "hivm.hir.store": re.compile(r"\bhivm\.hir\.store\b"),
    "linalg.generic": re.compile(r"\blinalg\.generic\b"),
    "sync_block_lock": re.compile(
        r"hivm\.hir\.sync_block_lock|\bsync_block_lock\b|\bSyncBlockLock\b"
    ),
    "SyncBlockLockArgIdx": re.compile(r"\bSyncBlockLockArgIdx\b"),
    "atomic_cas": re.compile(r"atomic_cas|AtomicCas|GenericAtomicRMW\s*=\s*\"cas\""),
    "atomic_xchg": re.compile(r"atomic_xchg|AtomicXchg"),
    "__builtin_indirect_atomic": re.compile(r"__builtin_indirect_atomic"),
    "atomic_add": re.compile(r"atomic_add|AtomicAdd|atomic_rmw|AtomicRMW|atomic\s*=\s*<add>"),
    "hfusion": re.compile(r"\bhfusion\."),
    "hivm.hir.atomic": re.compile(r"hivm\.hir\.atomic"),
    "scf.while": re.compile(r"\bscf\.while\b"),
    "scf.if": re.compile(r"\bscf\.if\b"),
}


@triton.jit
def kernel_smoke_add(X, Y, Out, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    tl.store(Out + offs, x + y)


@triton.jit
def kernel_cas_vec(Cursor, Ledger, Lengths, Spins, N: tl.constexpr):
    pid = tl.program_id(0)
    i = 0
    total_spins = 0
    keep_going = 1
    while (keep_going == 1) & (i < N) & (total_spins < MAX_TOTAL_SPINS):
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
            keep_going = 0
    tl.store(Lengths + pid, i)
    tl.store(Spins + pid, total_spins)


@triton.jit
def kernel_cas_mix(Cursor, Ledger, Lengths, Spins, A, B, C, N: tl.constexpr):
    pid = tl.program_id(0)
    i = 0
    total_spins = 0
    keep_going = 1
    while (keep_going == 1) & (i < N) & (total_spins < MAX_TOTAL_SPINS):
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
            x = tl.arange(0, 16)
            ix = x[:, None] * 16 + x[None, :]
            a = tl.load(A + tid * 256 + ix)
            b = tl.load(B + ix)
            tl.store(C + tid * 256 + ix, tl.dot(a, b))
            i += 1
        else:
            keep_going = 0
    tl.store(Lengths + pid, i)
    tl.store(Spins + pid, total_spins)


@triton.jit
def kernel_xchg_lock(Lock, Cursor, Ledger, Lengths, Spins, N: tl.constexpr):
    pid = tl.program_id(0)
    i = 0
    total_spins = 0
    keep_going = 1
    while (keep_going == 1) & (i < N) & (total_spins < MAX_TOTAL_SPINS):
        got_lock = 0
        spins = 0
        while (got_lock == 0) & (spins < MAX_SPINS):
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
                keep_going = 0
            tl.atomic_xchg(Lock, 0, sem="acq_rel", scope="gpu")
            if valid:
                tl.store(Ledger + pid * N + i, tid)
                i += 1
        else:
            keep_going = 0
    tl.store(Lengths + pid, i)
    tl.store(Spins + pid, total_spins)


@triton.jit
def kernel_add_masked(Cursor, Ledger, Lengths, limit, N: tl.constexpr):
    pid = tl.program_id(0)
    i = 0
    offs = tl.arange(0, 1)
    mask = offs < limit
    tid_vec = tl.atomic_add(Cursor + offs, 1, mask=mask, sem="acq_rel", scope="gpu")
    tid = tl.sum(tid_vec, axis=0)
    while (tid >= 0) & (tid < N) & (i < N):
        tl.store(Ledger + pid * N + i + offs, tid_vec, mask=mask)
        i += 1
        tid_vec = tl.atomic_add(Cursor + offs, 1, mask=mask, sem="acq_rel", scope="gpu")
        tid = tl.sum(tid_vec, axis=0)
    tl.store(Lengths + pid, i)


def tensor(shape, dtype=torch.int32):
    return torch.empty(shape, dtype=dtype, device=DEVICE)


def metadata_dict(kernel):
    if kernel is None:
        return {}
    meta = getattr(kernel, "metadata", None)
    if meta is None:
        return {}
    keys = (
        "name",
        "arch",
        "mix_mode",
        "parallel_mode",
        "compile_mode",
        "lock_num",
        "lock_init_val",
        "hash",
    )
    out = {}
    for k in keys:
        if hasattr(meta, k):
            out[k] = str(getattr(meta, k))
    return out


def launch_probe(probe_name, grid_size, n, debug=False):
    extra = {"debug": True} if debug else {}
    if probe_name == "smoke":
        smoke_n = 64
        x_cpu = torch.arange(smoke_n, dtype=torch.float32)
        y_cpu = torch.arange(smoke_n, dtype=torch.float32) * 2.0 + 1.0
        x = x_cpu.to(DEVICE)
        y = y_cpu.to(DEVICE)
        out = tensor((smoke_n,), torch.float32).zero_()
        kernel = kernel_smoke_add[(1,)](x, y, out, smoke_n, **extra)
        torch.npu.synchronize()
        return kernel, dict(out=out, expected=x_cpu + y_cpu)

    if probe_name in ("cas_vec", "cas_simt", "cas_simt_only"):
        cursor = tensor((1,)).zero_()
        ledger = tensor((grid_size, n)).fill_(-1)
        lengths = tensor((grid_size,)).fill_(-1)
        spins = tensor((grid_size,)).fill_(-1)
        kwargs = dict(extra)
        if probe_name == "cas_simt":
            kwargs["compile_mode"] = "unstructured_in_simt"
        elif probe_name == "cas_simt_only":
            kwargs["compile_mode"] = "simt_only"
        kernel = kernel_cas_vec[(grid_size,)](cursor, ledger, lengths, spins, n, **kwargs)
        torch.npu.synchronize()
        return kernel, dict(cursor=cursor, ledger=ledger, lengths=lengths, spins=spins)

    if probe_name == "cas_mix":
        cursor = tensor((1,)).zero_()
        ledger = tensor((grid_size, n)).fill_(-1)
        lengths = tensor((grid_size,)).fill_(-1)
        spins = tensor((grid_size,)).fill_(-1)
        src = (torch.arange(n * 256).reshape(n, 16, 16) % 193 - 96).half()
        src[:, 0, 0] = torch.arange(n)
        a = src.to(DEVICE)
        b = torch.eye(16, dtype=torch.float16).to(DEVICE)
        c = tensor((n, 16, 16), torch.float32).fill_(float("nan"))
        kernel = kernel_cas_mix[(grid_size,)](
            cursor, ledger, lengths, spins, a, b, c, n, **extra
        )
        torch.npu.synchronize()
        return kernel, dict(
            cursor=cursor, ledger=ledger, lengths=lengths, spins=spins, src=src, c=c
        )

    if probe_name == "xchg_lock":
        lock = tensor((1,)).zero_()
        cursor = tensor((1,)).zero_()
        ledger = tensor((grid_size, n)).fill_(-1)
        lengths = tensor((grid_size,)).fill_(-1)
        spins = tensor((grid_size,)).fill_(-1)
        kernel = kernel_xchg_lock[(grid_size,)](
            lock, cursor, ledger, lengths, spins, n, **extra
        )
        torch.npu.synchronize()
        return kernel, dict(
            lock=lock, cursor=cursor, ledger=ledger, lengths=lengths, spins=spins
        )

    if probe_name == "add_masked":
        cursor = tensor((1,)).zero_()
        ledger = tensor((grid_size, n)).fill_(-1)
        lengths = tensor((grid_size,)).fill_(-1)
        limit = 1
        kernel = kernel_add_masked[(grid_size,)](cursor, ledger, lengths, limit, n, **extra)
        torch.npu.synchronize()
        return kernel, dict(cursor=cursor, ledger=ledger, lengths=lengths)

    raise ValueError(f"Unknown probe {probe_name}")


def analyze_ir_text(text):
    lines = text.splitlines()
    counts = {name: 0 for name in IR_PATTERNS}
    matches = {name: [] for name in IR_PATTERNS}
    block_stack = []  # list of (depth, tag)
    brace_depth = 0
    sync_lock_in_loop = False
    sync_lock_in_branch = False

    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if "scf.while" in stripped:
            block_stack.append((brace_depth, "scf.while"))
        elif "scf.for" in stripped:
            block_stack.append((brace_depth, "scf.for"))
        elif "scf.if" in stripped:
            block_stack.append((brace_depth, "scf.if"))

        for name, pat in IR_PATTERNS.items():
            found = pat.findall(line)
            if found:
                counts[name] += len(found)
                if len(matches[name]) < 25:
                    matches[name].append(dict(line=lineno, text=stripped[:240]))
                if name == "sync_block_lock":
                    active_tags = [tag for _, tag in block_stack]
                    if any(t in ("scf.while", "scf.for") for t in active_tags):
                        sync_lock_in_loop = True
                    if "scf.if" in active_tags:
                        sync_lock_in_branch = True

        brace_depth += line.count("{") - line.count("}")
        while block_stack and brace_depth <= block_stack[-1][0]:
            block_stack.pop()

    deadlock_risk = bool(counts["sync_block_lock"] > 0 and (sync_lock_in_loop or sync_lock_in_branch))
    return dict(
        line_count=len(lines),
        counts=counts,
        matches={k: v for k, v in matches.items() if v},
        sync_lock_in_loop=sync_lock_in_loop,
        sync_lock_in_branch=sync_lock_in_branch,
        deadlock_risk=deadlock_risk,
    )


def find_ir_files(cache_dir: Path, dump_dir: Path = None):
    found = {}
    search_roots = [cache_dir]
    if dump_dir is not None and dump_dir.exists():
        search_roots.append(dump_dir)
    for root in search_roots:
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            name = p.name
            if name.endswith(".ttadapter") or name.endswith(".ttadapter.mlir") or name.endswith(".bcmlir"):
                found.setdefault("ttadapter", []).append(p)
            elif name.endswith(".llir") or name.endswith(".ll"):
                found.setdefault("llir", []).append(p)
            elif name.endswith(".ttir") or name.endswith(".ttir.mlir"):
                found.setdefault("ttir", []).append(p)
            elif "hivm" in name.lower() or name.endswith(".mlir") or name.endswith(".ir"):
                found.setdefault("other_ir", []).append(p)
    return found


def compile_only_probe(probe_name, n, probe_cache: Path, probe_dump: Path):
    import hashlib
    import inspect
    from triton._C.libtriton import ir, ascend as ascend_ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.ascend.compiler import AscendBackend
    from triton.backends.ascend.driver import NPUUtils
    from triton.compiler.compiler import ASTSource

    target = GPUTarget("npu", "Ascend950PR_9579", 0)
    backend = AscendBackend(target)

    if probe_name == "smoke":
        fn = kernel_smoke_add
        sig = {"X": "*fp32", "Y": "*fp32", "Out": "*fp32", "N": "constexpr"}
        consts = {"N": 64}
        opts = {"debug": True}
    elif probe_name in ("cas_vec", "cas_simt", "cas_simt_only"):
        fn = kernel_cas_vec
        sig = {"Cursor": "*i32", "Ledger": "*i32", "Lengths": "*i32", "Spins": "*i32", "N": "constexpr"}
        consts = {"N": n}
        opts = {"debug": True}
        if probe_name == "cas_simt":
            opts["compile_mode"] = "unstructured_in_simt"
        elif probe_name == "cas_simt_only":
            opts["compile_mode"] = "simt_only"
    elif probe_name == "cas_mix":
        fn = kernel_cas_mix
        sig = {
            "Cursor": "*i32", "Ledger": "*i32", "Lengths": "*i32", "Spins": "*i32",
            "A": "*fp16", "B": "*fp16", "C": "*fp32", "N": "constexpr",
        }
        consts = {"N": n}
        opts = {"debug": True}
    elif probe_name == "xchg_lock":
        fn = kernel_xchg_lock
        sig = {"Lock": "*i32", "Cursor": "*i32", "Ledger": "*i32", "Lengths": "*i32", "Spins": "*i32", "N": "constexpr"}
        consts = {"N": n}
        opts = {"debug": True}
    elif probe_name == "add_masked":
        fn = kernel_add_masked
        sig = {"Cursor": "*i32", "Ledger": "*i32", "Lengths": "*i32", "limit": "i32", "N": "constexpr"}
        consts = {"N": n}
        opts = {"debug": True}
    else:
        raise ValueError(f"Unknown probe {probe_name}")

    ast_params = inspect.signature(ASTSource.__init__).parameters
    if "constexprs" in ast_params:
        src = ASTSource(fn=fn, signature=sig, constexprs=consts)
    else:
        src = ASTSource(fn=fn, signature=sig, constants=consts)
    options = backend.parse_options(opts)
    if len(inspect.signature(backend.get_codegen_implementation).parameters) >= 1:
        codegen_fns = backend.get_codegen_implementation(options)
    else:
        codegen_fns = backend.get_codegen_implementation()
    module_map = backend.get_module_map()

    stages = {}
    if len(inspect.signature(backend.add_stages).parameters) >= 3:
        backend.add_stages(stages, options, src.language)
    else:
        backend.add_stages(stages, options)

    ctx = ir.context()
    ir.load_dialects(ctx)
    ascend_ir.load_dialects(ctx)
    backend.load_dialects(ctx)

    if len(inspect.signature(src.make_ir).parameters) >= 5:
        mod = src.make_ir(target, options, codegen_fns, module_map, ctx)
    else:
        mod = src.make_ir(options, codegen_fns, module_map, ctx)

    meta = {
        "hash": hashlib.sha256(probe_name.encode("utf-8")).hexdigest(),
        "target": target,
        **options.__dict__,
    }

    # Prevent npubin stage from touching ACL/device properties in CPU-only compile mode.
    orig_has_limit = getattr(NPUUtils, "has_device_limit", None)
    if orig_has_limit is not None:
        NPUUtils.has_device_limit = lambda self: False
    try:
        cur = mod
        for ext, stage_fn in stages.items():
            cur = stage_fn(cur, meta)
            out_file = probe_cache / f"{probe_name}.{ext}"
            if isinstance(cur, (bytes, bytearray)):
                out_file.write_bytes(cur)
            else:
                out_file.write_text(str(cur))
    finally:
        if orig_has_limit is not None:
            NPUUtils.has_device_limit = orig_has_limit

    out_meta = {
        k: str(meta[k])
        for k in ("name", "arch", "mix_mode", "parallel_mode", "compile_mode", "lock_num", "lock_init_val", "bs_task_type", "workspace_size", "required_ub_bits", "hash")
        if k in meta
    }
    return out_meta


def run_ir_phase(probes, cache_root: Path, compile_only: bool = False):
    run_id = time.strftime("%Y%m%d_%H%M%S")
    results = {}
    for probe in probes:
        probe_cache = cache_root / f"ir_{probe}_{run_id}"
        probe_dump = cache_root / f"dump_{probe}_{run_id}"
        probe_cache.mkdir(parents=True, exist_ok=True)
        probe_dump.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(probe_cache)
        os.environ["TRITON_DUMP_DIR"] = str(probe_dump)
        os.environ["TRITON_KERNEL_DUMP"] = "1"
        os.environ["TRITON_ALWAYS_COMPILE"] = "1"
        rec = dict(
            probe=probe,
            cache_dir=str(probe_cache),
            dump_dir=str(probe_dump),
            compile_only=compile_only,
            grid=1,
            n=4,
        )
        kernel = None
        try:
            if compile_only:
                rec["kernel"] = compile_only_probe(probe, n=4, probe_cache=probe_cache, probe_dump=probe_dump)
                rec["compile_status"] = "compiled_only"
            else:
                kernel, _ = launch_probe(probe, grid_size=1, n=4, debug=True)
                rec["compile_status"] = "compiled_and_ran_1core"
                rec["kernel"] = metadata_dict(kernel)
        except TypeError as exc:
            rec["compile_status"] = "type_error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()
        except Exception as exc:
            rec["compile_status"] = "compile_or_launch_error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()

        ir_files = find_ir_files(probe_cache, probe_dump)
        rec["ir_files"] = {k: [str(p) for p in v] for k, v in ir_files.items()}
        rec["ir_analysis"] = {}
        deadlock_risk = False
        has_ttadapter = False
        for kind in ("ttadapter", "llir", "other_ir"):
            for path in ir_files.get(kind, []):
                if kind == "ttadapter":
                    has_ttadapter = True
                analysis = analyze_ir_text(path.read_text(errors="replace"))
                rec["ir_analysis"][f"{kind}:{path.name}"] = analysis
                if analysis["deadlock_risk"]:
                    deadlock_risk = True

        lock_num_str = rec.get("kernel", {}).get("lock_num", "0")
        try:
            lock_num = int(lock_num_str)
        except (TypeError, ValueError):
            lock_num = 0
        if lock_num > 0:
            deadlock_risk = True
            rec["lock_num_nonzero"] = lock_num

        if rec["compile_status"] not in ("compiled_and_ran_1core", "compiled_only"):
            rec["gate0_ir_verdict"] = f"COMPILE_FAIL ({rec['compile_status']})"
            rec["safe_to_run_28core"] = False
        elif deadlock_risk:
            rec["gate0_ir_verdict"] = "NO-GO (DEADLOCK RISK: ordered sync_block_lock in loop/branch)"
            rec["safe_to_run_28core"] = False
        else:
            # Summarize key lowering signals from ttadapter
            tt_analyses = [
                v for k, v in rec["ir_analysis"].items() if k.startswith("ttadapter:")
            ]
            if tt_analyses:
                c = tt_analyses[0]["counts"]
                if c["sync_block_lock"] > 0:
                    rec["gate0_ir_verdict"] = "CAUTION (sync_block_lock outside detected loop; inspect manually)"
                    rec["safe_to_run_28core"] = False
                elif c["memref.copy"] > 0 and c["atomic_cas"] == 0 and c["atomic_xchg"] == 0 and c["atomic_add"] == 0 and c["__builtin_indirect_atomic"] == 0:
                    rec["gate0_ir_verdict"] = "NON_ATOMIC_LOWERING (memref.copy/linalg.generic)"
                    rec["safe_to_run_28core"] = True
                else:
                    rec["gate0_ir_verdict"] = "SAFE_TO_RUN_28CORE"
                    rec["safe_to_run_28core"] = True
            else:
                rec["gate0_ir_verdict"] = "NO_TTADAPTER_FOUND"
                rec["safe_to_run_28core"] = has_ttadapter

        results[probe] = rec
    return results


def run_28core_phase(probes, cache_root: Path, grid_size: int = CORES):
    if not probes:
        raise ValueError("--phase run requires explicit --probes")
    run_id = time.strftime("%Y%m%d_%H%M%S")
    n = 256
    results = {}
    for probe in probes:
        probe_cache = cache_root / f"run_{probe}_{run_id}"
        probe_cache.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(probe_cache)
        rec = dict(probe=probe, cache_dir=str(probe_cache), grid=grid_size, n=n)
        try:
            t0 = time.perf_counter()
            kernel, bufs = launch_probe(probe, grid_size=grid_size, n=n)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rec["elapsed_ms"] = round(elapsed_ms, 3)
            rec["kernel"] = metadata_dict(kernel)

            if probe == "smoke":
                out_cpu = bufs["out"].cpu()
                expected = bufs["expected"]
                exact = bool(torch.equal(out_cpu, expected))
                rec["exact"] = exact
                rec["max_abs_err"] = float((out_cpu - expected).abs().max().item())
                rec["status"] = "passed" if exact else "incorrect"
                results[probe] = rec
                continue

            rows = bufs["ledger"].cpu().tolist()
            used = bufs["lengths"].cpu().tolist()
            claimed_list = []
            for row, size in zip(rows, used):
                if 0 <= size <= n:
                    claimed_list.extend(row[:size])
            claims = Counter(claimed_list)
            duplicates = {str(k): v for k, v in sorted(claims.items()) if v > 1}
            out_of_range = [t for t in claimed_list if t < 0 or t >= n]
            missing = [t for t in range(n) if claims[t] == 0]
            final_cursor = int(bufs["cursor"].cpu().item())
            expected_cursor = (n + grid_size) if probe == "add_masked" else n

            rec["lengths"] = used
            rec["active_cores"] = sum(1 for s in used if s > 0)
            rec["max_core_tasks"] = max(used) if used else 0
            rec["total_claimed_entries"] = sum(max(0, s) for s in used)
            rec["unique_valid_tasks"] = sum(1 for t in range(n) if claims[t] >= 1)
            rec["duplicate_task_count"] = len(duplicates)
            rec["duplicate_sample"] = dict(list(duplicates.items())[:20])
            rec["missing_task_count"] = len(missing)
            rec["missing_sample"] = missing[:20]
            rec["out_of_range_count"] = len(out_of_range)
            rec["final_cursor"] = final_cursor
            rec["expected_cursor"] = expected_cursor

            if "spins" in bufs:
                spins_list = bufs["spins"].cpu().tolist()
                rec["spins"] = spins_list
                rec["spins_total"] = sum(spins_list)
                rec["spins_max"] = max(spins_list)
            if "lock" in bufs:
                rec["final_lock"] = int(bufs["lock"].cpu().item())

            lengths_ok = all(0 <= s <= n for s in used)
            claims_ok = (claims == Counter(range(n)))
            cursor_ok = (final_cursor == expected_cursor)
            dot_ok = True
            mix_mode_ok = True

            if probe == "cas_mix":
                c_cpu = bufs["c"].cpu()
                expected_c = bufs["src"].float()
                dot_ok = bool(torch.equal(c_cpu, expected_c))
                diff = (c_cpu - expected_c).abs()
                finite_diff = diff[torch.isfinite(diff)]
                rec["dot_exact"] = dot_ok
                rec["dot_nan_count"] = int((~torch.isfinite(c_cpu)).sum().item())
                rec["dot_max_abs_err"] = float(finite_diff.max().item()) if finite_diff.numel() else None
                mix_mode_ok = (rec["kernel"].get("mix_mode") == "mix")
                rec["mix_mode_ok"] = mix_mode_ok

            if lengths_ok and claims_ok and cursor_ok and dot_ok and mix_mode_ok:
                rec["status"] = "passed"
            elif lengths_ok and claims_ok and cursor_ok and dot_ok and not mix_mode_ok:
                rec["status"] = "unverified_mix_mode"
            else:
                rec["status"] = "incorrect"
        except Exception as exc:
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()
        results[probe] = rec
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["ir", "run"], required=True)
    parser.add_argument(
        "--probes",
        nargs="+",
        choices=ALL_PROBES,
        default=None,
        help="Probes to run (default: all 5 for --phase ir; required for --phase run)",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path(__file__).resolve().parent / "cache_gate0",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--grid", type=int, default=CORES, help="Number of cores for --phase run (default: 28)")
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="CPU-only MLIR/bishengir compile check for --phase ir (no NPU hardware)",
    )
    args = parser.parse_args()

    if args.compile_only and args.phase != "ir":
        parser.error("--compile-only is only valid with --phase ir")

    if not args.compile_only:
        card = os.environ.get("NPU_PREFLIGHT_DEVICE")
        if (
            not card
            or card != os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
            or any(
                os.environ.get(k) != "4"
                for k in ("MAX_JOBS", "TORCHINDUCTOR_COMPILE_THREADS")
            )
        ):
            parser.error("launch through npu_env/run_npu.py --device auto or run_gate0_batch.py")
        target = triton.runtime.driver.active.get_current_target()
        arch = str(getattr(target, "arch", target))
        if not arch.startswith("Ascend950"):
            raise RuntimeError(f"Unexpected non-A5 target {target} (expected Ascend950*)")
        physical_card = int(card)
    else:
        arch = "Ascend950PR_9579"
        physical_card = None

    if args.phase == "run" and not args.probes:
        parser.error("--phase run requires explicit --probes")
    probes = args.probes if args.probes is not None else list(ALL_PROBES)

    record = dict(
        phase=args.phase,
        compile_only=args.compile_only,
        physical_card=physical_card,
        target=arch,
        torch_version=torch.__version__,
        torch_npu_version=torch_npu.__version__,
        triton_version=triton.__version__,
        start_ns=time.time_ns(),
    )

    if args.phase == "ir":
        record["probes"] = run_ir_phase(probes, args.cache_root, compile_only=args.compile_only)
    else:
        record["probes"] = run_28core_phase(probes, args.cache_root, grid_size=args.grid)

    record["end_ns"] = time.time_ns()
    payload = json.dumps(record, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
