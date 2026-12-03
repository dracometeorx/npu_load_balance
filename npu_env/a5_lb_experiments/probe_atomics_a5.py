"""Run one Stage 0 probe per run_npu.py launch. Use logical npu:0 only."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import traceback

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def claim_tasks(Cursor, Ledger, Lengths, A, B, C, N: tl.constexpr, MIX: tl.constexpr):
    pid = tl.program_id(0)
    i = 0
    tid = tl.atomic_add(Cursor, 1, sem="acq_rel", scope="gpu")
    # Equivalent to break on an out-of-range claim. The independent per-PID
    # bound also prevents a broken cursor from running the probe indefinitely.
    while (tid >= 0) & (tid < N) & (i < N):
        tl.store(Ledger + pid * N + i, tid)
        if MIX:
            x = tl.arange(0, 16)
            ix = x[:, None] * 16 + x[None, :]
            a = tl.load(A + tid * 256 + ix)
            b = tl.load(B + ix)
            tl.store(C + tid * 256 + ix, tl.dot(a, b))
        i += 1
        tid = tl.atomic_add(Cursor, 1, sem="acq_rel", scope="gpu")
    tl.store(Lengths + pid, i)


@triton.jit
def last_arriver(Parts, DelayInput, Workspace, Done, Tickets, Out, Round,
                 WIDTH: tl.constexpr):
    pid = tl.program_id(0)
    g = pid % 4
    slot = (pid // 4 + Round) % 4
    p = g * 4 + slot
    x = tl.arange(0, WIDTH)
    value = tl.load(Parts + p * WIDTH + x)
    delay = 0
    # Runtime zero data keeps the GM reads on the producer's dependency path.
    for i in range((pid * 7 + Round * 11) % 31):
        delay += tl.load(DelayInput + (i + pid) % 32, volatile=True)
    # Interleave round tags with invariant payload. A previous round's
    # complete cache line must not accidentally satisfy the FP32 comparison.
    value = tl.where(x % 2 == 0, value, 4 * (Round + 1) + slot)
    tl.store(Workspace + p * WIDTH + x, value + delay.to(tl.float32))
    old = tl.atomic_add(Done + g, 1, sem="acq_rel", scope="gpu")
    if old == 3:
        total = tl.full((WIDTH,), 0, tl.float32)
        for s in tl.static_range(4):
            total += tl.load(Workspace + (g * 4 + s) * WIDTH + x)
        tl.store(Out + g * WIDTH + x, total)
    tl.store(Tickets + p, old)


@triton.jit
def drain_queue(Cursor, Counts, Sums, N: tl.constexpr, CHUNK: tl.constexpr):
    pid = tl.program_id(0)
    count = 0
    checksum = 0
    start = tl.atomic_add(Cursor, CHUNK, sem="acq_rel", scope="gpu")
    while (start >= 0) & (start < N) & (count < N):
        count += 1
        checksum += start
        start = tl.atomic_add(Cursor, CHUNK, sem="acq_rel", scope="gpu")
    tl.store(Counts + pid, count)
    tl.store(Sums + pid, checksum)


DEVICE = "npu:0"
CORES = 28


def tensor(shape, dtype=torch.int32):
    return torch.empty(shape, dtype=dtype, device=DEVICE)


def metadata(kernel):
    meta = kernel.metadata
    return {key: str(getattr(meta, key, "")) for key in
            ("name", "arch", "mix_mode", "hash")}


def check_claims(mix):
    n = 256
    cursor = tensor((1,)).zero_()
    ledger = tensor((CORES, n)).fill_(-1)
    lengths = tensor((CORES,)).fill_(-1)
    # A per-ticket tile multiplied by I lets the host detect misrouted cube
    # results independently of the vector workers' acquisition ledger.
    src = (torch.arange(n * 256).reshape(n, 16, 16) % 193 - 96).half()
    src[:, 0, 0] = torch.arange(n)
    a = src.to(DEVICE)
    b = torch.eye(16, dtype=torch.float16).to(DEVICE)
    c = tensor((n, 16, 16), torch.float32).fill_(float("nan"))
    kernel = claim_tasks[(CORES,)](cursor, ledger, lengths, a, b, c, n, mix)
    rows, used = ledger.cpu().tolist(), lengths.cpu().tolist()
    claims = Counter(t for row, size in zip(rows, used) for t in row[:size])
    final = cursor.item()
    info = metadata(kernel)
    numerical = (all(0 <= size <= n for size in used) and
                 claims == Counter(range(n)) and final == n + CORES and
                 (not mix or torch.equal(c.cpu(), src.float())))
    status = "passed" if numerical else "incorrect"
    if mix and numerical and info["mix_mode"] != "mix":
        status = "unverified_mix_mode"
    return dict(status=status, kernel=info, counts=[claims[t] for t in range(n)],
                ledger=[row[:size] for row, size in zip(rows, used)],
                lengths=used, cursor=final, dot_checked=mix)


def check_visibility():
    width = 128
    data = torch.randn((4, 4, width), generator=torch.Generator().manual_seed(541))
    reference = torch.zeros(4, width)
    for slot in range(4):
        reference += data[:, slot, :]
    expected = reference[:, ::2].contiguous().view(torch.int32)
    parts = data.to(DEVICE)
    noise = tensor((32,)).zero_()
    ws = tensor((4, 4, width), torch.float32)
    out = tensor((4, width), torch.float32)
    done, tickets = tensor((4,)), tensor((4, 4))
    rounds = []
    for r in range(500):
        ws.fill_(float("nan"))
        out.fill_(float("nan"))
        done.zero_()
        tickets.fill_(-1)
        kernel = last_arriver[(16,)](parts, noise, ws, done, tickets, out, r, width)
        observed = out.cpu()
        bits = observed[:, ::2].contiguous().view(torch.int32)
        tags = observed[:, 1::2]
        expected_tag_sum = 16 * (r + 1) + 6
        tags_valid = bool((tags == expected_tag_sum).all())
        order = tickets.cpu().tolist()
        counts = done.cpu().tolist()
        valid = (torch.equal(bits, expected) and tags_valid and counts == [4] * 4 and
                 all(sorted(row) == [0, 1, 2, 3] for row in order))
        observation = dict(round=r, tickets=order, counts=counts, tags_valid=tags_valid,
                           digest=hashlib.sha256(bits.numpy().tobytes()).hexdigest())
        rounds.append(observation)
        if not valid:
            observation.update(actual_bits=bits.tolist(), expected_bits=expected.tolist(),
                               observed_tags=tags.tolist(), expected_tag_sum=expected_tag_sum)
            return dict(status="incorrect", kernel=metadata(kernel), rounds=rounds)
    varied = any(len({tuple(row["tickets"][g]) for row in rounds}) > 1 for g in range(4))
    return dict(status="passed" if varied else "arrival_order_unverified",
                kernel=metadata(kernel), rounds=rounds)


def clock_snapshot():
    card = os.environ["NPU_PREFLIGHT_DEVICE"]
    command = ["npu-smi", "info", "-t", "common", "-i", card]
    p = subprocess.run(command, capture_output=True, text=True, timeout=30)
    values = re.findall(r"AI\s*core\s+cur(?:rent)?\s*freq(?:uency)?\s*\(MHz\)\s*:\s*(\d+)",
                        p.stdout, re.I)
    return dict(time_ns=time.time_ns(), physical_card=int(card), command=command,
                current_mhz=[int(v) for v in values] if p.returncode == 0 else [],
                exit_code=p.returncode,
                stdout=p.stdout, stderr=p.stderr)


def measure(n, chunk):
    cursor, counts, sums = tensor((1,)), tensor((CORES,)), tensor((CORES,))
    successful = (n + chunk - 1) // chunk
    atomics = successful + CORES

    def launch():
        return drain_queue[(CORES,)](cursor, counts, sums, n, chunk)

    def validate():
        actual = [cursor.item(), counts.cpu().sum().item(), sums.cpu().sum().item()]
        expected = [atomics * chunk, successful, sum(range(0, n, chunk))]
        if actual != expected:
            raise ValueError(f"cursor, claims, checksum: {actual}, expected {expected}")

    cursor.zero_()
    kernel = launch()
    validate()
    records = []
    for _ in range(3):
        left = clock_snapshot()
        samples = []
        for _ in range(11):
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            cursor.zero_()
            torch.npu.synchronize()
            begin.record()
            launch()
            end.record()
            end.synchronize()
            event_us = begin.elapsed_time(end) * 1000
            validate()
            # Separate host trial, free of profiler and event recording.
            cursor.zero_()
            torch.npu.synchronize()
            t0 = time.perf_counter_ns()
            launch()
            torch.npu.synchronize()
            wall_us = (time.perf_counter_ns() - t0) / 1000
            validate()
            samples.append(dict(event_us=event_us, wall_us=wall_us,
                                event_us_per_fetch=event_us / atomics,
                                event_us_per_useful_claim=event_us / successful))
        right = clock_snapshot()
        records.append(dict(clock_before=left, clock_after=right, samples=samples))
    verified = all(snapshot["current_mhz"] and set(snapshot["current_mhz"]) == {1650}
                   for trial in records for snapshot in (trial["clock_before"], trial["clock_after"]))
    return dict(status="measured_pending_frequency_audit" if verified else "excluded_clock",
                kernel=metadata(kernel),
                tasks=n, chunk=chunk, successful_claims=successful, terminal_claims=CORES,
                trials=records, median_us_per_fetch=statistics.median(
                    statistics.median(s["event_us_per_fetch"] for s in trial["samples"])
                    for trial in records) if verified else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=["vector", "mix", "visibility", "latency"])
    parser.add_argument("--tasks", type=int, choices=[256, 1024], default=256)
    parser.add_argument("--chunk", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    card = os.environ.get("NPU_PREFLIGHT_DEVICE")
    if (not card or card != os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or
        any(os.environ.get(k) != "4" for k in ("MAX_JOBS", "TORCHINDUCTOR_COMPILE_THREADS"))):
        parser.error("launch through npu_env/run_npu.py --device auto")
    record = dict(probe=args.probe, physical_card=int(card), start_ns=time.time_ns())
    try:
        target = triton.runtime.driver.active.get_current_target()
        record["target"] = str(target.arch)
        if record["target"] != "Ascend950PR_9579":
            raise RuntimeError(f"Unexpected target {target}")
        if args.probe == "visibility":
            result = check_visibility()
        elif args.probe == "latency":
            result = measure(args.tasks, args.chunk)
        else:
            result = check_claims(args.probe == "mix")
        record.update(result)
    except Exception:
        record.update(status="error", traceback=traceback.format_exc())
        print(record["traceback"], file=sys.stderr)
    record["end_ns"] = time.time_ns()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    return 0 if record["status"] in ("passed", "measured_pending_frequency_audit") else 1


if __name__ == "__main__":
    sys.exit(main())
