#!/usr/bin/env python3
"""Self-contained Gate 0 safe silicon batch runner & cross-card comparator for Ascend A5.

Runs ONLY the deadlock-safe Gate 0 probe whitelist sequentially on a single idle A5 NPU:
  1. smoke         (minimal vector add; verifies torch_npu + triton-ascend runtime compatibility)
  2. cas_vec       (28-core while+atomic_cas serialization confirmation)
  3. cas_simt      (compile_mode="unstructured_in_simt" variant)
  4. cas_simt_only (compile_mode="simt_only" on triton >= 3.6; verifies pure-SIMT HW atomics)

Unsafe probes (`cas_mix`, `add_masked`, `xchg_lock`) are intentionally excluded to prevent
AICore hangs or compiler crashes on silicon.

Usage examples:
  # Isolated zone (healthy OK idle card only, default):
  python3 npu_env/a5_lb_experiments/run_gate0_batch.py \
      --out-dir results/gate0_healthy

  # Test multiple Python environments (e.g., 3.2.2 + 3.6.0.post2):
  python3 npu_env/a5_lb_experiments/run_gate0_batch.py \
      --pythons python3 /path/to/venvs/triton-3.6.0.post2/bin/python \
      --out-dir results/gate0_healthy

  # Functional verification on an idle process-free Alarm card (non-benchmark only):
  NPU_PREFLIGHT_RETRY_AFTER='{"5": 9999999999}' \
  python3 npu_env/a5_lb_experiments/run_gate0_batch.py \
      --allow-alarm \
      --pythons python3 /home/b84361761/npu_load_balance/venvs/triton-3.6.0.post2/bin/python \
      --out-dir results/gate0_alarm

  # Compare Alarm-card summary against isolated-zone healthy-card summary:
  python3 npu_env/a5_lb_experiments/run_gate0_batch.py \
      --compare results/gate0_alarm/gate0_batch_summary.json \
                results/gate0_healthy/gate0_batch_summary.json
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time


SAFE_PROBES_BASE = ["cas_vec", "cas_simt"]


def parse_npu_smi(output: str):
    """Parse `npu-smi info` strictly; fail closed on unrecognized output."""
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


def select_idle_card(device_arg: str, allow_alarm: bool, exclude_cards: set[int]):
    """Run live `npu-smi info` and pick one idle, process-free physical NPU."""
    status = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, check=True)
    cards = parse_npu_smi(status.stdout)

    retry_after = json.loads(os.environ.get("NPU_PREFLIGHT_RETRY_AFTER", "{}"))
    now = time.time()
    skipped = set(exclude_cards)
    for cid in cards:
        if now < float(retry_after.get(str(cid), 0)):
            skipped.add(cid)

    allowed_health = {"OK", "Alarm"} if allow_alarm else {"OK"}
    eligible = [
        cid
        for cid, info in cards.items()
        if cid not in skipped
        and info["health"] in allowed_health
        and info["util"] == 0
        and not info["busy"]
        and info["memory"][0] < info["memory"][1] * 0.10
    ]
    # Always prefer healthy OK cards before Alarm cards, then cooler temperature.
    eligible.sort(key=lambda cid: (0 if cards[cid]["health"] == "OK" else 1, cards[cid]["temperature"], cid))

    if device_arg == "auto":
        if not eligible:
            raise RuntimeError(
                f"No eligible idle card found (allow_alarm={allow_alarm}, skipped={sorted(skipped)})."
            )
        selected = eligible[0]
    else:
        selected = int(device_arg)
        if selected not in eligible:
            info = cards.get(selected)
            raise RuntimeError(
                f"Requested card {selected} is not eligible (allow_alarm={allow_alarm}, "
                f"skipped={sorted(skipped)}, info={info})."
            )
    return selected, cards[selected]


def detect_python_env(py_bin: str):
    """Query versions cleanly on CPU without touching any NPU device."""
    code = (
        "import json, sys, torch, torch_npu, triton; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': sys.version.split()[0], "
        "'torch': torch.__version__, "
        "'torch_npu': torch_npu.__version__, "
        "'triton': triton.__version__"
        "}))"
    )
    proc = subprocess.run([py_bin, "-c", code], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        return {
            "python": py_bin,
            "import_ok": False,
            "error": (proc.stderr or proc.stdout).strip()[-1000:],
        }
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            info = json.loads(line)
            info["import_ok"] = True
            return info
    return {
        "python": py_bin,
        "import_ok": False,
        "error": f"Failed to parse version JSON from stdout: {proc.stdout[-500:]}",
    }


def parse_version_tuple(ver_str: str):
    parts = re.findall(r"\d+", ver_str or "")
    return tuple(int(p) for p in parts[:3])


def run_probe_step(
    py_bin: str,
    probe_script: Path,
    probes: list[str],
    out_json: Path,
    cache_root: Path,
    device_arg: str,
    allow_alarm: bool,
    exclude_cards: set[int],
    grid_size: int,
    timeout_s: int,
):
    """Select an idle card via fresh npu-smi preflight and launch one probe_gate0_atomics step."""
    card_id, card_info = select_idle_card(device_arg, allow_alarm, exclude_cards)
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(card_id)
    env["ASCEND_DEVICE_ID"] = "0"
    env["NPU_PREFLIGHT_DEVICE"] = str(card_id)
    env["MAX_JOBS"] = "4"
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "4"

    cmd = [
        py_bin,
        str(probe_script),
        "--phase",
        "run",
        "--probes",
        *probes,
        "--grid",
        str(grid_size),
        "--cache-root",
        str(cache_root),
        "--output",
        str(out_json),
    ]
    print(
        f"[gate0-batch] Launching {probes} with {py_bin} on physical NPU {card_id} "
        f"(health={card_info['health']}, temp={card_info['temperature']}C, timeout={timeout_s}s)",
        flush=True,
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        wall_s = round(time.perf_counter() - t0, 3)
        step_rec = {
            "probes": probes,
            "physical_card": card_id,
            "card_health": card_info["health"],
            "card_name": card_info["name"],
            "card_temp_c": card_info["temperature"],
            "returncode": proc.returncode,
            "wall_s": wall_s,
            "output_json": str(out_json),
        }
        if out_json.exists():
            step_rec["payload"] = json.loads(out_json.read_text())
        else:
            step_rec["stdout_tail"] = proc.stdout[-1500:]
            step_rec["stderr_tail"] = proc.stderr[-1500:]
        return step_rec
    except subprocess.TimeoutExpired as exc:
        return {
            "probes": probes,
            "physical_card": card_id,
            "card_health": card_info["health"],
            "card_name": card_info["name"],
            "card_temp_c": card_info["temperature"],
            "returncode": -1,
            "timeout_s": timeout_s,
            "error": f"TimeoutExpired after {timeout_s}s",
            "stdout_tail": (exc.stdout or "")[-1000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-1000:] if isinstance(exc.stderr, str) else "",
        }


def extract_probe_digest(summary: dict):
    """Flatten summary JSON into {(triton_ver, probe_name): comparable_fields}."""
    digest = {}
    for env_rec in summary.get("environments", []):
        env_info = env_rec.get("env", {})
        triton_ver = env_info.get("triton", env_rec.get("label", "unknown"))
        for step in env_rec.get("steps", []):
            payload = step.get("payload", {})
            probes_dict = payload.get("probes", {})
            for pname, prec in probes_dict.items():
                key = (triton_ver, pname)
                digest[key] = {
                    "card_health": step.get("card_health"),
                    "physical_card": step.get("physical_card"),
                    "target": payload.get("target"),
                    "status": prec.get("status"),
                    "exact": prec.get("exact"),
                    "active_cores": prec.get("active_cores"),
                    "max_core_tasks": prec.get("max_core_tasks"),
                    "lengths_0": prec.get("lengths", [None])[0] if prec.get("lengths") else None,
                    "duplicate_task_count": prec.get("duplicate_task_count"),
                    "missing_task_count": prec.get("missing_task_count"),
                    "final_cursor": prec.get("final_cursor"),
                    "expected_cursor": prec.get("expected_cursor"),
                    "spins_total": prec.get("spins_total"),
                    "elapsed_ms": prec.get("elapsed_ms"),
                    "error": prec.get("error"),
                }
    return digest


def compare_summaries(path_a: Path, path_b: Path):
    """Compare two gate0_batch_summary.json files (e.g. Alarm card vs Healthy card)."""
    sum_a = json.loads(path_a.read_text())
    sum_b = json.loads(path_b.read_text())
    dig_a = extract_probe_digest(sum_a)
    dig_b = extract_probe_digest(sum_b)

    all_keys = sorted(set(dig_a) | set(dig_b))
    check_fields = [
        "status",
        "exact",
        "active_cores",
        "max_core_tasks",
        "lengths_0",
        "duplicate_task_count",
        "missing_task_count",
        "final_cursor",
    ]
    print(f"Comparing:\n  A: {path_a}\n  B: {path_b}\n")
    shared_keys = sorted(set(dig_a) & set(dig_b))
    only_a = sorted(set(dig_a) - set(dig_b))
    only_b = sorted(set(dig_b) - set(dig_a))
    shared_match = bool(shared_keys)
    for key in shared_keys:
        triton_ver, pname = key
        a = dig_a[key]
        b = dig_b[key]
        diffs = []
        for f in check_fields:
            # For pure-SIMT parallel claiming, exact active_cores/max_core_tasks/lengths_0 may vary
            # nondeterministically across runs; check correctness invariants instead.
            if pname == "cas_simt_only" and f in ("active_cores", "max_core_tasks", "lengths_0"):
                continue
            if a.get(f) != b.get(f):
                diffs.append(f"{f}: A={a.get(f)} vs B={b.get(f)}")
        if pname == "cas_simt_only":
            a_par = (a.get("active_cores") or 0) > 1
            b_par = (b.get("active_cores") or 0) > 1
            if a_par != b_par:
                diffs.append(
                    f"parallel_claiming: A={a_par} (active={a.get('active_cores')}) "
                    f"vs B={b_par} (active={b.get('active_cores')})"
                )
        if diffs:
            shared_match = False
            print(f"[DIFF]      triton={triton_ver} probe={pname}: " + "; ".join(diffs))
        else:
            print(
                f"[MATCH]     triton={triton_ver} probe={pname}: status={a.get('status')}, "
                f"active_cores(A/B)={a.get('active_cores')}/{b.get('active_cores')}, "
                f"max_core(A/B)={a.get('max_core_tasks')}/{b.get('max_core_tasks')}, "
                f"health(A/B)={a.get('card_health')}/{b.get('card_health')}"
            )
    for triton_ver, pname in only_a:
        print(f"[ONLY_IN_A] triton={triton_ver} probe={pname} (not present in B)")
    for triton_ver, pname in only_b:
        print(f"[ONLY_IN_B] triton={triton_ver} probe={pname} (not present in A)")
    if not shared_keys:
        print("\nOVERALL: NO OVERLAPPING (triton_version, probe) PAIRS TO COMPARE")
        return 1
    print(
        f"\nOVERALL ({len(shared_keys)} shared probes): "
        + ("CONSISTENT" if shared_match else "DIFFERENCES FOUND")
    )
    return 0 if shared_match else 1


def print_summary_table(summary: dict):
    print("\n=== Gate 0 Safe Silicon Summary ===")
    for env_rec in summary.get("environments", []):
        env_info = env_rec.get("env", {})
        print(
            f"\nEnvironment: {env_rec['label']} | triton={env_info.get('triton')} | "
            f"torch={env_info.get('torch')} | torch_npu={env_info.get('torch_npu')}"
        )
        if not env_info.get("import_ok"):
            print(f"  [SKIP] import failed: {env_info.get('error')}")
            continue
        for step in env_rec.get("steps", []):
            payload = step.get("payload")
            if not payload:
                print(
                    f"  probes={step['probes']} card={step.get('physical_card')}({step.get('card_health')}) "
                    f"rc={step.get('returncode')} error={step.get('error') or step.get('stderr_tail', '')[:200]}"
                )
                continue
            for pname, prec in payload.get("probes", {}).items():
                if pname == "smoke":
                    print(
                        f"  {pname:14s} card={step['physical_card']}({step['card_health']}) "
                        f"status={prec.get('status')} exact={prec.get('exact')} "
                        f"elapsed_ms={prec.get('elapsed_ms')} err={prec.get('error')}"
                    )
                else:
                    print(
                        f"  {pname:14s} card={step['physical_card']}({step['card_health']}) "
                        f"status={prec.get('status')} active_cores={prec.get('active_cores')}/{prec.get('grid')} "
                        f"max_core={prec.get('max_core_tasks')} lengths[0]={prec.get('lengths', [None])[0]} "
                        f"dup={prec.get('duplicate_task_count')} miss={prec.get('missing_task_count')} "
                        f"spins={prec.get('spins_total')} elapsed_ms={prec.get('elapsed_ms')} err={prec.get('error')}"
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--pythons",
        nargs="+",
        default=[sys.executable],
        help="One or more Python executables to test sequentially (default: current sys.executable)",
    )
    parser.add_argument("--device", default="auto", help="Physical NPU ID or 'auto' (default: auto)")
    parser.add_argument(
        "--allow-alarm",
        action="store_true",
        help="Allow fallback to an idle 0-process Alarm card for functional checks (non-benchmark only)",
    )
    parser.add_argument(
        "--exclude-cards",
        type=int,
        nargs="*",
        default=[],
        help="Physical NPU IDs to exclude explicitly (in addition to NPU_PREFLIGHT_RETRY_AFTER)",
    )
    parser.add_argument("--grid", type=int, default=28, help="Number of cores for 28-core probes (default: 28)")
    parser.add_argument(
        "--include-simt-only",
        action="store_true",
        help="Force running cas_simt_only even on triton < 3.6",
    )
    parser.add_argument("--timeout", type=int, default=180, help="Per-step timeout in seconds (default: 180)")
    parser.add_argument(
        "--simt-only-timeout",
        type=int,
        default=120,
        help="Timeout in seconds for cas_simt_only (default: 120)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "gate0_a5_atomics",
        help="Directory to write per-step JSONs and gate0_batch_summary.json",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("SUMMARY_A", "SUMMARY_B"),
        type=Path,
        default=None,
        help="Compare two gate0_batch_summary.json files and exit",
    )
    args = parser.parse_args()

    if args.compare is not None:
        return compare_summaries(args.compare[0], args.compare[1])

    script_dir = Path(__file__).resolve().parent
    probe_script = script_dir / "probe_gate0_atomics.py"
    if not probe_script.exists():
        raise FileNotFoundError(f"Missing probe script: {probe_script}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".gate0-batch.lock"
    exclude_cards = set(args.exclude_cards)

    summary = {
        "hostname": socket.gethostname(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "allow_alarm": args.allow_alarm,
        "device_arg": args.device,
        "grid": args.grid,
        "environments": [],
    }

    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for idx, py_bin in enumerate(args.pythons):
            env_info = detect_python_env(py_bin)
            triton_tag = (env_info.get("triton") or f"env{idx}").replace(".", "_")
            label = f"env{idx}_triton_{triton_tag}"
            env_rec = {"label": label, "env": env_info, "steps": []}
            summary["environments"].append(env_rec)
            if not env_info.get("import_ok"):
                print(f"[gate0-batch] Skipping {py_bin}: import failed", flush=True)
                continue

            cache_root = out_dir / f"cache_{label}"
            # Step 1: smoke test
            smoke_json = out_dir / f"{label}_smoke.json"
            smoke_step = run_probe_step(
                py_bin=py_bin,
                probe_script=probe_script,
                probes=["smoke"],
                out_json=smoke_json,
                cache_root=cache_root,
                device_arg=args.device,
                allow_alarm=args.allow_alarm,
                exclude_cards=exclude_cards,
                grid_size=args.grid,
                timeout_s=args.timeout,
            )
            env_rec["steps"].append(smoke_step)
            smoke_status = (
                smoke_step.get("payload", {}).get("probes", {}).get("smoke", {}).get("status")
            )
            if smoke_step.get("returncode") != 0 or smoke_status != "passed":
                print(
                    f"[gate0-batch] Smoke FAILED for {label} (rc={smoke_step.get('returncode')}, "
                    f"status={smoke_status}); skipping 28-core probes for this env.",
                    flush=True,
                )
                continue

            # Step 2: 28-core safe serialization probes (cas_vec, cas_simt)
            safe_json = out_dir / f"{label}_safe_28core.json"
            safe_step = run_probe_step(
                py_bin=py_bin,
                probe_script=probe_script,
                probes=list(SAFE_PROBES_BASE),
                out_json=safe_json,
                cache_root=cache_root,
                device_arg=args.device,
                allow_alarm=args.allow_alarm,
                exclude_cards=exclude_cards,
                grid_size=args.grid,
                timeout_s=args.timeout,
            )
            env_rec["steps"].append(safe_step)

            # Step 3: pure-SIMT control probe on triton >= 3.6 (or when forced)
            if args.include_simt_only or parse_version_tuple(env_info.get("triton", "")) >= (3, 6):
                simt_json = out_dir / f"{label}_simt_only.json"
                simt_step = run_probe_step(
                    py_bin=py_bin,
                    probe_script=probe_script,
                    probes=["cas_simt_only"],
                    out_json=simt_json,
                    cache_root=cache_root,
                    device_arg=args.device,
                    allow_alarm=args.allow_alarm,
                    exclude_cards=exclude_cards,
                    grid_size=args.grid,
                    timeout_s=args.simt_only_timeout,
                )
                env_rec["steps"].append(simt_step)

    summary_path = out_dir / "gate0_batch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print_summary_table(summary)
    print(f"\nSaved summary: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
