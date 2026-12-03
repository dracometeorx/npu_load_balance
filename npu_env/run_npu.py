"""Check npu-smi before launching on one idle, healthy, process-free NPU.

This is an availability snapshot, not a cluster-wide device reservation.
The advisory lock coordinates only invocations using this project directory.
Unknown npu-smi output is rejected rather than assumed to be safe.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def available_devices(output):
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
                    raise ValueError("Unrecognized NPU process row")
                cards[card]["busy"] = True
                process_evidence.add(card)
            continue
        if len(columns) == 4 and columns[0].isdigit():
            current = int(columns[0])
            thermal = re.fullmatch(r"\S+\s+(\d+)\s+\d+\s*/\s*\d+", columns[3])
            if not thermal:
                raise ValueError("Unrecognized NPU temperature row")
            cards[current] = {"health": columns[2], "temperature": int(thermal[1]),
                              "busy": False, "util": None, "memory": None}
        elif len(columns) == 4 and current is not None and not columns[0] and not columns[1] and re.match(r"[0-9A-Fa-f]{4}:", columns[2]):
            metrics = re.fullmatch(r"(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", columns[3])
            if not metrics:
                raise ValueError("Unrecognized NPU utilization/memory row")
            cards[current]["util"] = int(metrics[1])
            cards[current]["memory"] = (int(metrics[2]), int(metrics[3]))
    if not cards or not process_section or process_evidence != set(cards):
        raise ValueError("Missing device or process information in npu-smi output")
    if any(c["util"] is None or c["memory"] is None for c in cards.values()):
        raise ValueError("Incomplete device metrics")
    eligible = [i for i, c in cards.items()
                if c["health"] == "OK" and c["util"] == 0 and not c["busy"]
                and c["memory"][0] < c["memory"][1] * 0.10]
    # Prefer a cooler eligible card, without weakening any availability check.
    # This reduces starting-temperature bias; it does not lock active clocks.
    return sorted(eligible, key=lambda i: (cards[i]["temperature"], i))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="physical NPU ID or auto")
    parser.add_argument("--check", action="store_true", help="only report available cards")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.check and not command:
        parser.error("supply a command after --, or use --check")
    lock_path = Path(__file__).resolve().parent.parent / "cache" / "npu-launch.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, check=True)
        print(status.stdout, flush=True)
        if status.stderr:
            print(status.stderr, file=sys.stderr)
        available = available_devices(status.stdout)
        retry_after = json.loads(os.environ.get("NPU_PREFLIGHT_RETRY_AFTER", "{}"))
        held = [i for i in available if time.time() < float(retry_after.get(str(i), 0))]
        if held:
            print(f"Skipping physical NPUs with recent device initialization failures: {held}", flush=True)
            available = [i for i in available if i not in held]
        print(f"Available physical NPU IDs: {available}", flush=True)
        if args.check:
            return 0 if available else 75
        if args.device == "auto":
            selected = available[0] if available else None
        else:
            selected = int(args.device)
        if selected not in available:
            print("No requested card is available; workload was NOT started.", file=sys.stderr)
            return 75
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(selected)
        # Physical selection is controlled above; scripts use logical npu:0.
        env["ASCEND_DEVICE_ID"] = "0"
        env["MAX_JOBS"] = "4"
        env["TORCHINDUCTOR_COMPILE_THREADS"] = "4"
        env["NPU_PREFLIGHT_DEVICE"] = str(selected)
        print(f"Launching on physical NPU {selected} (logical npu:0)", flush=True)
        return subprocess.call(command, env=env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"NPU preflight failed; workload was NOT started: {exc}", file=sys.stderr)
        sys.exit(75)
