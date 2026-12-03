"""Sequentially validate original failures or all-128 tiles at 4096 tokens."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

CASES = {
    "b128_text_image": ("text_image", 64, 128),
    "b128_window": ("window", 64, 128),
    "f128_window": ("window", 128, 16),
    "all128_text_image": ("text_image", 128, 128),
    "all128_window": ("window", 128, 128),
}
DEFAULT_CASES = ("b128_text_image", "b128_window", "f128_window")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--mask-out", choices=("on", "off"), default="on")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    events = []
    for name in args.case or DEFAULT_CASES:
        mask, forward, backward = CASES[name]
        identity = name + "_maskout_" + args.mask_out
        result_path = output / (identity + ".json")
        if result_path.exists():
            raise RuntimeError(f"Refusing to overwrite existing result: {result_path}")
        # post11's config generator reads unprefixed names in both mask routes.
        options = {"BLOCK_M": forward, "BLOCK_N": forward,
                   **{f"BLOCK_{axis}{region}": backward for region in (1, 2) for axis in ("M", "N")}}
        env = os.environ.copy()
        env.update(MAX_JOBS="4", TORCHINDUCTOR_COMPILE_THREADS="4",
                   TRITON_CACHE_DIR=str(output / "cache" / identity / "triton"),
                   TORCHINDUCTOR_CACHE_DIR=str(output / "cache" / identity / "inductor"))
        command = [sys.executable, str(root / "npu_env/run_npu.py"), "--device", "auto", "--",
                   sys.executable, str(root / "npu_env/validate_flex_runtime.py"), str(result_path),
                   "--length", "4096", "--q-heads", "16", "--kv-heads", "8", "--head-dim", "128",
                   "--seed", "0", "--mask", mask, "--mask-out", args.mask_out,
                   "--kernel-options", json.dumps(options)]
        print("START", identity, flush=True)
        start = time.time()
        with (output / (identity + ".log")).open("w") as stream:
            process = subprocess.Popen(command, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = process.wait(timeout=900)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                rc = 124
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        if rc:
            result["status"] = "pending_availability" if rc == 75 else "timeout" if rc == 124 else "failed"
        result.update(exit_code=rc, identity=identity, kernel_options=options)
        result_path.write_text(json.dumps(result, indent=2) + "\n")
        event = {"case": identity, "status": result.get("status"), "exit_code": rc,
                 "elapsed_s": time.time()-start, "options": options}
        events.append(event)
        with (output / "runs.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        print("END", identity, result.get("status"), flush=True)
        if rc == 75:
            return 75
    return int(any(e["exit_code"] for e in events))


if __name__ == "__main__":
    sys.exit(main())
