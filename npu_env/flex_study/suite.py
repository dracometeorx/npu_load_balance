"""Sequential, availability-checked study runner. No Torch imports in this process."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BACKENDS = ("inductor", "mojo", "mojo-rr")
MASKS = ("causal", "window", "text_image", "cross", "video")


def cases(stage):
    if stage == "smoke":
        for backend in BACKENDS:
            yield dict(backend=backend, action="validate", mask="window", length=512, seed=0, mode="fresh")
    elif stage == "validation":
        for length in (512, 1024):
            for mask in MASKS:
                for seed in range(3):
                    for backend in BACKENDS[::1 if seed % 2 == 0 else -1]:
                        yield dict(backend=backend, action="validate", mask=mask, length=length, seed=seed, mode="fresh")
    elif stage == "compiler":
        for mode in ("fresh", "inplace", "switch", "scalar"):
            for backend in BACKENDS:
                yield dict(backend=backend, action="compile", mask="window" if mode == "scalar" else "text_image",
                           length=1024, seed=0, mode=mode)
    elif stage == "benchmark":
        for length in (4096, 16384):
            for mask in MASKS:
                for reuse in (1, 4, 16):
                    for seed in range(3):
                        for backend in BACKENDS[::1 if seed % 2 == 0 else -1]:
                            yield dict(backend=backend, action="bench", mask=mask, length=length,
                                       seed=seed, mode="fresh", reuse=reuse)
    elif stage == "tails":
        # Observed device: 28 Cube cores. Include original 32-core geometry controls.
        for blocks in (27, 28, 29, 31, 32, 33):
            for seed in range(3):
                for backend in BACKENDS[::1 if seed % 2 == 0 else -1]:
                    yield dict(backend=backend, action="bench", mask="window", length=128*blocks,
                               seed=seed, mode="fresh", q_heads=1, kv_heads=1)
    elif stage == "profile":
        for mask in ("window", "text_image", "video"):
            for backend in BACKENDS:
                yield dict(backend=backend, action="profile", mask=mask, length=4096, seed=0, mode="fresh")


def case_id(case):
    return "_".join(f"{k}-{v}" for k,v in case.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "validation", "compiler", "benchmark", "tails", "profile"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=BACKENDS, action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    planned = [c for c in cases(args.stage) if not args.backend or c["backend"] in args.backend]
    if args.limit:
        planned = planned[:args.limit]
    if args.list:
        print(json.dumps(planned, indent=2))
        return 0
    root = Path(__file__).resolve().parents[2]
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / f"{args.stage}-suite.jsonl"
    any_failed = False
    for case in planned:
        name = case_id(case)
        output = args.output / (name + ".json")
        if args.resume and output.exists() and json.loads(output.read_text()).get("status") == "passed":
            continue
        env = os.environ.copy()
        env.update(MAX_JOBS="4", TORCHINDUCTOR_COMPILE_THREADS="4", TORCHINDUCTOR_NPU_BACKEND="default")
        cache_root = args.output / "cache" / case["backend"]
        if case["action"] == "compile":
            cache_root = args.output / "cache" / name
            env["TORCH_LOGS"] = "recompiles,guards,output_code"
        env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
        command = [sys.executable, str(root / "npu_env/run_npu.py"), "--device", args.device, "--",
                   sys.executable, str(Path(__file__).with_name("worker.py")), "--output", str(output)]
        for key, value in case.items():
            command.extend(["--" + key.replace("_", "-"), str(value)])
        log = args.output / (name + ".log")
        print(f"START {name}", flush=True)
        start = time.time()
        with log.open("w") as stream:
            proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            try:
                rc = proc.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                # Only terminate the process group created for this experiment.
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                rc = 124
        status = "passed" if rc == 0 else "pending_availability" if rc == 75 else "timeout" if rc == 124 else "failed"
        if rc in (75,124):
            record = json.loads(output.read_text()) if output.exists() else {"case": case}
            record.update(status=status, exit_code=rc, log=str(log))
            output.write_text(json.dumps(record, indent=2) + "\n")
        event = dict(case=case, status=status, exit_code=rc, elapsed_s=time.time()-start, log=str(log), output=str(output))
        with manifest.open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        print(f"END {name}: {status} ({event['elapsed_s']:.1f}s)", flush=True)
        any_failed = any_failed or rc != 0
        if rc == 75:
            print("No device available; remaining cases deferred. Resume explicitly after availability changes.", flush=True)
            return 75
    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
