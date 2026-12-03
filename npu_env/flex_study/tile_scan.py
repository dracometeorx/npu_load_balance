"""Sequential, availability-guarded Inductor tile scan. No Torch imports here."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def configurations():
    yield 'default', (64, 64), (16, 16)
    for m, n in ((128, 128), (128, 64), (64, 128)):
        yield f'f{m}x{n}', (m, n), (16, 16)
    for m, n in ((128, 128), (64, 128), (64, 64), (32, 128), (32, 64), (32, 32)):
        yield f'b{m}x{n}', (64, 64), (m, n)
    # Isolate the two regions of Inductor's combined backward kernel.
    yield 'dq128x128', (64, 64), (16, 16, 128, 128)
    yield 'dkdv128x128', (64, 64), (128, 128, 16, 16)
    # Separately labelled resource-control probe, not part of the fixed-stage sweep.
    yield 'f128x128s1', (128, 128, 1), (16, 16)


def options(forward, backward):
    m1, n1, m2, n2 = (*backward, backward[1], backward[0]) if len(backward) == 2 else backward
    return dict(fwd_BLOCK_M=forward[0], fwd_BLOCK_N=forward[1],
                bwd_BLOCK_M1=m1, bwd_BLOCK_N1=n1, bwd_BLOCK_M2=m2, bwd_BLOCK_N2=n2,
                fwd_num_warps=4, fwd_num_stages=forward[2] if len(forward) == 3 else 3,
                bwd_num_warps=4, bwd_num_stages=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--mask', action='append', choices=('text_image', 'window', 'video'))
    parser.add_argument('--configuration', action='append')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--length', type=int, default=4096)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--metrics', default='PipeUtilization', choices=('PipeUtilization', 'ArithmeticUtilization'))
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'manifest.jsonl'
    failed = False
    for mask in args.mask or ('text_image', 'window', 'video'):
        for name, forward, backward in configurations():
            if args.configuration and name not in args.configuration:
                continue
            identity = f'{name}_{mask}_L{args.length}_seed{args.seed}_{args.metrics}'
            result = output / (identity + '.json')
            if args.resume and result.exists() and json.loads(result.read_text()).get('status') in ('passed', 'failed', 'timeout'):
                continue
            env = os.environ.copy()
            cache = output / 'cache' / f'{name}_{mask}_L{args.length}'
            env.update(MAX_JOBS='4', TORCHINDUCTOR_COMPILE_THREADS='4',
                       TRITON_CACHE_DIR=str(cache / 'triton'), TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'))
            command = [sys.executable, str(root / 'npu_env/run_npu.py'), '--device', args.device, '--',
                       sys.executable, str(Path(__file__).with_name('worker.py')), '--backend', 'inductor',
                       '--action', 'profile', '--mask', mask, '--length', str(args.length), '--seed', str(args.seed),
                       '--kernel-options', json.dumps(options(forward, backward)), '--profile-repeats', str(args.repeats),
                       '--profile-metrics', args.metrics, '--output', str(result)]
            start = time.time()
            print('START', identity, flush=True)
            with (output / (identity + '.log')).open('w') as log:
                process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = process.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    rc = 124
            status = 'passed' if rc == 0 else 'pending_availability' if rc == 75 else 'timeout' if rc == 124 else 'failed'
            if rc != 0:
                record = json.loads(result.read_text()) if result.exists() else {}
                record.update(status=status, exit_code=rc)
                result.write_text(json.dumps(record, indent=2) + '\n')
            event = dict(identity=identity, forward=forward, backward=backward, options=options(forward, backward),
                         status=status, exit_code=rc, elapsed_s=time.time() - start)
            with manifest.open('a') as log:
                log.write(json.dumps(event) + '\n')
            print('END', identity, status, round(event['elapsed_s'], 1), flush=True)
            failed |= rc != 0
            if rc == 75:
                return 75
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
