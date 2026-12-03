"""CPU-only, mask-aware attention FLOP accounting for saved experiment results.

No Torch import and no device work. MFU here means useful attention matmul FLOPs
divided by elapsed time and a reference BF16 Cube peak, not whole-model MFU.
"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from masks import MASKS, mask_callback

ROOT = Path(__file__).resolve().parent / "results"
PEAK_TFLOPS = 378.0  # Official 950PR 28-Cube BF16 reference, not measured GEMM.
HEADS, DIM, BLOCK = 16, 128, 128


def metadata(length, version):
    cut = max(1, min(length - 1, length // 2 + (version % 3 - 1) * max(1, length // 11)))
    image_start = max(1, length // 13 + (version % 3) * max(1, length // 31))
    image_end = max(image_start + 1, length // 3 - (version % 2) * max(1, length // 17))
    width = max(1, length // (5 + version % 3))
    starts = [cut if q >= cut else 0 for q in range(length)]
    data = dict(segment=[int(q >= cut) for q in range(length)], start=starts,
                modality=[int(q >= cut) + 1 if image_start <= q - starts[q] < image_end else -1
                          for q in range(length)],
                frame=[(q - starts[q]) // width for q in range(length)],
                window=max(1, length // (4 + version % 3)))
    return data, cut, image_start, image_end, width


def intervals(strategy, length, version):
    data, cut, image_start, image_end, width = metadata(length, version)
    for q in range(length):
        start = data['start'][q]
        end = cut if q < cut else length
        image = (start + image_start, min(end, start + image_end))
        if strategy == 'causal':
            spans = [(0, q + 1)]
        elif strategy == 'window':
            spans = [(max(0, q - data['window']), q + 1)]
        elif strategy == 'text_image':
            spans = [(max(start, q - data['window']), q + 1), (start, min(start + 4, q + 1))]
            if data['modality'][q] > 0:
                spans.append(image)
        elif strategy == 'cross':
            spans = [(0, q + 1)]
            if data['modality'][q] > 0:
                spans.append(image)
        elif strategy == 'video':
            spans = [(start, min(end, start + ((q - start) // width + 1) * width))]
        else:
            raise ValueError(strategy)
        merged = []
        for lo, hi in sorted(spans):
            if lo >= hi:
                continue
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            else:
                merged.append((lo, hi))
        yield merged


def count(strategy, length, version):
    cells = defaultdict(int)
    for q, spans in enumerate(intervals(strategy, length, version)):
        for lo, hi in spans:
            for kb in range(lo // BLOCK, (hi - 1) // BLOCK + 1):
                cells[q // BLOCK, kb] += min(hi, (kb + 1) * BLOCK) - max(lo, kb * BLOCK)
    partial, full = [0] * (length // BLOCK), [0] * (length // BLOCK)
    for (qb, _), n in cells.items():
        (full if n == BLOCK * BLOCK else partial)[qb] += 1
    return dict(useful_pairs_per_head=sum(cells.values()), tile_pairs_per_head=len(cells) * BLOCK * BLOCK,
                q_partial=partial, q_full=full)


def validate_oracle():
    # Compare interval algebra to the actual benchmark callback, including edges.
    for length in (31, 128, 257):
        for version in range(3):
            data = metadata(length, version)[0]
            for strategy in MASKS:
                rule = mask_callback(strategy, data)
                for q, spans in enumerate(intervals(strategy, length, version)):
                    for k in range(length):
                        assert any(lo <= k < hi for lo, hi in spans) == bool(rule(0, 0, q, k))


def rate(flops, duration_us):
    tflops = sum(flops) / sum(duration_us) / 1e6
    return dict(tflops=tflops, reference_peak_percent=100 * tflops / PEAK_TFLOPS,
                total_duration_us=sum(duration_us))


def main():
    validate_oracle()
    counts = {}
    validated = 0
    for length in (4096, 16384):
        for strategy in MASKS:
            variants = [count(strategy, length, v) for v in range(3)]
            counts[f'{strategy}/{length}'] = variants
            # Validate every saved implementation's sparse block metadata.
            for backend in ('inductor', 'mojo', 'mojo-rr'):
                path = ROOT / f'backend-{backend}_action-bench_mask-{strategy}_length-{length}_seed-0_mode-fresh_reuse-1.json'
                record = json.loads(path.read_text())
                for v, expected in enumerate(variants):
                    saved = record['scheduling'] if v == 0 else record['correctness'][v]['scheduling']
                    for key in ('q_partial', 'q_full'):
                        assert expected[key] == saved[key], (path.name, v, key)
                    validated += 1
    profiles = []
    for record in json.loads((ROOT / 'trace_summary.json').read_text()):
        case = record['case']
        variants = counts[f"{case['mask']}/{case['length']}"]
        kernels = record['kernels']
        forward = kernels['forward']['duration_us']
        backward = [sum(value['duration_us'][i] for key, value in kernels.items() if key.startswith('backward'))
                    for i in range(3)]
        phases = {}
        for phase, times, useful_factor, executed_factor in (
                ('forward', forward, 4, 4), ('backward', backward, 8, 14),
                ('training_attention_kernels', [f + b for f, b in zip(forward, backward)], 12, 18)):
            phases[phase] = dict(
                useful=rate([useful_factor * HEADS * DIM * v['useful_pairs_per_head'] for v in variants], times),
                source_tile_estimate=rate([executed_factor * HEADS * DIM * v['tile_pairs_per_head'] for v in variants], times))
        profiles.append(dict(backend=case['backend'], mask=case['mask'], length=case['length'],
                             physical_device=record['physical_device'], phases=phases))
    e2e = []
    for backend in ('inductor', 'mojo', 'mojo-rr'):
        for length in (4096, 16384):
            for strategy in MASKS:
                variants = counts[f'{strategy}/{length}']
                for reuse in (1, 4, 16):
                    trials = []
                    for seed in range(3):
                        path = ROOT / f'backend-{backend}_action-bench_mask-{strategy}_length-{length}_seed-{seed}_mode-fresh_reuse-{reuse}.json'
                        record = json.loads(path.read_text())
                        times = record['timing']['samples_ms']
                        flops = [12 * HEADS * DIM * variants[i % 3]['useful_pairs_per_head'] for i in range(len(times))]
                        trials.append(rate(flops, [t * 1000 for t in times]))
                    e2e.append(dict(backend=backend, length=length, mask=strategy, reuse=reuse,
                                    trials=trials, median_trial_mfu_percent=median(t['reference_peak_percent'] for t in trials)))
    output = dict(reference_peak_tflops=PEAK_TFLOPS,
                  peak_source='https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/昇腾950%20NPU架构白皮书.pdf',
                  geometry=dict(batch=1, q_heads=HEADS, kv_heads=8, dim=DIM, dtype='bf16'),
                  accounting='Useful matmul only: forward 4*H*D*E, backward 8*H*D*E. '
                             'Source tile estimate: forward 4*H*D*E_tile, backward 14*H*D*E_tile '
                             '(separate dQ and dKdV recompute QK and dP). Not PMU-measured HFU. '
                             'Profiles aggregate FLOPs/time across three different mask versions; exclude auxiliary kernels and CPU. '
                             'E2E uses all timed samples including outliers, fresh mask, CPU scheduling, dispatch and synchronization; '
                             'excludes compilation and initial input/metadata staging. Peak is nominal, clocks not locked.',
                  validation=dict(scalar_callback_oracle=True, saved_sparse_metadata_cases=validated),
                  counts=counts, profiles=profiles, e2e=e2e)
    destination = ROOT / 'efficiency_analysis.json'
    destination.write_text(json.dumps(output, indent=2) + '\n')
    print(destination)
    for p in profiles:
        print(p['backend'], p['mask'], {k: round(v['useful']['reference_peak_percent'], 4) for k, v in p['phases'].items()})


if __name__ == '__main__':
    main()
