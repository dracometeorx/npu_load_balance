"""CPU-only audit of tile overrides, correctness, and saved pipeline profiles."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from analyze_efficiency import count, HEADS, DIM, PEAK_TFLOPS
from analyze_traces import phase


def source_audit(directory, options):
    expected = {key[4:]: value for key, value in options.items() if 'BLOCK_' in key}
    observed = {key: set() for key in expected}
    evidence = []
    for path in sorted(directory.rglob('*.py')):
        source = path.read_text()
        found = {}
        for key in expected:
            values = {int(v) for v in re.findall(r'\b' + key + r'\s*:\s*tl\.constexpr\s*=\s*(\d+)', source)}
            if values:
                observed[key].update(values)
                found[key] = sorted(values)
        if found:
            evidence.append(dict(path=str(path.relative_to(directory)), sha256=hashlib.sha256(source.encode()).hexdigest(), constants=found))
    assert all(observed[key] == {value} for key, value in expected.items()), (expected, observed)
    return dict(expected=expected, observed={k: sorted(v) for k, v in observed.items()}, files=evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    records, errors = [], []
    counts = {}
    for path in sorted(root.glob('*_seed*_*.json')):
        result = json.loads(path.read_text())
        if result.get('status') != 'passed':
            diagnostic = result.get('error') or ''
            ub = sorted(set(re.findall(r'ub overflow, requires (\d+) bits while (\d+) bits available', diagnostic)))
            errors.append(dict(case=path.name, status=result.get('status'), error=diagnostic[:400],
                               memory_planning_failure='PlanMemory Failed' in diagnostic,
                               vector_transfer_rank_failure='permutation_map with result dims of the same rank' in diagnostic,
                               ub_requirements=[dict(required_bits=int(a), available_bits=int(b),
                                                     required_kib=int(a)/8192, available_kib=int(b)/8192) for a,b in ub]))
            continue
        case = result['case']
        assert case['q_heads'] == HEADS and case['kv_heads'] == 8
        assert result['environment']['MAX_JOBS'] == result['environment']['TORCHINDUCTOR_COMPILE_THREADS'] == '4'
        assert int(result['environment']['properties']['num_aicore']) == 28
        assert len(result['correctness']) == 3
        assert all(check['close'] and check['finite'] for v in result['correctness'] for check in v['checks'].values())
        key = (case['mask'], case['length'])
        if key not in counts:
            counts[key] = [count(*key, v) for v in range(3)]
        variants = counts[key]
        for v in range(3):
            saved = result['scheduling'] if v == 0 else result['correctness'][v]['scheduling']
            assert all(saved[k] == variants[v][k] for k in ('q_full', 'q_partial'))
        name = path.name.split('_')[0]
        cache = root / 'cache' / f"{name}_{case['mask']}_L{case['length']}" / 'inductor'
        audit = source_audit(cache, result['kernel_options'])
        compiled_metadata = []
        fields = ('name', 'target', 'num_warps', 'num_stages', 'parallel_mode', 'force_simt_template',
                  'enable_dynamic_cv_pipeline', 'multibuffer', 'intra_cache_num', 'inter_cache_num',
                  'enable_auto_bind_sub_block', 'workspace_size', 'shared_mem_dynamic_size')
        for metadata_path in sorted(cache.with_name('triton').rglob('*.json')):
            try:
                metadata = json.loads(metadata_path.read_text())
            except (ValueError, OSError):
                continue
            if isinstance(metadata, dict) and phase(metadata.get('name', '')):
                compiled_metadata.append({k:metadata.get(k) for k in fields})
        assert {phase(m['name']) for m in compiled_metadata} == {'forward', 'backward combined'}
        for m in compiled_metadata:
            prefix = 'fwd_' if phase(m['name']) == 'forward' else 'bwd_'
            for setting in ('num_warps', 'num_stages'):
                assert m[setting] == result['kernel_options'][prefix + setting]
        exports = list((root / (path.stem + '_profile')).glob('*/ASCEND_PROFILER_OUTPUT/kernel_details.csv'))
        assert len(exports) == 1, (path, exports)
        kernels = list(csv.DictReader(exports[0].open()))
        measured = {}
        for label, factor in (('forward', 4), ('backward combined', 8)):
            rows = [r for r in kernels if phase(r['Name']) == label]
            assert len(rows) == 3 * case['profile_repeats'], (path, label, len(rows))
            assert all(r['Device_id'] == result['environment']['physical_device'] for r in rows)
            durations = [float(r['Duration(us)']) for r in rows]
            assert all(math.isfinite(t) and t > 0 for t in durations)
            flops = [factor * HEADS * DIM * variants[i % 3]['useful_pairs_per_head'] for i in range(len(rows))]
            tflops = sum(flops) / sum(durations) / 1e6
            counters = {}
            for field in ('aic_mac_ratio', 'aiv_vec_ratio', 'aic_mte1_ratio', 'aic_mte2_ratio',
                          'aic_mte3_ratio', 'aic_fixpipe_ratio', 'aic_scalar_ratio', 'aiv_scalar_ratio',
                          'aiv_mte2_ratio', 'aiv_mte3_ratio', 'cube_utilization(%)', 'aic_cube_fops'):
                values = []
                for row in rows:
                    try:
                        values.append(float(row[field]))
                    except (ValueError, KeyError):
                        pass
                if values:
                    counters[field] = dict(values=values, median=median(values))
            if case['profile_metrics'] == 'PipeUtilization':
                for field in ('aic_mac_ratio', 'aiv_vec_ratio', 'aic_mte1_ratio', 'aic_mte2_ratio'):
                    values = counters[field]['values']
                    assert len(values) == len(rows) and all(math.isfinite(v) and 0 <= v <= 1 for v in values)
            per_variant = []
            for v in range(3):
                times = durations[v::3]
                per_variant.append(dict(version=v, duration_us=times, median_us=median(times),
                                        mfu_percent=100 * flops[v] / median(times) / 1e6 / PEAK_TFLOPS))
            repeat_mfu = [100 * sum(flops[i:i+3]) / sum(durations[i:i+3]) / 1e6 / PEAK_TFLOPS
                          for i in range(0, len(rows), 3)]
            measured[label] = dict(duration_us=durations, median_us=median(durations),
                                   useful_tflops=tflops, mfu_percent=100 * tflops / PEAK_TFLOPS,
                                   repeat_mfu_percent=repeat_mfu,
                                   variants=per_variant, counters=counters, raw_rows=rows)
        records.append(dict(case_file=path.name, configuration=name, mask=case['mask'], length=case['length'],
                            seed=case['seed'], metrics=case['profile_metrics'],
                            device=result['environment']['physical_device'], options=result['kernel_options'],
                            source_audit=audit, compiled_metadata=compiled_metadata, phases=measured,
                            compiler_states=result['compile_states'],
                            telemetry_before=result['environment'].get('telemetry_before'),
                            telemetry_after=result['environment'].get('telemetry_after')))
    output = dict(peak_tflops=PEAK_TFLOPS,
                  accounting='Useful mask-aware attention matmul only. Forward=4*Hq*D*E; backward=8*Hq*D*E. '
                             'MFU is total FLOPs / total profiled main-kernel time / nominal BF16 Cube peak. '
                             'Excludes CPU, mask build, auxiliary kernels and compilation. Three mask variants repeat cyclically. '
                             'Pipeline counters are cycle fractions, not MFU; ratios can overlap. No clock locking.',
                  records=records, unsuccessful=errors)
    (root / 'tile_summary.json').write_text(json.dumps(output, indent=2) + '\n')
    columns = ['configuration', 'mask', 'seed', 'device', 'phase', 'median_us', 'useful_tflops', 'mfu_percent',
               'aic_mac_ratio', 'aiv_vec_ratio', 'aic_mte1_ratio', 'aic_mte2_ratio', 'aic_fixpipe_ratio']
    with (root / 'tile_summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for r in records:
            for label, p in r['phases'].items():
                row = {k: r[k] for k in ('configuration', 'mask', 'seed', 'device')}
                row.update(phase=label, **{k:p[k] for k in ('median_us', 'useful_tflops', 'mfu_percent')})
                row.update({k:p['counters'].get(k, {}).get('median', '') for k in columns[8:]})
                writer.writerow(row)
    print(json.dumps(dict(validated=len(records), other_statuses=dict(Counter(e['status'] for e in errors)))))


if __name__ == '__main__':
    main()
