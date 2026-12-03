"""CPU-only analysis of post11 timing, pipeline traces and useful attention MFU."""
import argparse
import ast
import csv
import json
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'flex_study'))
from analyze_efficiency import count, validate_oracle, PEAK_TFLOPS


def kernel_phase(name):
    if 'fwd_mask_out' in name:return 'forward'
    if 'bwd_dq_mask_out' in name:return 'dq'
    if 'bwd_dkdv_mask_out' in name:return 'dkdv'
    if name.startswith('triton_per_'):return 'reduction'
    if any(s in name for s in ('workspace_offsets','workspace_mask_compact','compact_mapping',
                              'compact_offsets','bwd_mask_compact','bwd_mask_pos')):return 'internal_mask'
    return 'other'


def main(root):
    validate_oracle()
    output={'reference_peak_tflops':PEAK_TFLOPS,'mfu_definition':'Useful attention matmul FLOPs / time / nominal BF16 Cube peak. FWD=4*H*D*allowed_pairs; BWD=8*H*D*allowed_pairs. Not whole-model MFU or PMU-measured HFU.','masks':{}}
    for mask in ('text_image','window'):
        trials=[json.loads((root/f'{mask}-seed{i}.json').read_text()) for i in range(3)]
        assert all(t['status']=='passed' and t['timing']['no_recompile_during_timing'] for t in trials)
        allowed=[count(mask,4096,v)['useful_pairs_per_head'] for v in range(3)]
        rec={'trials':[f'{mask}-seed{i}.json' for i in range(3)],'allowed_pairs_per_head':allowed,
             'correctness_checks':sum(len(v['checks']) for t in trials for v in t['correctness']),
             'timing':{},'physical_devices':[t['physical_device'] for t in trials]}
        for name in ('full_e2e_ms','staged_metadata_e2e_ms'):
            vals=[t['timing'][name]['median'] for t in trials]
            rec['timing'][name]={'median_of_trial_medians':st.median(vals),'trial_medians':vals,
                                  'trial_p95':[t['timing'][name]['p95'] for t in trials]}
        rec['components']={k:st.median(t['timing']['components'][k]['median'] for t in trials)
                           for k in trials[0]['timing']['components']}
        rec['e2e_mfu_percent']={}
        for key in ('full_e2e_samples_ms','staged_metadata_samples_ms'):
            rec['e2e_mfu_percent'][key]=[100*sum(12*16*128*allowed[i%3] for i in range(len(t['timing'][key])))/
                (sum(t['timing'][key])*1e9*PEAK_TFLOPS) for t in trials]
        paths=list((root/f'{mask}-seed0_profile').glob('*/ASCEND_PROFILER_OUTPUT/kernel_details.csv'))
        assert len(paths)==1, paths
        export=paths[0].parent
        kernels=list(csv.DictReader(paths[0].open()))
        mask_initializers=set()
        source_notes={}
        for path in sorted((root/'cache'/mask/'inductor').rglob('*.py')):
            if '.debug' in str(path):continue
            text=path.read_text()
            if 'def call(' not in text:continue
            for node in ast.parse(text).body:
                if not (isinstance(node,ast.Assign) and isinstance(node.value,ast.Call)
                        and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='triton'
                        and len(node.value.args)>1 and isinstance(node.value.args[1],ast.Constant)):continue
                name=node.targets[0].id;source=node.value.args[1].value
                if 'tl.full([1], -1, tl.int32)' in source:mask_initializers.add(name)
                if name.startswith('triton_per_'):
                    source_notes[name]={'wrapper':str(path.relative_to(root)),
                                       'reduction_lines':[s.strip() for s in source.splitlines() if 'tl.sum' in s or 'tmp2 = tmp0 * tmp1' in s]}
        rec['reduction_source_evidence']=source_notes
        trace=json.loads((export/'trace_view.json').read_text())
        if isinstance(trace,dict):trace=trace['traceEvents']
        annotations=[e for e in trace if e.get('ph')=='X' and e.get('name','').startswith('post11_')]
        assert len(annotations)==15, len(annotations)
        rows=[]
        for row in kernels:
            start=float(row['Start Time(us)'].strip())
            end=start+float(row['Duration(us)'])
            labels=[e['name'] for e in annotations if float(e['ts'])<=start and end<=float(e['ts'])+float(e['dur'])+1]
            assert len(labels)==1,(row['Name'],labels,start)
            label=labels[0];version=int(label[-1])
            category=kernel_phase(row['Name'])
            if row['Name'] in mask_initializers:category='internal_mask'
            if label.startswith('post11_block_mask'):category='block_mask'
            if label.startswith('post11_h2d'):category='h2d'
            assert row['Device_id']==trials[0]['physical_device']
            rows.append(dict(variant=version,annotation=label,category=category,raw=row))
        rec['device_profile']={}
        for category in ('block_mask','internal_mask','forward','dq','dkdv','reduction','other','h2d'):
            selected=[r for r in rows if r['category']==category]
            times=[sum(float(r['raw']['Duration(us)']) for r in selected if r['variant']==v) for v in range(3)]
            item={'device_sum_us_by_variant':times,'kernel_count':len(selected)}
            if category in ('forward','dq','dkdv'):
                assert all(sum(r['variant']==v for r in selected)==1 for v in range(3)),(category,len(selected))
                item['pipeline']={k:[float(r['raw'][k]) for r in selected] for k in
                    ('aic_mac_ratio','aic_mte1_ratio','aic_mte2_ratio','aic_mte3_ratio','aic_fixpipe_ratio',
                     'aiv_vec_ratio','aiv_mte2_ratio','aiv_mte3_ratio','cube_utilization(%)')}
                item['raw_rows']=[r['raw'] for r in selected]
            rec['device_profile'][category]=item
        d=rec['device_profile']
        f=d['forward']['device_sum_us_by_variant']
        b=[q+k for q,k in zip(d['dq']['device_sum_us_by_variant'],d['dkdv']['device_sum_us_by_variant'])]
        rec['kernel_useful_mfu_percent']={phase:100*factor*16*128*sum(allowed)/(sum(times)*1e6*PEAK_TFLOPS)
            for phase,factor,times in [('forward',4,f),('backward',8,b),('training',12,[x+y for x,y in zip(f,b)])]}
        rec['complete_stage_device_sum_us']={stage:[sum(float(r['raw']['Duration(us)']) for r in rows
            if r['annotation']==f'post11_{stage}_v{v}') for v in range(3)]
            for stage in ('block_mask','forward','backward')}
        rec['complete_stage_useful_mfu_percent']={stage:100*factor*16*128*sum(allowed)/
            (sum(rec['complete_stage_device_sum_us'][stage])*1e6*PEAK_TFLOPS)
            for stage,factor in [('forward',4),('backward',8)]}
        rec['trace_kernel_csv']=str(paths[0].relative_to(root))
        rec['device_profile_note']='kernel_details contains compute tasks; H2D memcpy is not represented by the zero H2D compute-task sum. Synchronized H2D wall time is reported separately. Pipeline trace times are instrumented and must not be added to unprofiled wall-time components.'
        rec['classified_device_kernels']=rows
        output['masks'][mask]=rec
    (root/'analysis.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:{x:v[x] for x in ('timing','components','kernel_useful_mfu_percent')} for k,v in output['masks'].items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    main(p.parse_args().directory)
