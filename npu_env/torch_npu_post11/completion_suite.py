"""Resume missing post11 coverage; preflight every case, never parallel NPUs."""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'flex_study'))
from suite import cases, case_id
from tile_scan import configurations, options

ALL128 = {k: 128 for k in ('BLOCK_M','BLOCK_N','BLOCK_M1','BLOCK_N1','BLOCK_M2','BLOCK_N2')}
ROOT = Path(__file__).resolve().parents[2]


def plan():
    jobs = []
    reused = []
    for stage in ('validation', 'compiler', 'benchmark', 'tails', 'profile'):
        for c in cases(stage):
            if c['backend'] != 'inductor':
                continue
            if (stage == 'benchmark' and c['length'] == 4096 and c['reuse'] == 1
                    and c['mask'] in ('text_image', 'window')) or (stage == 'profile' and c['mask'] in ('text_image', 'window')):
                source = ROOT / 'npu_env/torch_npu_post11/results/performance' / f"{c['mask']}-seed{c['seed']}.json"
                r = json.loads(source.read_text())
                assert r['status'] == 'passed' and r['versions']['torch-npu'] == '2.7.1.post11'
                reused.append(dict(stage=stage, case=c, source=str(source.relative_to(ROOT)),
                                   note='Existing CPU-reference all128 run; staged-metadata scope used for historical comparison.'))
                continue
            cache = f"{stage}-{c['mask']}-L{c['length']}"
            if stage == 'compiler': cache += '-' + c['mode']
            jobs.append(dict(id=case_id(c), stage=stage, case=dict(c, kernel_options=ALL128), cache=cache))
    for mask in ('text_image', 'window', 'video'):
        for name, fwd, bwd in configurations():
            if name == 'f128x128s1':
                continue  # post11 generator fixes stages=2; old stage-one probe is inapplicable.
            opts = {k[4:]: v for k, v in options(fwd, bwd).items() if 'BLOCK_' in k}
            identity = f'tile-{name}-{mask}-L4096'
            c = dict(backend='inductor', action='profile', mask=mask, length=4096, seed=0,
                     mode='fresh', kernel_options=opts, profile_repeats=3)
            jobs.append(dict(id=identity, stage='tiles', case=c, cache=identity))
    return dict(jobs=jobs, reused=reused, software='torch-npu 2.7.1.post11; CANN 9.1.0; mask_out=True',
                tile_policy='All128 main matrix. Tile sweep retains original tile shapes with post11 fixed two stages/four warps; f128x128s1 has no distinct meaning and is not silently relabelled.',
                existing_core_profiles='results/performance/cores: both all128 4096 text/image and window, three variants each, already complete')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', action='append', choices=('validation','compiler','benchmark','tails','profile','tiles'))
    p.add_argument('--resume', action='store_true')
    p.add_argument('--list', action='store_true')
    p.add_argument('--timeout', type=int, default=1200)
    p.add_argument('--limit', type=int)
    a=p.parse_args(); out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    manifest=plan();(out/'plan.json').write_text(json.dumps(manifest,indent=2)+'\n')
    jobs=[j for j in manifest['jobs'] if not a.stage or j['stage'] in a.stage]
    if a.limit:jobs=jobs[:a.limit]
    if a.list:
        print(json.dumps({s:sum(j['stage']==s for j in jobs) for s in dict.fromkeys(j['stage'] for j in jobs)},indent=2));return 0
    failures=0
    for job in jobs:
        result=out/(job['id']+'.json')
        if result.exists():
            if not a.resume:raise RuntimeError(f'Refusing overwrite: {result}')
            status=json.loads(result.read_text()).get('status')
            if status in ('passed','failed','timeout'):
                failures += status != 'passed';continue
            raise RuntimeError(f'Inspect unfinished record before resuming: {result}')
        # An availability deferral has logs but no result. Preserve its evidence
        # before writing the next attempt under the canonical case name.
        old_logs=[out/(job['id']+suffix) for suffix in ('.log','.command.txt')]
        if any(p.exists() for p in old_logs):
            if not a.resume:raise RuntimeError(f'Previous attempt exists for {job["id"]}; use --resume')
            attempts=out/'attempts';attempts.mkdir(exist_ok=True);stamp=time.time_ns()
            for path in old_logs:
                if path.exists():path.rename(attempts/(str(stamp)+'-'+path.name))
        env=os.environ.copy();cache=out/'cache'/job['cache']
        env.update(MAX_JOBS='4',TORCHINDUCTOR_COMPILE_THREADS='4',OMP_NUM_THREADS='4',
                   TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'))
        if job['stage']=='compiler':env['TORCH_LOGS']='recompiles,guards,output_code'
        cmd=[sys.executable,str(ROOT/'npu_env/run_npu.py'),'--device','auto','--',
             sys.executable,str(Path(__file__).with_name('completion_worker.py')),'--output',str(result)]
        for k,v in job['case'].items():cmd += ['--'+k.replace('_','-'),json.dumps(v) if isinstance(v,dict) else str(v)]
        (out/(job['id']+'.command.txt')).write_text(shlex.join(cmd)+'\n')
        print('START',job['id'],flush=True);start=time.time()
        with (out/(job['id']+'.log')).open('w') as log:
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:rc=proc.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                rc=124
        if rc==124:
            r=json.loads(result.read_text()) if result.exists() else dict(case=job['case'])
            r.update(status='timeout',exit_code=rc);result.write_text(json.dumps(r,indent=2)+'\n')
        event=dict(id=job['id'],stage=job['stage'],exit_code=rc,elapsed_s=time.time()-start)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print('END',job['id'],rc,round(event['elapsed_s'],1),flush=True)
        if rc==75:return 75
        if rc and not result.exists():return rc
        failures += rc != 0
    return int(bool(failures))


if __name__=='__main__':sys.exit(main())
