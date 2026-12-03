"""Sequential post11 timing trials, trace profiles and per-core PMU collection."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--mode',choices=('bench','cores'),default='bench')
a=p.parse_args()
out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
root=Path(__file__).resolve().parents[2]
worker=Path(__file__).with_name('benchmark.py')
guard=[sys.executable,str(root/'npu_env/run_npu.py'),'--device','auto','--']
for mask in ('text_image','window'):
    env=os.environ.copy()
    env.update(MAX_JOBS='4',TORCHINDUCTOR_COMPILE_THREADS='4',
               TRITON_CACHE_DIR=str(out/'cache'/mask/'triton'),
               TORCHINDUCTOR_CACHE_DIR=str(out/'cache'/mask/'inductor'))
    for seed in (range(3) if a.mode=='bench' else (0,)):
        name=f'{mask}-seed{seed}' if a.mode=='bench' else mask+'-cores'
        dest=out if a.mode=='bench' else out/'cores'/mask
        dest.mkdir(parents=True,exist_ok=True)
        result=dest/(name+'.json') if a.mode=='bench' else dest/'case.json'
        if result.exists():raise RuntimeError(f'Refusing to overwrite {result}')
        app=[sys.executable,str(worker),'--mask',mask,'--seed',str(seed),'--output',str(result)]
        if a.mode=='bench':
            if seed==0:app+=['--profile']
            command=guard+app
        else:
            app+=['--action','inspect']
            command=guard+['msprof','op','--kernel-name=triton_flex_attention_',
                '--aic-metrics=Occupancy','--launch-count=100','--replay-mode=application',
                '--warm-up=0','--output='+str(dest),'--application='+shlex.join(app)]
        (dest/(name+'.command.txt')).write_text(shlex.join(command)+'\n')
        print('START',name,flush=True)
        with (dest/(name+'.log')).open('w') as log:
            rc=subprocess.call(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        if a.mode=='cores':(dest/'status.json').write_text(json.dumps({'exit_code':rc})+'\n')
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps({'name':name,'exit_code':rc})+'\n')
        print('END',name,rc,flush=True)
        if rc:sys.exit(rc)
