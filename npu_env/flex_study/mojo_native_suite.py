"""Run paired Mojo mask-builder trials sequentially on freshly checked cards."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
root=Path(__file__).resolve().parents[2]
for mask in ('text_image','window'):
    for seed in range(3):
        name=f'{mask}-seed{seed}';result=out/(name+'.json')
        if result.exists():raise RuntimeError(f'Refusing overwrite: {result}')
        env=os.environ.copy();env.update(MAX_JOBS='4',TORCHINDUCTOR_COMPILE_THREADS='4',OMP_NUM_THREADS='4',
            TRITON_CACHE_DIR=str(out/'cache'/mask/'triton'),TORCHINDUCTOR_CACHE_DIR=str(out/'cache'/mask/'inductor'))
        cmd=[sys.executable,str(root/'npu_env/run_npu.py'),'--device','auto','--',sys.executable,
             str(Path(__file__).with_name('mojo_native_mask.py')),'--mask',mask,'--seed',str(seed),'--output',str(result)]
        if seed==0:cmd+=['--profile']
        (out/(name+'.command.txt')).write_text(shlex.join(cmd)+'\n')
        print('START',name,flush=True)
        with (out/(name+'.log')).open('w') as log:rc=subprocess.call(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(dict(case=name,exit_code=rc))+'\n')
        print('END',name,rc,flush=True)
        if rc:sys.exit(rc)
