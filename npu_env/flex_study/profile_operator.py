"""Guarded single-operator hardware profiling, separate from latency benchmarks."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--backend",choices=("mojo","mojo-rr","inductor"),default="mojo")
p.add_argument("--kernel",default="flex_attention_kernel")
p.add_argument("--metrics",default="BasicInfo")
p.add_argument("--launch-count",type=int,default=1)
p.add_argument("--mask",default="text_image")
p.add_argument("--length",type=int,default=4096)
p.add_argument("--output",type=Path,required=True)
args=p.parse_args()
if not 1 <= args.launch_count <= 5000:
    p.error("--launch-count must be between 1 and 5000")
args.output=args.output.resolve()
args.output.mkdir(parents=True,exist_ok=True)
root=Path(__file__).resolve().parents[2]
env=os.environ.copy()
env.update(MAX_JOBS="4",TORCHINDUCTOR_COMPILE_THREADS="4")
cache=root/"logs/flex-study/cache"/args.backend
env["TRITON_CACHE_DIR"]=str(cache/"triton")
env["TORCHINDUCTOR_CACHE_DIR"]=str(cache/"inductor")
application=[sys.executable,str(Path(__file__).with_name("worker.py")),"--backend",args.backend,
             "--action","inspect","--mask",args.mask,"--length",str(args.length),"--output",str(args.output/"case.json")]
cmd=[sys.executable,str(root/"npu_env/run_npu.py"),"--device","auto","--",
     "msprof","op","--kernel-name="+args.kernel,"--aic-metrics="+args.metrics,
     "--launch-count="+str(args.launch_count),"--replay-mode=application","--warm-up=0","--output="+str(args.output),
     "--application="+shlex.join(application)]
(args.output/"command.txt").write_text(shlex.join(cmd)+"\n")
(args.output/"status.json").write_text(json.dumps({"status":"running","kernel":args.kernel,"metrics":args.metrics,
                                                 "launch_count":args.launch_count},indent=2)+"\n")
with (args.output/"command.log").open("w") as f:
    result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
(args.output/"status.json").write_text(json.dumps({"exit_code":result.returncode,"kernel":args.kernel,"metrics":args.metrics,"launch_count":args.launch_count},indent=2)+"\n")
print(args.output,result.returncode)
sys.exit(result.returncode)
