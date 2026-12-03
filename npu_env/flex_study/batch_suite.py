"""Batch same-backend cases in sequential guarded jobs; never parallelize NPUs."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from suite import BACKENDS, cases, case_id

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--stage", choices=("validation","benchmark","tails","profile"), required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--device", default="auto")
parser.add_argument("--timeout", type=int, default=7200,
                    help="seconds per backend/seed batch; long-sequence backward cases can take over 30 minutes")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--backend", choices=BACKENDS, action="append")
parser.add_argument("--seed", type=int, action="append")
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
args.output = args.output.resolve()
args.output.mkdir(parents=True,exist_ok=True)
matrix = [c for c in cases(args.stage)
          if (not args.backend or c["backend"] in args.backend)
          and (not args.seed or c["seed"] in args.seed)]
any_failed = False
lengths = sorted({c["length"] for c in matrix}) if args.stage == "benchmark" else [None]
groups = ((seed,length,backend) for length in lengths
          for seed in sorted({c["seed"] for c in matrix})
          for backend in BACKENDS[::1 if seed%2==0 else -1])
for seed,length,backend in groups:
    jobs=[]
    for c in matrix:
        if c["seed"]!=seed or c["backend"]!=backend or (length is not None and c["length"]!=length):
            continue
        out=args.output/(case_id(c)+".json")
        if args.resume and out.exists() and json.loads(out.read_text()).get("status")=="passed":
            continue
        jobs.append({"case":c,"output":str(out)})
    if not jobs:
        continue
    name=f"batch-{args.stage}-{backend}-seed{seed}" + (f"-length{length}" if length is not None else "")
    jobfile=args.output/(name+".jobs.json")
    jobfile.write_text(json.dumps(jobs,indent=2)+"\n")
    env=os.environ.copy()
    env.update(MAX_JOBS="4",TORCHINDUCTOR_COMPILE_THREADS="4")
    env["TRITON_CACHE_DIR"]=str(args.output/"cache"/backend/"triton")
    env["TORCHINDUCTOR_CACHE_DIR"]=str(args.output/"cache"/backend/"inductor")
    cmd=[sys.executable,str(root/"npu_env/run_npu.py"),"--device",args.device,"--",
         sys.executable,str(Path(__file__).with_name("batch_worker.py")),str(jobfile)]
    print("BATCH_START",name,"cases",len(jobs),flush=True)
    start=time.time()
    with (args.output/(name+".log")).open("w") as f:
        process=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        try:
            rc=process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait()
            rc=124
    outcomes=[]
    for job in jobs:
        path=Path(job["output"])
        r=json.loads(path.read_text()) if path.exists() else {"case":job["case"]}
        if r.get("status") not in ("passed","failed"):
            r["status"]=("pending_availability" if rc==75 else
                         "timeout" if rc==124 and r.get("status")=="running" else "not_run")
            r["batch_exit_code"]=rc
            r["batch_log"]=name+".log"
            path.write_text(json.dumps(r,indent=2)+"\n")
        outcomes.append(r["status"])
    print("BATCH_END",name,"elapsed_s",round(time.time()-start,1),{s:outcomes.count(s) for s in set(outcomes)},flush=True)
    any_failed = any_failed or any(s != "passed" for s in outcomes)
    if rc:
        sys.exit(rc)
sys.exit(1 if any_failed else 0)
