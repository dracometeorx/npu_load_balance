"""One guarded workload, one backend, several cases; preserve backend isolation."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import traceback
import worker

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("jobs", type=Path)
args = parser.parse_args()
jobs = json.loads(args.jobs.read_text())
assert len({job["case"]["backend"] for job in jobs}) == 1
for job in jobs:
    argv = ["--output",job["output"]]
    for k,v in job["case"].items():
        argv.extend(["--"+k.replace("_","-"),str(v)])
    case_args = worker.arguments(argv)
    result = {"status":"running", "case":vars(case_args), "started_unix":time.time(),
              "batch":str(args.jobs), "cache_note":"backend process and compiler caches may be warm from earlier batch cases"}
    worker.save(case_args.output,result)
    print("CASE_START",case_args.output.name,flush=True)
    try:
        worker.main(case_args,result)
    except Exception as exc:
        result.update(status="failed",error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        result["finished_unix"] = time.time()
        worker.save(case_args.output,result)
        print("CASE_END",case_args.output.name,result["status"],flush=True)
    gc.collect()
    if "torch" in sys.modules:
        import torch
        torch.npu.synchronize()
        torch.npu.empty_cache()
