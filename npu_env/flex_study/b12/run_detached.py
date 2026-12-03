"""Run the checkpointed experiment to its export, independently of SSH."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from cases import OUT, ROOT, write

HERE=Path(__file__).resolve().parent
LOGS=ROOT/"logs"/"b12-supervisor"
FINAL=ROOT/"logs"/"b12-complete.tar.gz"


def run():
    LOGS.mkdir(parents=True,exist_ok=True)
    lock=(LOGS/"supervisor.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run_id=str(time.time_ns())
    log_path=LOGS/(run_id+".log")
    controller=dict(pid=os.getpid(),session=os.getsid(0),run_id=run_id,started_unix=time.time(),
                    log=str(log_path),status="running")
    def checkpoint(**changes):
        controller.update(changes,updated_unix=time.time())
        write(LOGS/"status.json",controller)
    try:
        with log_path.open("a",buffering=1) as log:
            for stage,script,args in [
                    ("benchmark","suite.py",["bench"]),("trace","suite.py",["trace"]),
                    ("pmu","suite.py",["pmu"]),("report_and_ablations","finish.py",[])]:
                checkpoint(stage=stage)
                cmd=[sys.executable,"-u",str(HERE/script),*args]
                print(time.time(),stage,cmd,file=log)
                rc=subprocess.call(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                if rc:raise RuntimeError(f"{stage} exited with {rc}; see {log_path}")
            check=json.loads((OUT/"coverage_check.json").read_text())
            from appendix import appendix
            appendix()
            state="complete" if check["complete"]==check["variants"] else "complete_with_gaps"
            work=OUT/"phase2"
            p2=json.loads((work/"decisions.json").read_text())
            gaps=[]
            for name,decision in p2.items():
                if decision["state"]=="证据不足":gaps.append(name+" insufficient evidence")
                if decision["state"]!="已触发":continue
                for arm in json.loads((work/name/"coverage.json").read_text()):
                    if arm.get("status")=="failed":gaps.append(arm["path"]);continue
                    folder=OUT/arm["path"]
                    for path in folder.glob("*.status.json"):
                        if json.loads(path.read_text())["status"]!="passed":gaps.append(str(path.relative_to(OUT)))
            if gaps:state="complete_with_gaps"
            write(OUT/"run_status.json",dict(status=state,phase1_variants=check["complete"],
                expected_variants=check["variants"],phase2_gaps=gaps,finished_unix=time.time(),run_id=run_id))
            checkpoint(stage="archive")
            from snapshot import pack
            temp=FINAL.with_suffix(".part")
            pack(temp,True)
            temp.replace(FINAL)
            checkpoint(stage="finished",status=state,archive=str(FINAL))
    except BaseException:
        error=traceback.format_exc()
        checkpoint(status="interrupted",error=error)
        raise


if __name__=="__main__":run()
