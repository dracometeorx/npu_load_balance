"""Publish the final archive after validating second-stage device exports."""
import fcntl
import json
import os
import shutil
import time

from appendix import appendix
from cases import OUT, write
from check_phase2 import check
from run_detached import FINAL, HERE, LOGS
from snapshot import pack


def seal():
    with (LOGS/"supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        appendix()
        coverage=check()
        pending=[r["path"] for r in coverage["rows"] if not r["complete"]]
        if pending:
            raise RuntimeError(f"Incomplete device evidence: {pending}")
        original=json.loads((OUT/"run_status.json").read_text())
        assert original["phase1_variants"]==original["expected_variants"]
        gaps=coverage["validation_failures"]
        status="complete_with_gaps" if gaps else "complete"
        source=OUT/"environment"/"harness"
        for path in HERE.glob("*.py"):
            shutil.copy2(path,source/path.name)
        run_id=str(time.time_ns())
        write(OUT/"run_status.json",dict(status=status,phase1_variants=original["phase1_variants"],
              expected_variants=original["expected_variants"],phase2_gaps=gaps,finished_unix=time.time(),
              phase2_measured_arms=coverage["complete"],run_id=run_id,previous_run_id=original["run_id"]))
        temporary=FINAL.with_suffix(".part")
        pack(temporary,True)
        temporary.replace(FINAL)
        write(LOGS/"status.json",dict(status=status,stage="finished",pid=os.getpid(),
              session=os.getsid(0),run_id=run_id,previous_run_id=original["run_id"],
              updated_unix=time.time(),archive=str(FINAL)))
        print("VERIFIED_ARCHIVE",run_id,flush=True)


if __name__=="__main__":
    seal()
