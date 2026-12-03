"""Run one gated workload at a time, resuming only frequency-verified pairs."""
import json
import os
from pathlib import Path
import subprocess
import sys

from export_stage3 import RESULTS, occupancy, pipeline, verified

HERE=Path(__file__).resolve().parent


def accepted(folder, action):
    status=folder/"exit"
    if not status.exists() or status.read_text().strip()!="0":
        return False
    if action=="queue":
        d=json.loads((folder/"attempts.json").read_text())
        return len(d["rows"])==36 and all(verified(row) for row in d["rows"])
    if action=="bench":
        d=json.loads((folder/"case.json").read_text())
        return (len(d["timings"])==24 and all(g["accepted"] for g in d["timings"])
                and len(d["planning"])==6 and all(any(verified(s) for s in g["samples"]) for g in d["planning"]))
    if action=="occupancy":
        rows,cores=occupancy(folder)
        return len(rows)==8 and len(cores)==224 and all(r["mhz"]==1650 for r in rows)
    rows,_=pipeline(folder)
    return len(rows)==8 and all(r["valid_clock"] for r in rows)


def has_pair(label,action):
    for folder in sorted(RESULTS.glob(label+"-*")):
        try:
            if accepted(folder,action):
                return True
        except (OSError,ValueError,KeyError,AssertionError,TypeError) as err:
            print(folder.name,repr(err),flush=True)
    return False


def run(action,index=None):
    label="queue-attempts" if index is None else f"{action}-{index}"
    if has_pair(label,action):
        return True
    script={"bench":"matrix.py","occupancy":"profile_stage3.py","pipeline":"profile_stage3.py",
            "queue":"queue_diagnostics.py"}[action]
    cmd=["bash",str(HERE/"guarded.sh"),label,"python",str(HERE/script)]
    if index is not None:
        cmd.extend([action,str(index)])
    for attempt in range(2):
        env=os.environ.copy()
        if attempt and action=="occupancy":
            env["A5_PROF_REPLAY"]="application"
        print("Starting",label,"attempt",attempt+1,flush=True)
        subprocess.run(cmd,env=env,check=False)
        if has_pair(label,action):
            return True
    return False


if __name__=="__main__":
    missing=[]
    for i in (4,5,6,0,1,2,3,7,8,9,10,11):
        for action in ("bench","pipeline","occupancy"):
            if not run(action,i):
                missing.append((action,i))
        if i==4 and not run("queue"):
            missing.append(("queue",None))
    print("Unverified after scheduled attempts",missing,flush=True)
    sys.exit(bool(missing))
