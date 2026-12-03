"""Read-only npu-smi sampling. No device context, launcher lock, or workload."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import sys
import time

from importlib.util import module_from_spec, spec_from_file_location

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("guard", HERE.parent/"run_npu.py")
guard = module_from_spec(spec)
spec.loader.exec_module(guard)
CARDS = re.compile(r"^\| (\d+)\s+\| (Ascend\S+)\s+\| (\w+)\s+\|[^\n]*\n"
                   r"\|\s+\|\s+\|[^|]+\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", re.M)
PID = re.compile(r"^\| (\d+)\s+\|\s*(\d+)\s+\|[^|]*\|\s*(\d+)\s*\|", re.M)


def rows(raw):
    available = guard.available_devices(raw)
    cards, attached = raw.split("| Process id", 1)
    pid_mem = defaultdict(dict)
    for card,pid,mb in PID.findall(attached):
        pid_mem[int(card)][int(pid)] = int(mb)
    return [(int(card),health,int(util),int(used),int(total),pid_mem[int(card)],int(card) in available)
            for card,_,health,util,used,total in CARDS.findall(cards)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--interval",type=int,default=30)
    args=p.parse_args()
    out=HERE/"results"/("occupancy-watch-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True)
    print(out,flush=True)
    with (out/"samples.csv").open("w",buffering=1) as f:
        w=csv.writer(f)
        w.writerow(["start_utc","end_utc","card","health","util_pct","hbm_mb","hbm_total_mb",
                    "pid_count","pid_to_mb","available"])
        while True:
            begin=time.monotonic()
            start=datetime.now(timezone.utc)
            path=out/(start.strftime("%Y%m%dT%H%M%SZ")+".log")
            try:
                r=subprocess.run(["npu-smi","info"],capture_output=True,text=True,timeout=45)
                end=datetime.now(timezone.utc)
                path.write_text(r.stdout+r.stderr)
                r.check_returncode()
                for card,health,util,used,total,procs,free in rows(r.stdout):
                    w.writerow([start.isoformat(),end.isoformat(),card,health,util,used,total,len(procs),
                                " ".join(f"{pid}={mb}" for pid,mb in sorted(procs.items())),int(free)])
            except (ValueError,OSError,subprocess.SubprocessError) as exc:
                with (out/"errors.log").open("a") as err:
                    print(start.isoformat(),repr(exc),file=err)
            time.sleep(max(1,args.interval-(time.monotonic()-begin)))


if __name__=="__main__":
    main()
