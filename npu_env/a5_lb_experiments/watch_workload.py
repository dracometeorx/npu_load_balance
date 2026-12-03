"""Release our workload if the read-only monitor sees another attached process."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from clock_audit import Clock


def main():
    out = Path(os.environ["A5_CASE_DIR"])
    card = os.environ["NPU_PREFLIGHT_DEVICE"]
    begin = datetime.now(timezone.utc).isoformat()
    watches = sorted(out.parent.glob("occupancy-watch-*/samples.csv"))
    if os.getenv("A5_MEASURE_PREFLIGHT_CLOCK") and out.name.startswith(("bench-", "occupancy-", "pipeline-", "op-pipe-", "queue-")):
        reading = Clock().read()
        with (out/"preflight_clock.jsonl").open("a") as log:
            print(json.dumps(reading),file=log)
        holds=json.loads(os.environ.get("NPU_PREFLIGHT_RETRY_AFTER","{}"))
        # A low idle clock can rise under the measured workload. Prefer other
        # cards once, then admit a recheck and verify the actual run samples.
        # This run measured card 4 at 100 MHz before and after all 288
        # synchronized steps. Retry it when DSMI shows recovery.
        observed_bad_run=(out.parent/"bench-4-zSauHw"/"case.json").exists() and card=="4"
        healthy=set()
        summary=out.parent/"stage3_wall_paired.csv"
        if summary.exists():
            with summary.open() as evidence:
                healthy={r["card"] for r in csv.DictReader(evidence) if r["valid"]=="True"}
        if (reading["status"] == 0 and reading["current_mhz"] != 1650 and card not in healthy
                and (card not in holds or observed_bad_run)):
            holds[card]=time.time()+90
            (out/"clock_holds.json").write_text(json.dumps(holds))
            print(f'Skipping physical NPU {card}: measured {reading["current_mhz"]} MHz before workload.',flush=True)
            return 77
    child = subprocess.Popen(sys.argv[1:], start_new_session=True)
    if not watches:
        return child.wait()
    finished=out/"device_work_finished_ns.txt"
    op_log=None
    if out.name.startswith("occupancy-"):
        logs=sorted(out.glob("preflight-*.log"))
        if logs:
            op_log=logs[-1].open(errors="replace")
    with watches[-1].open() as stream:
        columns = next(csv.reader(stream))
        stream.seek(0, 2)
        while True:
            try:
                return child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            if op_log is not None and "Profiling running finished. All task success." in op_log.read():
                finished.write_text(str(time.time_ns()))
                op_log.close()
                op_log=None
            done_ns=int(finished.read_text() or 0) if finished.exists() else 0
            for entry in csv.DictReader(stream,fieldnames=columns):
                # CANN's CPU export may finish after the device has been
                # released. Retain only cases of overlap with actual work.
                if done_ns and datetime.fromisoformat(entry["start_utc"]).timestamp()*1e9 > done_ns:
                    continue
                if (entry["card"] == card and entry["start_utc"] >= begin
                        and int(entry["pid_count"] or "0") > 1):
                    (out/"contention.json").write_text(json.dumps(entry,indent=2)+"\n")
                    if child.poll() is None:
                        os.killpg(child.pid,signal.SIGTERM)
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL)
                        child.wait()
                    return 76


if __name__ == "__main__":
    sys.exit(main())
