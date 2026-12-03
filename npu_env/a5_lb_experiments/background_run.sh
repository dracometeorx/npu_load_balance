#!/usr/bin/env bash
# Detached owner of the A5 experiment queue. Launch with: bash background_run.sh start
set -eu
cd "$(dirname "$0")"
here=$PWD
state="$here/results/background"
mkdir -p "$state"
case "${1:-status}" in
start)
    nohup setsid -f bash "$here/background_run.sh" worker </dev/null >>"$state/worker.log" 2>&1 &
    exit 0 ;;
status)
    cat "$state/status" 2>/dev/null || true
    if test -s "$state/pid"; then ps -p "$(cat "$state/pid")" -o pid,ppid,sid,tty,stat,etime,cmd || true; fi
    tail -n 5 "$state/worker.log" 2>/dev/null || true
    exit 0 ;;
worker) ;;
*) exit 2 ;;
esac
exec 9>"$state/worker.lock"
flock -n 9 || exit 0
echo "$$" > "$state/pid"
export PYTHONDONTWRITEBYTECODE=1
export MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4
status() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee "$state/status"; }
status "Taking ownership of the serial queue"
python3 - "$here" <<'PY'
from pathlib import Path
import os, signal, sys
root=Path(sys.argv[1])
def args(p):
    return [os.fsdecode(x) for x in (p/'cmdline').read_bytes().split(b'\0') if x]
# Retire only the old foreground Python dispatcher, leaving the current
# guarded case and its workload free to finish normally.
for p in Path('/proc').glob('[0-9]*'):
    try:
        a=args(p)
        if (p/'cwd').resolve()!=root or not a or not Path(a[0]).name.startswith('python'): continue
        if any(Path(x).name=='acceptance_suite.py' for x in a[1:]):
            os.kill(int(p.name),signal.SIGTERM)
        elif any(Path(x).name=='monitor_cards.py' for x in a[1:]):
            os.kill(int(p.name),signal.SIGTERM)
    except (FileNotFoundError,PermissionError,ProcessLookupError): pass
PY
python3 -Bu monitor_cards.py --interval 30 >>"$state/watch.log" 2>&1 9>&- &
watch_pid=$!
echo "$watch_pid" > "$state/watch.pid"
trap 'kill "$watch_pid" 2>/dev/null || true' EXIT
status "Detached monitor running; waiting for any previously launched case"
python3 - "$here" <<'PY'
import os,sys,time
from pathlib import Path
root=Path(sys.argv[1])
while True:
    old=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:
            a=[os.fsdecode(x) for x in (p/'cmdline').read_bytes().split(b'\0') if x]
            if len(a)>1 and Path(a[0]).name=='bash' and Path(a[1]).name=='guarded.sh' and (p/'cwd').resolve() in (root,root.parents[1]):
                old.append(p.name)
        except (FileNotFoundError,PermissionError,ProcessLookupError): pass
    if not old: break
    time.sleep(3)
PY
status "Running frequency-verified pairs serially"
rc=0
python3 -Bu acceptance_suite.py || rc=$?
python3 -B export_stage3.py
python3 -B report_tables.py
python3 -B checkpoint_results.py
if test "$rc" = 0; then status "Finished; verified matrix and checksum archive are ready"; else status "Finished with unverified groups; see worker.log and REPORT.md"; fi
exit "$rc"
