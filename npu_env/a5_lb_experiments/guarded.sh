#!/usr/bin/env bash
# Wait for a safe launch of a single case; save all rejected snapshots.
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
source npu_env/activate.sh
set -u
label=$1
shift
out=$(mktemp -d "$here/results/$label-XXXXXX")
export A5_CASE_DIR="$out"
export TRITON_CACHE_DIR="$here/results/compiler-cache"
export PYTHONDONTWRITEBYTECODE=1
export A5_MEASURE_PREFLIGHT_CLOCK=1
echo "Case directory $out"
while true; do
    log="$out/preflight-$(date -u +%Y%m%dT%H%M%SZ).log"
    if python npu_env/run_npu.py --device auto -- python "$here/watch_workload.py" "$@" >"$log" 2>&1; then
        echo "0" > "$out/exit"
        exit 0
    else
        rc=$?
    fi
    if [ "$rc" = 77 ]; then
        export NPU_PREFLIGHT_RETRY_AFTER="$(cat "$out/clock_holds.json")"
        continue
    elif [ "$rc" = 76 ]; then
        echo "$rc" > "$out/exit"
        out=$(mktemp -d "$here/results/$label-XXXXXX")
        export A5_CASE_DIR="$out"
        echo "Retry after concurrent attachment, new case directory $out"
    elif [ "$rc" != 75 ]; then
        echo "$rc" > "$out/exit"
        tail -15 "$log" | cut -c 1-320
        exit "$rc"
    fi
    sleep 20
done
