#!/usr/bin/env bash
# From the remote project checkout. Every probe gets a fresh npu-smi snapshot.
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
if [[ ${VIRTUAL_ENV:-} != "$PWD/.venv" || ${MOJO_ASCEND_ARCH:-} != a5 ]]; then
    source npu_env/activate.sh
fi
set -u
run_dir=$(mktemp -d "$here/results/run-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
export TRITON_CACHE_DIR="$run_dir/triton-cache"
export PYTHONDONTWRITEBYTECODE=1
echo "Stage 0 output: $run_dir"
failed=0

probe() {
    local name=$1 status
    shift
    while true; do
        if python npu_env/run_npu.py --device auto -- python -u "$here/probe_atomics_a5.py" \
                "$@" --output "$run_dir/$name.json" >"$run_dir/$name.log" 2>&1; then
            status=0
            break
        else
        status=$?
        fi
        if [ "$status" -ne 75 ]; then break; fi
        mv "$run_dir/$name.log" "$run_dir/$name-preflight-$(date -u +%Y%m%dT%H%M%SZ).log"
        sleep 60
    done
    echo "$status" >"$run_dir/$name.exit"
    echo "$name: exit $status"
    if [ "$status" -ne 0 ]; then
        failed=1
    fi
}

probe 1a-vector vector
probe 1a-mix mix
probe 1b visibility
for n in 256 1024; do
    for chunk in 1 2 4; do
        probe "1c-$n-$chunk" latency --tasks "$n" --chunk "$chunk"
    done
done
exit "$failed"
