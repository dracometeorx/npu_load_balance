#!/usr/bin/env bash
# Run locally after reconnecting. The archive contains its matching report.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
remote=ascend-950pr:/home/b84361761/npu_load_balance/npu_env/a5_lb_experiments/results
stage=$(mktemp -d)
trap 'rm -f "$stage/stage3-current.tar.gz" "$stage/stage3-current.tar.gz.sha256"; rmdir "$stage" 2>/dev/null || true' EXIT
scp -q -o ConnectTimeout=15 "$remote/stage3-current.tar.gz" "$remote/stage3-current.tar.gz.sha256" "$stage/"
(cd "$stage" && shasum -a 256 -c stage3-current.tar.gz.sha256)
mkdir -p "$here/results"
tar xzf "$stage/stage3-current.tar.gz" -C "$here/results"
if test -f "$here/results/stage3_report.md"; then
    cp "$here/results/stage3_report.md" "$here/REPORT.md"
fi
