#!/usr/bin/env bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
action=$1
shift
for n in "$@"; do
    bash "$here/guarded.sh" "$action-$n" python "$here/matrix.py" "$action" "$n" || continue
done
