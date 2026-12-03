#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/activate.sh"
cd "$NPU_LATEST_BUILD_ROOT/src"
test "$(git rev-parse HEAD)" = 5f727209c659113d55af2ab9b933f25b05969551
symm_mem_patch="$NPU_LATEST_PROJECT_ROOT/npu_env/latest_torch_npu/disable_optional_symm_mem.patch"
if git apply --check "$symm_mem_patch"; then
    git apply "$symm_mem_patch"
else
    git apply --reverse --check "$symm_mem_patch"
fi
export TORCH_NPU_DISABLE_SYMM_MEM=1
export USE_NINJA=1
export MAKEFLAGS=-j1
git submodule status --recursive > "$NPU_LATEST_BUILD_ROOT/logs/submodule-versions.txt"
python -m pip freeze > "$NPU_LATEST_BUILD_ROOT/logs/build-requirements.txt"
readlink -f /usr/local/Ascend/cann > "$NPU_LATEST_BUILD_ROOT/logs/cann-path-before.txt"
bash ci/build.sh --python=3.11 --torch=2.14.0.post1 --disable_torchair --disable_fxrt --disable_rpc
readlink -f /usr/local/Ascend/cann > "$NPU_LATEST_BUILD_ROOT/logs/cann-path-after.txt"
cmp "$NPU_LATEST_BUILD_ROOT/logs/cann-path-before.txt" "$NPU_LATEST_BUILD_ROOT/logs/cann-path-after.txt"

