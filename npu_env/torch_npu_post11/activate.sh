# Source this file in bash on ascend-950pr.
NPU_POST11_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "$(readlink -f /usr/local/Ascend/cann)" != "/usr/local/Ascend/cann-9.1.0" ]] ||
    ! grep -qx 'Version=9.1.0' /usr/local/Ascend/cann/compiler/version.info; then
    echo "Expected existing CANN 9.1.0; activation stopped." >&2
    return 1
fi
source /usr/local/Ascend/cann/set_env.sh
source "$NPU_POST11_PROJECT_ROOT/venvs/torch-npu-2.7.1.post11/bin/activate"
export NPU_POST11_PROJECT_ROOT
export MAX_JOBS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export CMAKE_BUILD_PARALLEL_LEVEL=4
export OMP_NUM_THREADS=4
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TORCHINDUCTOR_NPU_BACKEND=default
export MOJO_ASCEND_ARCH=a5
export TRITON_CACHE_DIR="$NPU_POST11_PROJECT_ROOT/cache/torch-npu-2.7.1.post11/triton"
export TORCHINDUCTOR_CACHE_DIR="$NPU_POST11_PROJECT_ROOT/cache/torch-npu-2.7.1.post11/inductor"
export PIP_CACHE_DIR="$NPU_POST11_PROJECT_ROOT/cache/torch-npu-2.7.1.post11/pip"
echo "Activated isolated torch-npu 2.7.1.post11 environment; CANN remains 9.1.0."
