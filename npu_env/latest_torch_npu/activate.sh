# Source on ascend-950pr. The shared CANN installation is deliberately unchanged.
NPU_LATEST_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NPU_LATEST_BUILD_ROOT="$NPU_LATEST_PROJECT_ROOT/source-build/torch-npu-master-5f727209"
if [[ "$(readlink -f /usr/local/Ascend/cann)" != "/usr/local/Ascend/cann-9.1.0" ]] ||
    ! grep -qx 'Version=9.1.0' /usr/local/Ascend/cann/compiler/version.info; then
    echo "Expected the existing CANN 9.1.0 installation; activation stopped." >&2
    return 1
fi
source /usr/local/Ascend/cann/set_env.sh
source "$NPU_LATEST_BUILD_ROOT/.venv/bin/activate"
export NPU_LATEST_PROJECT_ROOT NPU_LATEST_BUILD_ROOT
export MAX_JOBS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export CMAKE_BUILD_PARALLEL_LEVEL=4
export OMP_NUM_THREADS=4
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TORCHINDUCTOR_NPU_BACKEND=default
export MOJO_ASCEND_ARCH=a5
export TORCH_NPU_ARCH=dav-3510
export NPU_SYMM_MEM_ARCH=dav-3510
export TRITON_CACHE_DIR="$NPU_LATEST_BUILD_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$NPU_LATEST_BUILD_ROOT/cache/inductor"
export PIP_CACHE_DIR="$NPU_LATEST_BUILD_ROOT/cache/pip"
echo "Activated isolated Torch-NPU source environment: $NPU_LATEST_BUILD_ROOT"
echo "CANN remains at: $(readlink -f /usr/local/Ascend/cann)"

