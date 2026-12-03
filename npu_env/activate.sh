# Source this file from bash inside ascend-950pr.
NPU_LOAD_BALANCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    source /usr/local/Ascend/cann/set_env.sh
fi
source "$NPU_LOAD_BALANCE_ROOT/.venv/bin/activate"
export NPU_LOAD_BALANCE_ROOT
export MOJO_ASCEND_ARCH=a5
export TORCHINDUCTOR_NPU_BACKEND=default
export MAX_JOBS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export TRITON_CACHE_DIR="$NPU_LOAD_BALANCE_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$NPU_LOAD_BALANCE_ROOT/cache/inductor"
export PIP_CACHE_DIR="$NPU_LOAD_BALANCE_ROOT/cache/pip"
export PATH="$NPU_LOAD_BALANCE_ROOT/npu_env:$PATH"
echo "Activated A5 environment: $NPU_LOAD_BALANCE_ROOT"
echo "Launch workloads with: python $NPU_LOAD_BALANCE_ROOT/npu_env/run_npu.py --device auto -- python your_script.py"
