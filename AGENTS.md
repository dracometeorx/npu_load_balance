# NPU environment

- Use only the `hw/950-perf` branch of `XPU-Forces/mojo_opset` for this project. The current local checkout is already on that branch. Keep deployment and validation focused on its Mojo A5 implementation; do not substitute a standalone upstream Torch-NPU FlexAttention implementation or switch branches without the user's instruction. Preserve existing research notes.
- The real A5 NPU development environment for this load-balancing project is the container reached with `ssh ascend-950pr`.
- The deployed project root is `/home/b84361761/npu_load_balance`. Source `npu_env/activate.sh` there, then work in its `mojo_opset` directory. Use `python ../npu_env/run_npu.py --device auto -- <command>` to perform the availability check and restrict device visibility. See `npu_env/README.md` for setup, validation, and known dependency limitations.
- Before every NPU workload (including smoke tests, compilation probes, tests, and benchmarks), run `npu-smi info` and inspect card health, utilization, memory, and attached processes.
- Use only an available card and explicitly restrict device visibility. Zero utilization alone does not establish availability when a card has attached processes. Do not interrupt other users' workloads or reset devices.
- If no card is available, continue CPU-only setup and report device validation as pending; do not silently run on an occupied card.
- Keep project dependencies isolated from the container's shared Python/CANN stack and record installed versions and validation results.
- Keep the installed CANN **9.1.0** unchanged. Do not upgrade CANN or install an alternate CANN version. The user authorized a current Torch-NPU GitHub source build only in a separate virtual environment; record compatibility failures against the fixed CANN runtime instead of changing CANN.
- The user subsequently switched the requested comparison environment to **torch-npu 2.7.1.post11**, with PyTorch 2.7.1 and CANN still fixed at 9.1.0. Use `npu_env/torch_npu_post11/activate.sh` for that isolated environment. The prior master source-build artifacts are retained for reference; do not resume that work unless requested.
- Use only one NPU device at a time, while allowing its internal compute cores for the load-balance comparison. Run experiments sequentially.
- Set `MAX_JOBS=4` for builds and compilation, and `TORCHINDUCTOR_COMPILE_THREADS=4` for Inductor compilation.
- The user explicitly authorized comparison of this Mojo branch with the installed PyTorch/Inductor/Triton-NPU FlexAttention path. Use that path only as a measured baseline; do not replace Mojo's implementation or change branches.

# Pull requests

- Always create or replace pull requests as Draft PRs first and provide the user with the link.
- Mark a Draft PR ready for review only after the user explicitly approves that exact draft. Do not request reviewers or enable auto-merge before approval.
