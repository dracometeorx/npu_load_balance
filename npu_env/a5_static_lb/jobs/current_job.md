# Codex NPU Execution Job: Fast Card Poll + M1.2 & M1.3 Validation

## Hard Rules (MUST follow strictly)
1. First read `/Users/boxuan/Projects/npu_load_balance/AGENTS.md` and `npu_env/README.md`.
2. Keep CANN **9.1.0** unchanged. Do NOT modify anything inside `mojo_opset/`, `npu_env/flex_study/`, `research/`, or `npu_env/a5_static_lb/*.py` (`swa_m11.py`, `swa_m12_causal.py`, `swa_m13_sink.py`, `bench_*.py` are owned by `kernel-dev`; if a bug/compile error occurs, stop and report full logs rather than patching kernel code).
3. Always enforce `MAX_JOBS=4` and `TORCHINDUCTOR_COMPILE_THREADS=4`.
4. **PERMANENT BAN on physical NPU card 5 ONLY**: NEVER use card 5 under any circumstance (cards 4 and 6 ARE allowed when healthy and process-free). Every `run_npu.py` invocation MUST set:
   ```bash
   NPU_PREFLIGHT_RETRY_AFTER='{"5": 9999999999}'
   ```
   and verify the selected physical NPU ID `!= 5`. Run strictly ONE card at a time sequentially; NEVER run on an occupied card.

---

## Step 1: Fast Non-5 Card Check (Fast Exit if Busy)
1. SSH to `ascend-950pr`, run `npu-smi info` and check non-5 availability (cards 4 and 6 are allowed):
   ```bash
   cd /home/b84361761/npu_load_balance && source npu_env/activate.sh && \
   NPU_PREFLIGHT_RETRY_AFTER='{"5": 9999999999}' \
   python npu_env/run_npu.py --device auto --check
   ```
   Save the exact preflight + `npu-smi info` output locally to `/Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/results/preflight_latest.log`.
2. **FAST EXIT**: If `Available physical NPU IDs: []` (exit code 75), do NOT re-run `rsync` or CPU tests (already passed on remote). Immediately write `STATUS: PENDING_NO_CARD` with the live `npu-smi info` summary in your final response and exit cleanly.

---

## Step 2: Sync & Sequential NPU Execution (ONLY if a non-5 healthy idle card is available)
If Step 1 found at least one available non-5 card:
1. `rsync` local `/Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/` (excluding `results/`, `jobs/`, `__pycache__/`) to `ascend-950pr:/home/b84361761/npu_load_balance/npu_env/a5_static_lb/`.
2. Execute each command sequentially via:
   ```bash
   cd /home/b84361761/npu_load_balance && source npu_env/activate.sh && \
   NPU_PREFLIGHT_RETRY_AFTER='{"5": 9999999999}' \
   python npu_env/run_npu.py --device auto -- <COMMAND>
   ```
   **Rsync each result folder back to `/Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/results/` immediately after its stage completes.** If any step hits a compile, accuracy, or runtime failure, pull its logs back, stop immediately, and report `STATUS: FAILED_STAGE` with the exact error.

### Part A: Milestone M1.2 (`GQA + Causal`)
1. `python npu_env/a5_static_lb/bench_m12.py --tier short --mode check --out npu_env/a5_static_lb/results/m12_short_check`
2. `python npu_env/a5_static_lb/bench_m12.py --tier short --mode bench --out npu_env/a5_static_lb/results/m12_short_bench`
3. `python npu_env/a5_static_lb/bench_m12.py --tier short --mode profile --out npu_env/a5_static_lb/results/m12_short_profile`
4. `python npu_env/a5_static_lb/bench_m12.py --tier long --mode check --out npu_env/a5_static_lb/results/m12_long_check`
5. `python npu_env/a5_static_lb/bench_m12.py --tier long --mode bench --out npu_env/a5_static_lb/results/m12_long_bench`
6. `python npu_env/a5_static_lb/bench_m12.py --tier long --mode profile --out npu_env/a5_static_lb/results/m12_long_profile`

### Part B: Milestone M1.3 (`SWA` with/without Sink — Route S1 & S2)
1. `python npu_env/a5_static_lb/bench_m13.py --tier short --mode check --out npu_env/a5_static_lb/results/m13_short_check`
2. `python npu_env/a5_static_lb/bench_m13.py --tier short --mode bench --out npu_env/a5_static_lb/results/m13_short_bench`
3. `python npu_env/a5_static_lb/bench_m13.py --tier short --mode profile --out npu_env/a5_static_lb/results/m13_short_profile`
4. `python npu_env/a5_static_lb/bench_m13.py --tier long --mode check --out npu_env/a5_static_lb/results/m13_long_check`
5. `python npu_env/a5_static_lb/bench_m13.py --tier long --mode bench --cooldown 0.5 --out npu_env/a5_static_lb/results/m13_long_bench`
6. `python npu_env/a5_static_lb/bench_m13.py --tier long --mode profile --out npu_env/a5_static_lb/results/m13_long_profile`

---

## Step 3: Final Report
Start your final response with one of `STATUS: PENDING_NO_CARD`, `STATUS: COMPLETED`, or `STATUS: FAILED_STAGE`, followed by:
1. Live `npu-smi info` snapshot and non-5 availability;
2. Physical card ID(s) used and DSMI `1650 MHz` active-clock audit;
3. Completed stages, synced result paths, key accuracy/MFU/PMU highlights, or exact failure traceback.
