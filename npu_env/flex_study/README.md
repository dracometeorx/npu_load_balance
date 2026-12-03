# Dynamic-mask FlexAttention study

This harness compares the **installed** Torch-NPU Inductor lowering with the
unchanged Mojo Opset `hw/950-perf` A5 implementation. It also runs a process-local
Mojo round-robin ablation that skips CPU weighted-plan construction. It does not
patch the repository or the shared Python/CANN installation.

## Running

```bash
ssh ascend-950pr
cd /home/b84361761/npu_load_balance
source npu_env/activate.sh

# CPU-only checks (no NPU allocation).
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=4 \
  python -m unittest discover -s npu_env/flex_study -p 'test_*.py' -v

python npu_env/flex_study/suite.py --stage smoke --output logs/flex-study
python npu_env/flex_study/batch_suite.py --stage validation --output logs/flex-study --resume
python npu_env/flex_study/suite.py --stage compiler --output logs/flex-study --resume
python npu_env/flex_study/batch_suite.py --stage benchmark --output logs/flex-study --resume
python npu_env/flex_study/batch_suite.py --stage tails --output logs/flex-study --resume
python npu_env/flex_study/batch_suite.py --stage profile --output logs/flex-study --resume
python npu_env/flex_study/analyze_traces.py logs/flex-study
python npu_env/flex_study/analyze.py logs/flex-study --plots
```

Run stages sequentially. Every job goes through `npu_env/run_npu.py`, which runs
`npu-smi info`, rejects occupied cards, and exposes exactly one physical device.
`MAX_JOBS=4` and `TORCHINDUCTOR_COMPILE_THREADS=4` are required by the worker and
enforced by the launcher. Batch jobs keep one backend and one selected device
for their lifetime; they do not launch parallel workers or use distributed NPU
execution. Availability is checked before each batch, not interpreted as a
cluster-wide reservation. Exit 75 defers remaining jobs.
The batch timeout defaults to two hours: the installed Inductor backward path
at 16,384 tokens can make a backend/seed batch exceed 30 minutes. Performance
batches are split by sequence length so shorter matched comparisons complete first.
`--resume` preserves completed cases after a timeout or availability deferral.

The actual container runtime reports **28 Cube cores / 56 Vector cores**. The
tail suite covers 27/28/29 blocks plus the originally discussed 31/32/33 controls.
Do not describe these measurements as using 32 physical Cube cores.

Individual case:

```bash
python npu_env/run_npu.py --device auto -- python npu_env/flex_study/worker.py \
  --backend mojo --action bench --mask text_image --length 4096 --reuse 4 \
  --output logs/flex-study/custom.json
```

## Experimental contract

- Primary comparisons use fixed shapes (`torch.compile(dynamic=False)`) with
  changing mask data. Shape specialization is a different experiment. Dynamo is
  reset between independent cases, never between input updates within a case.
- Inputs use BF16, batch 1, Hq/Hkv=16/8, D=128, and shared batch/head masks with
  sparse block size 128. The tail tests use Hq/Hkv=1/1. No unsupported general
  batch/head-dependent or unequal-value-dimension claim is made.
- Rules preserve the repository's text/image, cross-sample causal/image, and
  video-frame semantics. Inputs use deterministic smaller irregular partitions
  rather than the repository test's fixed 52,000-token examples. Window/causal
  rules are controls. All rules allow self-attention, avoiding all-masked rows.
- `fresh` replaces captured tensors with same-shaped inputs; `inplace` retains
  tensor identities; `switch` changes the callback strategy; `scalar` changes a
  Python window constant. The compile suite retains one compiled wrapper across
  six calls and records guards, graph counts, generated code, and Triton variants.
- Fresh masks are reconstructed from current inputs. Reusing a stale BlockMask
  after a topology change is never used as a performance shortcut.
- Performance measures an input update, mask construction and K complete
  forward/backward calls, divided by K (K=1,4,16). Metadata staging is outside
  timing; in-place updates, when requested, are inside. Gradients reset each call.
- Five warmups cover all three metadata variants. Thirty measured samples per
  seed and three seeds are retained. Backend order reverses for the middle seed.
  Q/K/V buffers are reused within a case, with no artificial L2 flush; K-call
  results quantify preparation amortization rather than simulate an entire model.
  Separate component timings contain extra synchronizations and cannot simply
  be summed to reconstruct the primary end-to-end measurement.
- Device frequency/temperature snapshots are captured outside timed regions.
  The initial long Inductor batch also has periodic telemetry in
  `telemetry-benchmark-inductor-seed0.txt`. Frequency was not locked: a snapshot
  showed 1,350 MHz current versus 1,650 MHz reported frequency at 98°C. Treat
  cross-trial and reuse differences with that operating-condition limitation.
  A resumed active snapshot reached 100°C and 650 MHz while health remained OK.
  Future jobs now prefer the coolest eligible card; the exact transition is in
  `selection-policy-20261119.json`. This changes starting conditions, not the
  eligibility checks or within-run clock behavior. Idle clock snapshots must
  not be interpreted as active kernel frequencies.
- First-call timings can include cache hits from earlier cases. Only dedicated
  compiler jobs use isolated per-case cache directories. Compiler logs and
  artifact counts, not elapsed time alone, establish recompilation.
- Reference math is FP32, with explicit GQA expansion and analytic dQ/dK/dV;
  it uses neither FlexAttention nor SDPA. CPU reference at L<=1024; chunked NPU
  reference at larger sizes. The CPU test verifies these formulas against
  autograd. Results require finite values and atol=rtol=0.005 before timing.
- Public Inductor and Mojo processes are separate. Mojo dispatch and actual A5
  function origin are asserted. Failures remain failures, with full tracebacks.

## Evidence and interpretation

Each case produces a JSON checkpoint, full command log (or batch log), source
hash/versions, correctness errors, and optional timings. `summary.csv` and
`RESULTS.md` include only observed cases; absent cases are not assumed to pass.
`sources/manifest.json` identifies the exact installed sources. `cache/` retains
compiled artifacts remotely; compiler logs include generated Triton source.

The modeled load arrays count full+partial block visits per logical persistent
program. They do not measure physical core utilization, and full/partial tiles
do not necessarily take equal time. Inductor's logical tile grid and compiler
mapping must be inspected separately; the hypothetical persistent round-robin
model is not automatically its actual physical schedule.

Profiling uses Torch-NPU CPU/NPU traces and CANN pipe metrics outside benchmark
timing. Additional `msprof op` profiling can expose per-core records where the
installed tool supports the generated mixed Cube/Vector kernel. Aggregate
operator duration is not mislabeled as a per-core timeline.

`analyze_traces.py` verifies that each completed trace contains all three
mask-build/training-step annotations and three executions of every expected
attention kernel. It exports raw pipeline counters and a readable summary.
Profiled kernel time excludes host planning and mask construction. Nested host
annotations must not be summed, and their instrumentation overhead means they
are not substitutes for the synchronized end-to-end benchmark.

The single-operator profiling entry point has been validated on this A5/CANN
9.1 environment. `Occupancy` exports durations for all 28 mixed Cube/Vector
core groups; `BasicInfo` alone provides aggregate operator timing. Run profiles
sequentially, outside the benchmark timing:

```bash
python npu_env/flex_study/profile_operator.py --backend mojo \
  --kernel flex_attention_kernel --metrics Occupancy \
  --output logs/flex-study/op-profile/mojo-forward-occupancy
python npu_env/flex_study/profile_operator.py --backend mojo \
  --kernel flex_attention_backward --launch-count 2 --metrics Occupancy \
  --output logs/flex-study/op-profile/mojo-backward-occupancy
python npu_env/flex_study/analyze_profiles.py logs/flex-study/op-profile --plots
```

Use `--backend mojo-rr` for the scheduling ablation. For Inductor, the prefix
`--kernel triton_tem_fused --launch-count 2` selects its forward and combined
backward attention kernels in the installed stack. The entry point uses the
same availability guard and captures the exact profiler command.

The decoder preserves the original `visualize_data.bin`, validates the observed
framed JSON format, and exports `core_durations.csv` plus plots. It ignores
unfinished profiles and applications that failed reference checks. The summary
records each physical device, frequency, and kernel name. A duration ratio is
an execution-balance measurement from one profiled invocation; it is not a
compute-pipeline utilization percentage or a benchmark median.

The private graph-runner package is not used by these eager Mojo kernels or
the direct Inductor baseline. The tests establish only the exercised subset of
compatibility with public Triton-Ascend, not every operator in this branch.
