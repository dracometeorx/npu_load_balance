# A5 development environment

Deployed on 2026-11-18 to `ascend-950pr`, an Ubuntu 24.04 x86-64 container.
Remote project root: `/home/b84361761/npu_load_balance`.

Project scope: **`XPU-Forces/mojo_opset`, branch `hw/950-perf` only**.
The local checkout was already on this branch when deployed, at commit
`ca28549eb6621bb869cac5a60fbc90e7ccdfdbca`. The remote installation is a source
snapshot from this branch, not a Git checkout. Validation exercises this branch's
Mojo A5 implementation. The installed Inductor implementation is used as the
user-requested comparison baseline, not as a substitute for the Mojo kernels.

```bash
ssh ascend-950pr
cd /home/b84361761/npu_load_balance
source npu_env/activate.sh
cd mojo_opset

# Recheck health, utilization, memory and processes; run on a free card only.
python ../npu_env/run_npu.py --device auto -- python ../npu_env/smoke_test.py

# Inspect the branch's FlexAttention test cases on a checked free card.
python ../npu_env/run_npu.py --device auto -- python -m pytest \
  mojo_opset/tests/accuracy/functions/test_flex_attention.py --collect-only -q
```

Use logical `npu:0` inside a launched script. The launcher sets
`ASCEND_RT_VISIBLE_DEVICES` to the selected physical card. Exit code 75 means
the preflight could not establish availability or acquire the project lock.
No override for occupied cards is provided. Check immediately before **every**
NPU workload, even if an earlier check found a free card.

The launcher requires OK health, zero utilization, no attached processes, and
less than 10% used HBM (allowing the observed driver baseline). Unknown or
incomplete status output is rejected. The project lock prevents overlapping
launches through this wrapper; it is not a cluster-wide reservation and cannot
prevent other users from starting a job after the snapshot.

Automatic selection prefers the coolest eligible card, breaking ties by device
ID. This policy was introduced during the 2026-11-19 resume to reduce differences
in starting temperature. It does not lock clocks or prevent heating during a
long job; all original availability requirements remain mandatory.

## Installed stack

| Component | Version |
| --- | --- |
| Python | 3.11.15 |
| CANN | 9.1.0 |
| Driver / npu-smi | 25.7.rc1 |
| PyTorch | 2.7.1+cpu (the container's Torch-NPU host build) |
| torch-npu | 2.7.1.post8 |
| Triton / Triton-Ascend | 3.2.0 / 3.2.2 |
| Mojo Opset | 0.0.3.post27, editable source copy |
| einops / pydantic | 0.8.2 / 2.14.3 |
| pytest | 8.3.2 |

The project `.venv` inherits the container's hardware packages using
`--system-site-packages`; additional packages are installed only in the venv.
The shared Python stack, CANN, and driver were not upgraded. GCC, G++, CMake,
Ninja, Git, rsync and CANN `msprof` are available.

The installed version family matches the upstream
[Triton-Ascend container manifest](https://github.com/triton-lang/triton-ascend/blob/main/docker/OVERVIEW.md).
This alone does not establish hardware or kernel correctness.

Activation selects `MOJO_ASCEND_ARCH=a5` and
`TORCHINDUCTOR_NPU_BACKEND=default`, and keeps compiler caches under this project.
The branch's FlexAttention accuracy tests are in
`mojo_opset/tests/accuracy/functions/test_flex_attention.py`; its A5 kernels
are in `mojo_opset/backends/ttx/kernels/npu/a5/flex_attention.py`.

## Limitations and reproducibility

- This `hw/950-perf` branch declares the `byted-xpu-graph` archive at
  `luban-source.byted.org`, which cannot be
  resolved from this container, and no public pip release was found. It remains
  uninstalled. Mojo was installed with `--no-deps`; its graph-runner path is
  incomplete until the exact internal dependency is supplied.
- The project declares the optional private `byted-triton-x` NPU extra. This
  environment retains the container's public Triton-Ascend instead. Compatibility
  with all Mojo A5 kernels has not been established.
- Installed torch-npu includes an Inductor FlexAttention lowering, but source
  inspection did not find the newer `mask_out` / `tasklist` markers described in
  the earlier research notes. Do not assume this wheel implements that snapshot.
- `pip check` reports pre-existing missing/conflicting dependencies in optional
  container profiling packages, plus the unavailable Mojo graph dependency.
  The global environment was left intact; see `logs/pip-check.txt`.
- Torch-NPU import emitted an `AclrtGetDeviceInfo` warning (507899) and reported
  a fallback to `aclrtGetMemInfo`. Runtime validation is recorded separately.
- Remote `logs/versions.json` and `logs/requirements.freeze.txt` record package
  versions. `logs/smoke-test.log` records the latest guarded hardware test.
- Source is a snapshot of the local working tree, including research notes,
  without `.git`; it is not an automatically synchronized checkout.

CPU-only import of the actual Mojo package and imports of Torch-NPU/Inductor
passed. The launcher's parser was checked against idle, occupied, unhealthy,
active, incomplete and malformed status cases.

The guarded hardware smoke test **passed** on physical card 2, identified as
`Ascend950PR_9579`: a compiled Triton vector-add kernel and PyTorch matrix
multiplication both matched CPU references. This verifies basic device
execution and Triton compilation; it is not a FlexAttention accuracy result.
The copied repository HEAD was `ca28549eb6621bb869cac5a60fbc90e7ccdfdbca`.

An earlier standalone FlexAttention probe was **not started** because its
availability check found attached processes on all seven visible cards
(`logs/flex-attention-probe.log`). That historical deferral has been superseded
by the authorized [dynamic-mask comparison study](flex_study/STUDY.md).

The study exercised the actual `hw/950-perf` A5 Mojo implementation, an isolated
round-robin scheduling ablation, and the installed Inductor baseline. All 90
small-input cases passed forward and backward checks against independent FP32
math (1,080 tensor comparisons). The first Inductor metadata-replacement
experiment reused one compiled graph across six correct calls. Performance,
compiler, and profiling coverage is tracked separately in the generated
[results](flex_study/results/RESULTS.md), rather than inferred from correctness.
The private graph package remains unavailable but is not needed by these tested
eager Mojo and direct Inductor paths. The exposed device reports 28 Cube cores
and 56 Vector cores, not 32 Cube cores.

The study completed all 270 main timing cases (three trials per configuration),
all 12 compiler-update cases, all 54 one-head tail cases, nine CPU/NPU traces,
and hardware core-group profiles for eight attention kernels. No planned cases
remain pending; the generated results retain the individual measurements.
Weighted Mojo scheduling improved measured device balance in the profiled
text/image case, but host planning can outweigh that benefit for fresh masks.
The one-head tail results do not reproduce the large cross-backend advantage
observed with 16 query heads. See the [study](flex_study/STUDY.md) for measured
values and limitations, the [hardware profile tables](flex_study/results/op-profile/CORE_PROFILES.md)
for per-core data, and the [trace summary](flex_study/results/TRACE_RESULTS.md)
for pipeline counters and CPU annotations. The installed CANN 9.1 `Occupancy`
profiling mode worked on A5.

## Isolated current Torch-NPU source build

On 2026-11-19 the user requested a current GitHub source build while explicitly
requiring **CANN 9.1.0 to remain unchanged**. Work is isolated under:

```text
/home/b84361761/npu_load_balance/source-build/torch-npu-master-5f727209
```

This directory contains the pinned `Ascend/pytorch` source, a new `.venv`
without `--system-site-packages`, compiler caches, and build logs. The source
commit is `5f727209c659113d55af2ab9b933f25b05969551`, dated 2026-11-19 UTC.
It is built against PyTorch 2.14.0+cpu with Python 3.11.15. This is a separate
comparison environment; the Mojo deployment and original stack remain intact.

```bash
cd /home/b84361761/npu_load_balance
source npu_env/latest_torch_npu/activate.sh

# Rebuild the pinned source, using at most four outer compiler jobs.
bash npu_env/latest_torch_npu/build.sh

# After successful wheel installation, check availability and validate runtime.
python npu_env/run_npu.py --device auto -- \
  python npu_env/validate_torch_npu_runtime.py \
  source-build/torch-npu-master-5f727209/logs/smoke-test.json
```

Activation sources the existing `/usr/local/Ascend/cann/set_env.sh`, sets
`MAX_JOBS=4`, `TORCHINDUCTOR_COMPILE_THREADS=4`, and explicit A5 architecture
`dav-3510`. The build disables optional TorchAir, FXRT and RPC components.
The unmodified source then failed to compile its optional symmetric-memory
device kernels: CANN 9.1 BiSheng does not recognize `__nop` used by the pinned
Ascend C headers. A recorded
[build-only patch](latest_torch_npu/disable_optional_symm_mem.patch) adds an
explicit opt-out for those kernels. The existing upstream C++ fallback raises
an unsupported-operation error for their signal/barrier APIs; no placeholder
kernel is substituted. `build.sh` applies that patch and selects the opt-out.
FlexAttention source is unchanged. This is therefore a pinned current-source
build with one documented optional-component adjustment, not an unmodified
full-feature upstream build.
Its vendored ACL headers/link stubs are build inputs, not an installed CANN
upgrade. The CANN installation remains `/usr/local/Ascend/cann-9.1.0`.

The current source supports newer PyTorch lines than the old 2.7 installation.
The official release pairing for the 2.14 line uses CANN 9.2, so compilation
alone does not establish compatibility with the user's fixed 9.1 runtime.
See [the build manifest](latest_torch_npu/manifest.json) for actual completion
and validation status. The first configuration attempt needed explicit
`NPU_SYMM_MEM_ARCH=dav-3510`; its log is retained separately.

The user paused the tile/performance scan in favor of this source audit and
build. The completed original study above is separate from that incomplete
extension. See the [kernel audit](flex_study/STUDY.md#kernel-audit-and-stopped-tile-extension-2026-11-19)
for generated-kernel versus Mojo differences and UB diagnostics.

The adjusted source build produced a wheel successfully. Before installation
or runtime validation, the user switched the requested environment to the
released `2.7.1.post11` package. The master wheel is retained as an artifact,
not installed or selected for current experiments.

## Requested Torch-NPU 2.7.1.post11 environment

The new isolated venv is
`/home/b84361761/npu_load_balance/venvs/torch-npu-2.7.1.post11`.
It uses PyTorch 2.7.1+cpu, Torch-NPU 2.7.1.post11, and Triton-Ascend 3.2.2
(Triton 3.2.0), with separate compiler caches. It does not inherit shared
Python packages. **CANN remains 9.1.0**, as explicitly requested.

```bash
ssh ascend-950pr
cd /home/b84361761/npu_load_balance
source npu_env/torch_npu_post11/activate.sh

python npu_env/run_npu.py --device auto -- \
  python npu_env/validate_torch_npu_runtime.py \
  logs/torch-npu-2.7.1.post11/smoke-test.json

python npu_env/run_npu.py --device auto -- \
  python npu_env/validate_flex_runtime.py \
  logs/torch-npu-2.7.1.post11/flex-smoke.json
```

The second probe checks three text/image mask variants at length 256, including
forward and all three gradients, against independent FP32 math. It collects no
performance measurements and does not resume the stopped tile scan.

The package was [published on 2026-10-15](https://pypi.org/project/torch-npu/2.7.1.post11/).
Its official release pairing uses **CANN 9.2**, so retaining 9.1 requires
explicit validation. See [the manifest](torch_npu_post11/manifest.json) for
actual installation and runtime results. The original Mojo/post8 environment
remains available through `npu_env/activate.sh`.

Installation and small runtime validation **passed** on 2026-11-19 UTC.
The basic import/add/matmul/gradient probe used physical card 2; the subsequent
dynamic-mask probe selected card 6 after a fresh availability check. They ran
sequentially, with one visible device each and `MAX_JOBS=4`.
All 12 FlexAttention output/gradient checks passed at combined `atol=0.005`,
`rtol=0.005`. The maximum output absolute error was about 0.00755, so this is
not an absolute-error-only 0.005 guarantee. The virtual environment's own
`pip check` passes. Adding CANN's supplied Python paths exposes pre-existing
missing dependencies of optional profiling/scheduling packages; those warnings
are retained in the manifest and logs.

Post11's installed FlexAttention source includes `mask_out`, compact masks and
task-list lowering, unlike post8. Source snapshots and generated compiler
artifacts are retained in [the validation evidence](torch_npu_post11/results/).
The three original L=4096, 128×128 failure cases were subsequently retested:
**all pass with `mask_out=True`**, including 36 output/gradient comparisons.
Final generated call sites confirm the requested tiles without fallback.
With `mask_out=False` on the same post11 stack, window forward still exceeds
UB (358.0625 > 248 KiB); text/image and window backward instead exceed L0C
(384 > 256 KiB). See the [full retest](flex_study/STUDY.md#post11-l4096-mask_out-retest-2026-11-19)
and [machine-readable evidence](torch_npu_post11/results/ub-retest/summary.json).
These checks do not establish compatibility for all operators or measure performance.

To repeat the exact three cases with fresh per-case availability checks and caches:

```bash
source npu_env/torch_npu_post11/activate.sh
python npu_env/torch_npu_post11/ub_retest.py --output logs/post11-ub-retest-new --mask-out on
```

Use a new output directory for each run. `--mask-out off` selects the control;
`TORCH_LOGS=+inductor` exposes its detailed compiler memory diagnostic.
The runner sets both compilation parallelism limits to 4 and invokes
`run_npu.py --device auto` separately for each case.


The follow-up **all-128×128** configuration also passes for both text/image
and window at L=4096: forward, dQ and dK/dV all use 128×128, verified in generated
kernels. Three dynamic-mask variants per case give 24 passing output/gradient
comparisons against CPU FP32 at combined `atol=rtol=0.005`. CANN remains 9.1.0.
Run the same sequential runner with
`--case all128_text_image --case all128_window --mask-out on` and a new output
folder. See [the all-128 validation](flex_study/STUDY.md#post11-all-128-dynamic-mask-validation-2026-11-19)
and [results](torch_npu_post11/results/all128/summary.json). No performance was measured.


The Inductor-only post11 performance follow-up is complete for both L=4096
all-128 cases: six timing trials, 72 CPU-reference comparisons, two pipeline
traces and 18 per-core attention records. See the
[performance report](torch_npu_post11/results/performance/REPORT.md) for CPU,
mask, forward/backward, auxiliary-reduction, E2E and MFU accounting.
Mojo was not rerun. CANN remains 9.1.0.

```bash
source npu_env/torch_npu_post11/activate.sh
python npu_env/torch_npu_post11/performance_suite.py --output logs/post11-performance-new
python npu_env/torch_npu_post11/performance_suite.py --output logs/post11-performance-new --mode cores
python npu_env/torch_npu_post11/analyze_performance.py logs/post11-performance-new
python npu_env/flex_study/analyze_profiles.py logs/post11-performance-new/cores
python npu_env/torch_npu_post11/report_performance.py logs/post11-performance-new
```

Use a new output directory. The suite checks availability separately for each
workload and keeps profiling separate from latency measurements. Both compilation
parallelism settings remain 4. Optional `--plots` on the report renderer requires
Matplotlib only; report rendering is CPU-only.


A [unified Mojo/post11 MFU comparison](torch_npu_post11/results/mfu-comparison/REPORT.md)
is available from saved traces. It distinguishes useful backward FLOPs (8HDE)
from the Mojo repository's recomputation-inclusive coefficient (14HDE), and
charges fresh external mask construction once to full forward. Run
`python npu_env/torch_npu_post11/compare_mfu.py` in a checkout containing the
exported baseline and post11 results to reproduce it without NPU access.


The Mojo native mask-builder experiment uses the unmodified `hw/950-perf`
`_build_packed_block_mask_streaming` fused path. Text/image maps directly to its
sparse predicate; window uses one segment, no images and a zero global prefix.
The worker checks every mask position against the original callbacks and checks
output/dQ/dK/dV against independent CPU FP32 math. Actual launch arguments verify
128×128 for mask generation/packing and all three attention kernels.

```bash
source npu_env/activate.sh
python npu_env/flex_study/mojo_native_suite.py --output logs/mojo-native-mask-new
python npu_env/flex_study/analyze_native_mask.py logs/mojo-native-mask-new
```

This deliberately retains the original Mojo **torch-npu 2.7.1.post8** environment
and CANN 9.1.0 to isolate the builder change. It does not use the post11 Inductor
environment. The suite checks card availability separately for six sequential
processes, uses one card per process and sets both compilation limits to 4.
Each process alternates generic/native measurements on the same inputs/card.
All scopes include fresh mask building; full E2E additionally includes CPU
metadata adaptation and H2D. Compilation and initial QKV/grad random generation
are excluded. Profiling is separate from normal timing and attributed using
host/device flow links. Use a fresh output directory for every run.

The completed six-trial [report and evidence](flex_study/results/mojo-native-mask/REPORT.md)
show 36 exact-mask checks and 144 output/gradient checks passing. Full E2E
medians fall from 4.145 to 3.131 ms for text/image and 3.472 to 2.897 ms for
window. Raw profiles, caches, source snapshots and SHA256SUMS are exported
locally and on the server under `npu_env/flex_study/results/mojo-native-mask`.


## Completed post11 matrix (2026-11-20)

All 173 new jobs passed and the sequential queue exited successfully. The
[final report](torch_npu_post11/results/completion/REPORT.md) includes 30
correctness cases, four compilation cases, 84 main timings, 18 tail cases,
one video trace and 36 tile profiles. Six earlier post11 timing trials and
two traces complete the 90-case timing matrix and three-mask trace coverage.
The full remote run is in `logs/post11-completion-20261120`.

```bash
source npu_env/torch_npu_post11/activate.sh
python npu_env/torch_npu_post11/completion_suite.py --output logs/post11-completion-new --list
python npu_env/torch_npu_post11/completion_suite.py --output logs/post11-completion-new
python npu_env/torch_npu_post11/analyze_completion.py logs/post11-completion-new
```

`--resume` skips terminal records without overwriting them; inspect failures
before scheduling a separately named retry. No-card exit 75 leaves the next
case unstarted, allowing an explicit resume. Each individual case runs through
the availability guard with one visible device and both compilation limits 4.
The adapter asserts post11, fixed CANN 9.1.0, mask_out and actual generated tile
constants. The original study's small CPU FP32 and large chunked NPU FP32
reference checks remain in place. Main timing excludes initial metadata staging
and includes fresh mask building plus all forward/backward auxiliaries, divided
by the mask-reuse count K. Its full protocol is retained in each record.

The post11 tile sweep uses unprefixed block options and the generator's actual
two stages/four warps. The old `f128x128s1` probe is not rerun under a misleading
label: post11 fixes two stages, so it has no distinct effect. Tile results are
reported separately from the all128 main matrix. No Mojo test is launched.

The availability watcher resumed deferred attempts only after a fresh check.
Two attempts on card 0 were interrupted after occupancy changed during the run.
Their subsequent successful retries supply the corresponding measurements.
