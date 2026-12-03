# How input-dependent FlexAttention masks reach the A5 kernels

This study compares the installed PyTorch 2.7.1 / Torch-NPU 2.7.1.post8 /
Triton-Ascend 3.2.2 stack with Mojo Opset `hw/950-perf` at
`ca28549eb6621bb869cac5a60fbc90e7ccdfdbca`. The shared software stack and Mojo
implementation were not modified. Numerical results and failures are in
[RESULTS.md](results/RESULTS.md); raw case records and compiler sources are
retained alongside that file.

## Execution status — 2026-11-19 (completed)

The planned study is complete: **all 270 main timing cases, 54 tail cases,
12 compiler cases, and nine CPU/NPU trace cases passed**, alongside the 90
small-input correctness cases and eight previously collected per-core kernel
profiles. Both sequence lengths have three trials for every main configuration.
The trace exports were checked for all expected mask-update annotations and
attention-kernel invocations. The sequential NPU pipeline exited successfully.
The [completion record](results/completion-20261119.json) confirms no project
NPU worker remained running; the final
[device snapshot](results/availability-after-study-20261119.log) is retained.

| Stage | Passed / planned | Remaining |
|---|---:|---|
| Small-input forward/backward correctness | 90 / 90 | None |
| Compilation/reuse experiments | 12 / 12 | None |
| Main timing matrix | 270 / 270 | None |
| Whole-task tail experiments | 54 / 54 | None |
| CPU/NPU trace experiments | 9 / 9 | None |
| Single-operator hardware profiles | 8 kernels | One text/image invocation per kernel collected previously |

The 2026-11-19 preflight found cards 5 and 6 healthy and process-free. Cards 1
and 2 reported alarms and were excluded; other cards initially had processes.
Every subsequent job rechecks availability and selects exactly one eligible
card. Both compilation limits remain 4. The earlier all-cards-occupied
[snapshot](results/availability-2026-11-18-before-traces.log) is preserved as
historical evidence, not the current availability state.

The original Inductor batch hit its 30-minute bound after 25 cases. Subsequent
batches have a two-hour bound and are split by sequence length. The prior resume
added 60 passing Mojo timing cases and the eight per-core kernel profiles.
All five CPU reference/decoder tests passed; the new trace summarizer validates
all nine real exports without initializing an NPU. Six CPU-only availability
selector tests also passed locally and in the deployed container, including
rejection of occupied cards and incomplete or malformed status data.

### Main timing results: three trials at L=4,096

All 135 short-sequence cases passed: three backends × five masks × three reuse
counts × three seeds. The table gives the median of three trial medians for
K=1, Hq/Hkv=16/8, BF16, D=128. Timings include fresh mask construction, CPU
readback/planning/dispatch, forward, backward, and synchronization. Compilation,
initial tensor allocation, and input metadata staging are outside timing.
Speedup is the median of three **paired trial ratios**, so it need not equal
the ratio of the two displayed aggregate latencies.

| Mask | Inductor (ms) | Mojo (ms) | Round robin (ms) | Median paired Inductor / Mojo |
|---|---:|---:|---:|---:|
| Causal | 47.053 | 3.568 | 3.211 | 13.19× |
| Window | 21.333 | 3.207 | 2.839 | 6.85× |
| Text/image | 47.995 | 3.734 | 3.204 | 12.85× |
| Cross-sample causal/image | 53.833 | 3.822 | 3.252 | 14.09× |
| Video frames | 36.952 | 3.377 | 3.007 | 10.85× |

Mojo was substantially faster than this installed Inductor lowering. However,
**round robin was faster than weighted Mojo in all 15 matched fresh-mask
comparisons**. Its latency was 5–22% lower across individual paired trials.
The first-trial synchronized forward-plan diagnostic was roughly 0.4–0.6 ms
for default Mojo, versus 0.02–0.03 ms for the ablation. This cost is already
included in the primary wall-clock measurement and is not added again.

Reuse K=16 amortized preparation, but the scheduling benefit was workload-dependent:

| Mask | Median paired round robin / Mojo | Range across three trials |
|---|---:|---:|
| Causal | 1.043× | 1.001–1.056× |
| Window | 1.033× | 0.978–1.048× |
| Text/image | 1.106× | 1.100–1.196× |
| Cross-sample causal/image | 1.009× | 0.976–1.043× |
| Video frames | 1.015× | 0.982–1.019× |

Ratios above 1 favor weighted Mojo. Text/image showed about 9–16% lower latency
in all three trials; causal also favored weighting, but one trial's difference
was only about 0.1%. Window, cross-sample, and video changed ranking across
trials. Small gains should not be treated as settled. At K=4 no mask showed a
weighted-Mojo win in every trial.

Physical devices for seeds 0/1/2 were Inductor 0/2/2, Mojo 0/4/1, and round robin
4/4/4. Runs were sequential on a shared host, without CPU isolation or a locked
NPU clock. These are observations under the recorded operating conditions,
not a comparison that eliminates all hardware and host-load differences.

### Main timing results: three trials at L=16,384

All 135 long-sequence cases passed. The geometry, timing boundary, and aggregation
are the same as above; this table is for a fresh mask per attention call (K=1).

| Mask | Inductor (ms) | Mojo (ms) | Round robin (ms) | Median paired Inductor / Mojo |
|---|---:|---:|---:|---:|
| Causal | 742.510 | 28.602 | 28.233 | 25.76× |
| Window | 299.805 | 21.185 | 20.889 | 14.15× |
| Text/image | 383.816 | 26.365 | 27.198 | 15.17× |
| Cross-sample causal/image | 865.202 | 33.484 | 33.079 | 25.84× |
| Video frames | 519.505 | 24.190 | 23.972 | 21.47× |

The large cross-backend difference persists across the completed trials. However,
**no mask showed a weighted-Mojo win over round robin in all three trials at
either K=1 or K=16** at this length. For K=16 the paired ratios were:

| Mask | Median paired round robin / Mojo | Range across three trials |
|---|---:|---:|
| Causal | 1.014× | 0.996–1.043× |
| Window | 0.990× | 0.989–1.017× |
| Text/image | 1.006× | 0.990–1.023× |
| Cross-sample causal/image | 0.992× | 0.973–1.004× |
| Video frames | 1.008× | 0.989–1.010× |

K=4 favored weighted Mojo in all three causal, window, and text/image trials,
with roughly 0.6–4.8% lower latency across those pairs. These modest differences
remain subject to shared-host and clock variation; the results do not establish
a general scheduling advantage. The short text/image K=16 gain does not carry
over to this longer geometry.

The saved initial text/image plan also changes strategy with length. At L=4,096,
modeled round-robin Q max/mean is 1.125, reduced to 1.024 by weighting. At
L=16,384 it is already 1.028, and Mojo leaves forward/dQ on round robin: the
maximum modeled improvement is only about 2.7%, below the source's 5% threshold.
It still reorders dK/dV, reducing modeled max/mean from 1.079 to 1.004. These
[saved plan values](results/backend-mojo_action-bench_mask-text_image_length-16384_seed-0_mode-fresh_reuse-1.json)
help explain the limited difference between scheduling variants; they are block
visit estimates for metadata variant 0, not new hardware core measurements.

For seeds 0/1/2, default Mojo used devices 0/6/2 and round robin used 0/5/6.
Inductor used 0/2/6 for fresh causal, window, text/image, and cross-sample masks;
fresh video used 2/2/6. Seed-0 Inductor reuse cases span devices 0 and 2 because
that trial was resumed. All device IDs are retained per case. Active frequency
variation was observed during the long runs, as detailed below; these speedups
are measured outcomes under those operating conditions, not clock-matched
estimates of software-only gains.

![All main latency configurations, three trials each](results/latency.png)

### Measured hardware core balance

The `Occupancy` mode of the installed CANN 9.1 operator profiler exported
28 rows of Cube/Vector core-group durations for each kernel. Unlike the modeled
block visits later in this report, these are hardware measurements. Raw records,
CSV tables, device IDs, frequencies, and plots are retained in
[CORE_PROFILES.md](results/op-profile/CORE_PROFILES.md).

The following measurements use text/image metadata variant 0, L=4,096,
Hq/Hkv=16/8. Each cell comes from **one profiled invocation**, collected separately
from the latency benchmark. All report 1,650 MHz, but profiles may use different
available physical cards. They are execution durations, not arithmetic-pipeline
busy percentages.

| Kernel | Round-robin Cube max/mean | Mojo Cube max/mean | Round-robin slowest Cube (μs) | Mojo slowest Cube (μs) |
|---|---:|---:|---:|---:|
| Forward | 1.113 | 1.030 | 209.077 | 194.687 |
| dQ | 1.098 | 1.029 | 240.928 | 226.082 |
| dK/dV | 1.135 | 1.061 | 341.586 | 308.819 |

Weighted scheduling improved the observed balance in all three Mojo kernels.
The residual dK/dV tail is consistent with whole-task scheduling, but this
single profile does not isolate every source of that tail. A better device
balance does not guarantee a faster fresh-mask call because planning has a host
cost; valid mask reuse amortizes that cost.

Inductor forward Cube durations were 1.81–2.12 ms (max/mean 1.096), and its
combined backward was 38.33–41.44 ms (max/mean 1.052). The backward spread is
small compared with its absolute duration. These profiles do not establish
inter-core tail imbalance as the main cause of the large Mojo/Inductor gap.
Total core durations can include waiting; a small spread does not prove equal
useful work or rule out imbalance within phases. Tile sizes, backward
decomposition, mask representation, and generated kernel efficiency differ
as well, and this comparison does not isolate their contributions.

![Measured forward core balance](results/op-profile/forward_core_balance.png)

The generated [coverage and raw results](results/RESULTS.md) distinguish
successful, interrupted, deferred, and absent cases. Single-operator profiles
are separate from the CPU/NPU trace experiments below.

The runtime reports **28 Cube cores and 56 Vector cores** for the exposed
Ascend950PR device. The driver's vector count is derived as twice its Cube
count. These results cannot establish performance on 32 physical Cube cores.
The `num_warps=32` compiler option appearing in some Triton metadata is not a
physical-core count.

## Whole-task tail results: all three trials

All 54 tail cases passed reference checks. These use a dynamic window mask,
Hq/Hkv=1/1, and a fresh mask per call (K=1). Values below are the median of three
trial medians, including mask construction, host planning, forward, and backward.

| Sparse Q blocks | Inductor (ms) | Mojo (ms) | Round robin (ms) |
|---|---:|---:|---:|
| 27 | 2.323 | 2.410 | 2.289 |
| 28 | 2.381 | 2.153 | 2.259 |
| 29 | 2.499 | 2.672 | 2.296 |
| 31 | 2.642 | 2.699 | 2.386 |
| 32 | 2.542 | 2.530 | 2.624 |
| 33 | 2.620 | 2.726 | 2.990 |

The large Mojo/Inductor advantage in the 16-query-head main benchmark does not
extend to these one-head cases: all three implementations are in a similar
end-to-end range. Many trial ranges overlap; no consistent weighted-scheduling
win is established across these shapes. Device assignments and paired ratios
are retained in [comparisons.json](results/comparisons.json).

For example, at 28 blocks the synchronized mask diagnostic was 1.720 ms for
Mojo versus 1.223 ms for Inductor, while backward was 0.359 versus 1.097 ms.
Thus faster backward execution coexists with more mask-preparation cost. These
separately synchronized diagnostics cannot be added to reconstruct end-to-end
latency.

The saved initial-mask plans keep the Q task list disabled throughout. Default
Mojo enables its dK/dV task list above 28 blocks, but not at 27 or 28. Crossing
that boundary changes both task placement and host preparation. Sequence length
also changes mask work, so an end-to-end jump cannot be attributed solely to a
physical core tail. These cases are not per-core timing measurements.

![Tail cases across the observed core boundary](results/tails.png)

## CPU/NPU traces collected on 2026-11-19

All nine trace cases completed: window, text/image, and video, for each backend.
The exported tables contain three mask-build/training-step annotations and
three invocations of every expected attention kernel, covering all three input
metadata variants. The profiler emitted a stop-in-RECORD warning; the completeness
check verifies the actual exported events rather than relying on its exit code.
See [TRACE_RESULTS.md](results/TRACE_RESULTS.md) and
[trace_summary.json](results/trace_summary.json) for source-linked tables.

For text/image at L=4,096, Inductor and default Mojo traces both used physical
card 6. These are instrumented device-kernel times, with three different mask
variants; they exclude mask preparation and CPU scheduling and are not new
end-to-end benchmark samples.

| Kernel | Median device task time (μs) | Median aic_mac_ratio |
|---|---:|---:|
| Inductor forward | 1,928.536 | 0.088 |
| Mojo forward | 169.504 | 0.603 |
| Inductor combined backward | 41,024.128 | 0.114 |
| Mojo dQ | 192.337 | 0.755 |
| Mojo dK/dV | 264.556 | 0.742 |

CANN defines `aic_mac_ratio` as the fraction of cycles executing Cube
instructions. Its separate `cube_utilization(%)` field uses total cycles,
frequency, core count, and task duration; neither should be presented as useful
attention FLOPs divided by peak throughput. [CANN 9.1 metric definitions](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0067.html).

The lower Inductor Cube-instruction fraction, together with its relatively
small per-core duration spread, supports investigating kernel execution and
pipeline efficiency as major contributors beyond load balance. This does not
isolate the cause: different tiling, instruction counts, vector work, and
synchronization can all affect the counters. Arithmetic-work counts and a
controlled kernel change would be needed for a causal attribution.

Host planning annotations are also retained. They are nested and include
profiler overhead. The training-step annotation ends before the final NPU
synchronization, so its host duration cannot be substituted for the synchronized
wall-clock benchmark or added to device durations to reconstruct that benchmark.

## A dynamic mask is a program plus changing data

Consider a rule that permits attention only between tokens in the same document:

```python
def mask_mod(b, h, q_idx, kv_idx):
    return (document_ids[q_idx] == document_ids[kv_idx]) & (q_idx >= kv_idx)
```

The rule's operations are stable, while `document_ids` changes with each batch.
There are three different kinds of work:

1. **Compilation:** translate the rule and attention computation into executable
   kernels. Captured tensors can be runtime arguments; their values need not be
   embedded as constants in the executable.
2. **Mask preparation:** compute which sparse blocks are empty, full, or partial
   for the current input. An old sparse index table cannot safely describe a new
   topology. Full versus partial classification also affects which elementwise
   mask checks can be omitted.
3. **Scheduling:** distribute the current blocks/tasks among cores. A reusable
   executable does not imply reusable work estimates or scheduling metadata.

Replacing a Python callback or Python scalar can introduce new guarded graph
specializations. Changing a tensor's contents is a different event. The compiler
experiments keep one compiled wrapper alive across six input updates and retain
guard logs and kernel-cache metadata rather than inferring compilation from a
slow call. This distinction is also described in
[PyTorch's FlexAttention documentation](https://pytorch.org/blog/flexattention/).

The main experiment explicitly uses fixed shapes (`dynamic=False`) while mask
values and topology change. That option does **not** freeze tensor contents.
An early batch run let unrelated sequence lengths trigger automatic shape
generalization and hit a backward-kernel broadcast error, then the graph-cache
limit. Independent cases now reset Dynamo; shape behavior is not mixed into
the main dynamic-mask comparison. No framework code was patched to hide errors.

The completed `inductor / fresh / text_image / L=1024` experiment captured one
graph and recorded nine Triton kernel artifacts after its first invocation.
Neither count grew across five subsequent same-shaped metadata replacements;
all six calls passed output and gradient checks. The generated attention code
contains runtime `tl.load` operations for document IDs, the window tensor,
document starts, and image IDs before applying the Boolean mask. This is direct
evidence of compiled rules reading current data, not a constant precompiled mask.
The [case record](results/backend-inductor_action-compile_mask-text_image_length-1024_seed-0_mode-fresh.json)
and matching `.log` retain the evidence.
The in-place Inductor experiment likewise retained one graph and nine kernel
artifacts across all six correct calls. Mojo default and round robin each
retained three Triton artifacts across the fresh-metadata experiment; their
Dynamo graph count was zero because those paths run eagerly. The completed Inductor strategy-switch experiment added one graph and two
Triton artifacts when changing from text/image to causal (totals: two graphs,
11 artifacts), then reused them on subsequent switches. Both Mojo variants
retained their original three Triton artifacts and zero Dynamo graphs across
the same strategy changes. All six calls in each case passed reference checks.
The scalar test likewise took Inductor from one graph/nine artifacts to two
graphs/11 artifacts. Both Mojo variants went from three to six Triton artifacts,
then reused those variants on later switches, with zero Dynamo graphs.

For the Mojo scalar cases, changing the window from 256 to 128 reduced the
initial mask's seven full sparse blocks to zero. The generic builder records
`has_full_blocks`, and the attention launch passes it as the `HAS_FULL_BLOCKS`
compile-time flag. Forward, dQ, and dK/dV each acquired a second variant while
the scheduling-mode choices stayed fixed. Thus runtime mask structure can
indirectly change kernel specialization even though Mojo does not compile the
Python callback into attention. The main benchmark warms its three tested
metadata variants; its timings do not include compilation of unseen variants.

All 12 compiler cases passed six output/gradient checks per tensor, covering
fresh metadata, in-place updates, callback switching, and scalar changes.

## PyTorch → Inductor → Triton-NPU in this installed version

```mermaid
flowchart LR
    I[Changing input metadata] --> B[create_block_mask]
    R[mask_mod callback] --> B
    R --> D[Dynamo captures mask subgraph]
    D --> L[NPU Inductor lowering]
    B --> K[Generated Triton attention]
    L --> K
    I --> K
    K --> N[NPU compiler and launcher]
```

The installed lowering receives sparse counts/indices, a captured mask graph,
and `mask_mod_other_buffers`. It renders the mask graph into its Triton template
and passes captured buffers as runtime arguments. The kernel skips empty
blocks, avoids mask evaluation for full blocks, and evaluates the generated
predicate for partial blocks. Mask construction is a separate operation; it is
not automatically eliminated because attention itself has been compiled.
The measured builder uses the public default `create_block_mask(_compile=False)`;
the compiled region is attention and its backward. This is not a measurement
of an additionally compiled or hand-specialized mask builder.

At head dimension 128 the installed defaults select **64×64 forward tiles**
and **16×16 backward tiles**. Its forward logical grid is
`(ceil(Q_LEN / BLOCK_M), batch * query_heads, 1)`. Backward combines dQ tasks
and dK/dV tasks in one template, with different program-ID regions and a KV-head
axis. See the captured [NPU lowering](results/sources/torch_npu/_inductor/kernel/flex_attention.py)
and [grid functions](results/sources/torch/_inductor/kernel/flex_attention.py).

These logical programs are not automatically physical cores. The installed
Ascend backend has conditional automatic block mapping: the compiler can add
an internal block loop and the launcher can cap physical blocks to the available
core count. The setting and kernel safety blacklist determine whether that path
is enabled. Generated metadata, profiler records, and emitted code must be
checked together. See the captured [compiler](results/sources/triton/backends/ascend/compiler.py),
[launcher](results/sources/triton/backends/ascend/driver.py), and
[configuration](results/sources/triton/backends/ascend/utils.py).

This installed lowering is not the newer mask-out/task-list implementation
described in the earlier source-research notes. Conclusions about that newer
snapshot must not be attached to these measurements.

## Mojo's implementation on `hw/950-perf`

```mermaid
flowchart LR
    I[Changing metadata and callback] --> M[Evaluate Q-row stripes]
    M --> C[Classify sparse blocks]
    C --> P[Pack partial-mask values]
    C --> S[Counts → CPU scheduling plan]
    P --> F[Handwritten A5 forward kernel]
    S --> F
    F --> Q[Handwritten dQ kernel]
    F --> V[Handwritten dK/dV kernel]
    S --> Q
    S --> V
```

The generic Mojo builder evaluates the callback in horizontal stripes, classifies
blocks, and stores actual Boolean values for partial blocks. This limits peak
dense-mask memory, but it still evaluates the Q×KV position space. Stripe counts
are read back to the CPU. The attention kernels consume these packed values;
they do not compile an arbitrary Python mask callback into their attention loop.
The repository also contains a separate specialized builder for known mask
families; the comparison uses the generic callback builder on both API paths.

Forward, dQ, and dK/dV use 128×128 compute tiles. Forward/dQ execute a persistent
loop over whole Q tasks. When enabled, the Q scheduler sorts tasks by valid
KV-block count and packs heavy tasks onto lightly loaded programs. It retains
per-program task-count capacities and requires at least 5% modeled maximum-load
improvement before selecting the weighted order.
Passing the first geometry gate can still incur a device-to-host count readback
and CPU packing before that second gate rejects the order. Thus a result with
`q_tasklist=false` does not by itself mean scheduling preparation was free.

dK/dV uses a separate decision based on tail geometry or a largest/mean task
weight ratio above 1.3. Its heavy/light packing keeps whole KV tasks; it does not
split one dominant task across cores and then reduce partial gradients.

Plans are cached on the BlockMask and keyed by count-tensor storage, versions,
geometry, and device information. A fresh mask normally causes fresh readback
and packing; repeated attention calls using the same valid mask can reuse the
plan. Forward prebuilds backward scheduling metadata, so its host overhead must
not be charged again as a separate backward preparation cost.

These are properties of the [unchanged A5 source](../../mojo_opset/mojo_opset/backends/ttx/kernels/npu/a5/flex_attention.py).
The harness checks both the public Mojo wrapper and the underlying A5 function
origin, rather than accepting a fallback implementation.

## Interpreting performance and balance

The primary metric is synchronized wall time for:

```text
one input update + one mask build + K × (forward + backward)
----------------------------------------------------------
                            K
```

Input metadata staging is outside timing. Metadata updates, mask preparation,
host synchronization, scheduling and device execution are counted. K=1 models
a different mask for every attention call; K=4 and K=16 model reuse across
layers/calls. Each reused mask is valid for all of those calls.
Q/K/V buffers are reused within each case and L2 is not artificially flushed;
these are controlled attention microbenchmarks, not whole-model latency claims.
The card clock is not locked. During the first long Inductor batch, read-only
telemetry reported 98°C and a 1,350 MHz current core clock versus a reported
1,650 MHz frequency. The 16,384-token causal medians varied from roughly 750 ms
at K=1 to 1,005 ms at K=16 in that first trial. This observation cannot establish
that mask reuse itself slowed the kernel: operating conditions changed during
the sequential run. During the resumed seed-0 long Inductor batch, another
active snapshot reported 100°C and 650 MHz versus the nominal 1,650 MHz; see the
[common telemetry](results/telemetry-active-20261119-long-seed0-common.txt) and
[device/process table](results/telemetry-active-20261119-long-seed0.txt).
Health still reported OK. These observations establish changing operating
conditions, not a controlled estimate of how much temperature caused a timing
difference. Post-case idle clock readings are not active-kernel frequencies.
Raw samples and telemetry are retained, and repeated trials do not by themselves
remove this confounder.

Subsequent guarded jobs prefer the coolest eligible device, with all health,
utilization, memory, and process requirements unchanged. The
[policy-change record](results/selection-policy-20261119.json) identifies when
this took effect. The seed-0 long Inductor job retained its original
device; selection changes only between jobs. Cooler starting temperature does
not prevent heating during a sustained run or make clocks comparable.
All L=4,096 main cases and the L=16,384 seed-0 cases used the original policy;
the L=16,384 seed-1 and seed-2 batches use the updated policy. Device IDs remain
part of every paired comparison, and the change must not be treated as a
controlled thermal intervention.

The cross-backend comparison includes differences in tile sizes, mask
representation, backward decomposition, launch count, and implementation quality.
It cannot isolate load balance by itself. For that reason, the harness also
compares Mojo against **the same kernels with weighted scheduling disabled**.
That ablation bypasses count readback/packing, rather than building a plan and
discarding it. It is applied only in the experiment process.

Modeled per-program block visits help explain skew, but equal block counts do
not guarantee equal time: partial masking, memory locality, synchronization,
and pipeline utilization also matter. A reduction in modeled maximum/mean load
is not a measured speedup. CANN profiling is collected separately. The completed operator profiles above
contain measured core-group durations; modeled counts remain a separate metric.

A concrete modeled example is the validated causal case at L=1,024 and
Hq/Hkv=16/8. Across 28 logical persistent programs, weighted scheduling changes
the Q-task maximum/mean block count from **1.556 to 1.021**, and the dK/dV count
from **1.944 to 1.556**. The latter remains uneven because whole tasks are not
split. These are work-count ratios from the
[saved schedule](results/backend-mojo_action-validate_mask-causal_length-1024_seed-0_mode-fresh.json),
not measured timing improvements. The generated
[load plot](results/modeled_load.png) labels its selected case explicitly.

## Validation boundaries

The matrix uses shared batch/head masks, equal Q/K/V head dimension, block size
128, and valid attention rows. It does not establish support for arbitrary
batch/head-dependent masks, other sparse block sizes, unequal value dimensions,
or every public FlexAttention option.

Outputs and dQ/dK/dV must match independent FP32 reference math before a case
can produce timings. The reference's analytic gradients are independently
checked against CPU autograd with GQA. Large references are chunked to bound
memory; they do not call either implementation under comparison.

The unavailable private `byted-xpu-graph` dependency is declared by this exact
Mojo Opset checkout in [pyproject.toml](../../mojo_opset/pyproject.toml), not by a
different project. It is not involved in the tested eager Mojo or direct
Inductor paths. All runs use one checked device
at a time, `MAX_JOBS=4`, and four Inductor compilation workers. See the
[reproduction instructions](README.md) and [raw results](results/RESULTS.md).

The small-input correctness matrix completed **90 cases**: three backends ×
five mask families × two lengths × three seeds. Each case checked three mask
versions and four tensors, for 1,080 passing output/gradient comparisons.
The largest absolute error across outputs was approximately 0.01404; this
passes the combined absolute-plus-relative tolerance, not an absolute-only
0.005 threshold. Maximum gradient absolute errors were below 0.003 across the
matrix. These checks establish correctness for the tested cases, not a blanket
guarantee for arbitrary masks.

## Kernel audit and stopped tile extension (2026-11-19)

The user stopped the tile comparison to prioritize generated-kernel inspection
and an isolated current Torch-NPU source build. The partial extension contains
7 passing cases, 8 compiler failures, and 1 interrupted case; it is **not a
completed scan**. Its [audited summary](results/inductor-tile-scan/tile_summary.json)
retains generated-source checks, compiler metadata and hardware-profile records.
No performance or load-balance attribution should be inferred from failed cases.

The baseline here is the installed **Torch-NPU 2.7.1.post8** lowering, not the
current GitHub implementation. Mojo remains `hw/950-perf` at
`ca28549eb6621bb869cac5a60fbc90e7ccdfdbca`.

| Property | Installed Inductor baseline | Mojo A5 implementation |
| --- | --- | --- |
| Partial-block mask | Inlines the dynamic mask callback in attention inner loops | Precomputes a compact array of boolean partial-block masks |
| Mask temporaries | Broadcast comparisons, index differences, metadata loads and `int64` conversions | Main attention loop loads the prepared boolean tile |
| Backward organization | One generated kernel with separate dQ and dK/dV program regions | Separate dQ and dK/dV kernels with independent tuning |
| Default tiles in this experiment | Forward 64×64; backward 16×16 | Forward and backward 128×128 |
| Work assignment | Generated program grid | Persistent programs with optional weighted task lists |
| Compiler tuning | Generic template settings; backward disables automatic sub-block binding | Explicit cache/buffer/fusion/UB-refinement hints |

The generated backward source is preserved in
[the failed 128×128 text/image case](results/inductor-tile-scan/cache/b128x128_text_image_L4096/inductor/3o/c3ota6v4ayz5o3cuobszzckzpy6dzbcxr7jyxkha6yufze3u656y.py).
For example, its dQ mask region (lines 521–549) evaluates segment membership,
causality, a window bound, prefix exceptions and modality membership. It explicitly
casts the broadcast query/key difference to `tl.int64`. The dK/dV region repeats
the mask computation. The experiment supplies integer metadata in `int64`.

The failed lowered IR includes actual allocations of
`memref<128x128xi64, #hivm.address_space<ub>>`; the
[extracted allocation evidence](results/kernel-audit/int64_allocations.json)
retains the relevant diagnostic lines. One such logical tile alone is
128×128×8 = **128 KiB**. A float32 tile is 64 KiB, and a byte boolean tile is
16 KiB. Other attention intermediates, layout conversions, alignment and
buffering also affect the compiler's peak memory plan. Individual allocations
must **not** be added together without checking their lifetimes.

| Failed configuration | Required UB in compiler diagnostic | Available UB in that diagnostic |
| --- | ---: | ---: |
| Backward 128×128, text/image | 512.5 KiB | 248 KiB |
| Backward 128×128, window | 448.5625 KiB | 248 KiB |
| Backward 64×128, text/image | 448.5 KiB | 248 KiB |
| Backward 32×128, text/image | 384.5 KiB | 248 KiB |
| Forward 128×128, window | 358.0625 KiB | 248 KiB |

These values are converted from the compiler's **bit** counts. The 248 KiB
value is the planner's available budget for this target/kernel, not total
device memory or a claim about aggregate architectural UB capacity. It also
matches `ub_size=253952` in the installed CANN 9.1
[`Ascend950PR_9579` platform configuration](results/kernel-audit/cann-platform.json).
That configuration separately lists L1 as 524288 bytes (512 KiB), L0C as
262144 bytes (256 KiB), and 28 Cube / 56 Vector cores. L1, L0C and UB are
distinct memories and cannot be substituted when estimating this UB limit.
UB is local
working storage: adding cards, increasing HBM, or distributing tasks over more
cores does not make an oversized per-core tile fit.

Mojo's `load_packed_partial_mask` loads the precomputed boolean tile directly.
Here "packed" means compact storage of partial blocks; it is **not bit packing**.
The logical boolean tile size is not a measurement of its final compiled UB
footprint. Moving mask computation into preparation reduces main-loop
intermediates, but adds preparation and global-memory traffic; both must count
in an end-to-end comparison. Splitting backward permits independent buffer and
lifetime tuning, but this audit does not establish that simultaneous allocation
of both old backward branches caused the peak. Buffer lifetimes would be needed
for that stronger claim.

Three other text/image backward tiles (64×64, 32×64, 32×32) failed with
`vector.transfer_write` permutation-map/vector-rank verification errors.
Those are compiler IR failures, not UB capacity diagnostics. A Torch-NPU
upgrade alone is not proof that the Triton/BiSheng failures are resolved.

Current upstream source was pinned at
[`5f727209`](https://github.com/Ascend/pytorch/commit/5f727209c659113d55af2ab9b933f25b05969551).
Its [FlexAttention lowering](results/kernel-audit/latest_flex_attention.py)
has a `mask_out` path for sparse block masks without `score_mod`, plus dedicated
forward/dQ/dK-dV templates, compact mask metadata and task-list dispatch options.
It also filters dK/dV task-list **reduction** configurations against a UB budget;
that specific filter is not a guarantee that every attention tile fits.
These source changes move the implementation closer to Mojo's separation of
mask preparation from attention. Their execution on fixed CANN 9.1 must be
validated separately; source similarity is not a correctness or speed claim.

The installed package was published on
[2026-07-27](https://pypi.org/project/torch-npu/2.7.1.post8/), roughly four months
before this audit. The `2.7.1` prefix denotes its PyTorch version line; it does
not by itself date the release. The official
[compatibility table](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)
pairs this package with CANN 9.1, whereas the released PyTorch 2.14 line is
paired with CANN 9.2. Per the user's instruction, **CANN remains 9.1.0**.
The separate source-build environment and its actual validation status are
tracked in [the manifest](../latest_torch_npu/manifest.json).

The user subsequently selected the released **2.7.1.post11** wheel instead.
That separate environment uses PyTorch 2.7.1+cpu and the same Triton-Ascend
3.2.2 / CANN 9.1.0 as the baseline. Its installed lowering also contains
`mask_out`, compact-mask and task-list paths, including the dK/dV reduction
UB filter. Basic NPU execution passed on card 2, followed sequentially by a
three-variant text/image FlexAttention check on card 6. All 12 output/gradient
comparisons passed against the independent FP32 reference at L=256,
Hq/Hkv=2/1, D=128, with `atol=rtol=0.005`. See the
[post11 manifest](../torch_npu_post11/manifest.json) and
[source audit](../torch_npu_post11/results/flex-source-audit.json).
That initial small probe did not retest the original L=4096 UB failures or measure performance; the later retest is recorded below.
The official post11 release pairing is CANN 9.2; the successful small tests
only establish the recorded paths on the unchanged 9.1 runtime.


## Post11 L4096 mask_out retest (2026-11-19)

**All three selected original failing configurations compile and pass correctness
with post11 `mask_out=True` on unchanged CANN 9.1.0.** PyTorch remains 2.7.1+cpu,
Triton-Ascend 3.2.2 / Triton 3.2.0. Mojo's `hw/950-perf` source is unchanged.
The input is B=1, Hq/Hkv=16/8, L=4096, D=128, BF16, seed=0. Each successful
case checks three dynamic metadata/mask variants, comparing output, dQ, dK
and dV with an independent CPU FP32 analytic reference: **36 tensor comparisons
passed**, using combined `atol=rtol=0.005`.

| Case | Forward tile | Backward dQ and dK/dV tiles | mask_out=True | mask_out=False, same post11 stack |
| --- | --- | --- | --- | --- |
| text/image backward | 64×64 | 128×128 | Compiles; 12 checks pass | L0C: 384 > 256 KiB |
| window backward | 64×64 | 128×128 | Compiles; 12 checks pass | L0C: 384 > 256 KiB |
| window forward | 128×128 | 16×16 | Compiles; 12 checks pass | UB: 358.0625 > 248 KiB |

That run reproduced the original three configurations individually. The subsequent
all-forward-and-backward-128×128 validation is recorded in the next section.
The old post8 backward failures reported UB 512.5 and 448.5625 KiB respectively.
The post11 mask-in backward controls report `cc overflow` instead: 3145728 bits
required versus 2097152 available. In the official
[HIVM address-space definition](https://ascendnpu-ir.gitcode.com/en/developer_guide/dialects/HIVMDialect.html),
`cc` denotes **L0C**, distinct from UB. The window forward diagnostic remains
2933248 versus 2031616 bits. All sizes above divide bit counts by 8192.

The audit inspects final generated `call()` sites and their actual kernel
constants, not merely user-supplied options. All successful attention calls
use the requested tiles and read `arg_SPARSE_MASK`; there is no silent smaller-tile
fallback. Forward, dQ and dK/dV are separate selected kernels. Their compiled
metadata records `num_warps=4`, `num_stages=2`; the backward kernels also carry
`limit_auto_multi_buffer_of_local_buffer="no-l0c"`.

Post11's ordinary FlexAttention configuration generator reads **unprefixed**
`BLOCK_M`, `BLOCK_N`, `BLOCK_M1/N1`, and `BLOCK_M2/N2`. An initial run using legacy
`fwd_`/`bwd_` options failed the tile audit because those options were ignored in
this path. It was excluded, annotated and preserved in `preliminary/`; all
reported results come from the corrected `exact/` runs. Post11 generates two
stages, whereas the original post8 forward/backward configurations used three/one.
Thus old-versus-new is not an identical-compiler-configuration comparison.
The post11 on/off controls both use two stages and four warps.

The result establishes that the **new mask_out path as a whole** makes these
cases runnable. It combines mask precomputation, split backward kernels and
changed compiler/buffering hints. This experiment does not isolate the benefit
of moving mask computation alone or measure the successful kernels' exact peak
UB allocation. In particular, it does not attribute the old backward UB peak
to simultaneous lifetime of the two branches without allocation/lifetime proof.
No latency, MFU, pipeline utilization or load-balancing benefit was measured.

Every workload, including diagnostic repeats, used a fresh `npu-smi info`
availability check through `run_npu.py`, with a healthy process-free card and
one visible device at a time. Runs were sequential; `MAX_JOBS=4` and
`TORCHINDUCTOR_COMPILE_THREADS=4`. The final availability snapshot is retained.
CANN still resolves to `/usr/local/Ascend/cann-9.1.0`.

Evidence: [summary](../torch_npu_post11/results/ub-retest/summary.json),
[exact tile and selected-kernel audit](../torch_npu_post11/results/ub-retest/exact/audit.json),
[control memory diagnostics](../torch_npu_post11/results/ub-retest/diagnostics/audit.json),
[original post8 failures](../torch_npu_post11/results/ub-retest/old_failures.json), and
[post11 configuration generator](../torch_npu_post11/results/ub-retest/source_flex_attention_config_generator.py).
Default control logs only exposed `NoValidChoicesError`; separate diagnostic
repeats with `TORCH_LOGS=+inductor` exposed the compiler's underlying overflow.
Generated sources, IR, metadata, logs and SHA-256 inventory are retained alongside
these summaries. Remote full caches remain under `logs/post11-ub-retest-exact`
and `logs/post11-ub-retest-diagnostics`.


## Post11 all-128 dynamic-mask validation (2026-11-19)

**Both text/image and window pass with forward, dQ and dK/dV all fixed to
128×128**, using post11 `mask_out=True` and unchanged CANN 9.1.0. This closes
the gap left by the individual failure reproductions above.

Inputs remain B=1, Hq/Hkv=16/8, L=4096, D=128, BF16, seed=0. Each mask runs
three metadata variants at fixed tensor shapes. Window widths are 1024, 819 and
682 tokens; text/image also changes segment boundaries and image spans.
The independent CPU FP32 analytic reference checks output, dQ, dK and dV:
**24 comparisons passed** with combined `atol=rtol=0.005`.

| Mask | Forward / dQ / dK-dV tiles | Compilation | Dynamic variants | Tensor checks | Physical card |
| --- | --- | --- | ---: | ---: | --- |
| text/image | 128×128 / 128×128 / 128×128 | Passed | 3 | 12 passed | 2 |
| window | 128×128 / 128×128 / 128×128 | Passed | 3 | 12 passed | 6 |

Maximum absolute errors across the three variants were:

| Mask | Output | dQ | dK | dV |
| --- | ---: | ---: | ---: | ---: |
| text/image | 0.00821304 | 0.00124057 | 0.00142299 | 0.00246000 |
| window | 0.00802279 | 0.00081617 | 0.00124878 | 0.00193202 |

The tolerance combines absolute and relative error; this is not a claim that
all absolute errors are below 0.005. Final generated call sites confirm all
six tile constants are 128, with separate forward/dQ/dK-dV mask-out kernels
reading `arg_SPARSE_MASK`. Compiled metadata records four warps and two stages
for each attention kernel. No smaller-tile fallback or UB/L0C overflow occurred.

The two cases ran sequentially in fresh per-case caches. Each launch performed
`npu-smi info`, checked health/utilization/HBM/attached processes, and restricted
visibility to one available card. `MAX_JOBS=4` and
`TORCHINDUCTOR_COMPILE_THREADS=4` were enforced. CANN and Mojo source were unchanged.
No performance, MFU or load-balancing measurement was performed, and no new
mask-in control was needed for this requested all-128 correctness validation.

Reproduction from the remote project root:

```bash
source npu_env/torch_npu_post11/activate.sh
TORCH_LOGS=+inductor python npu_env/torch_npu_post11/ub_retest.py \
  --output logs/post11-all128-new \
  --case all128_text_image --case all128_window --mask-out on
python npu_env/torch_npu_post11/audit_ub_retest.py logs/post11-all128-new
```

Use a new output directory. Evidence: [summary](../torch_npu_post11/results/all128/summary.json),
[selected-kernel audit](../torch_npu_post11/results/all128/audit.json),
[text/image correctness](../torch_npu_post11/results/all128/all128_text_image_maskout_on.json),
[window correctness](../torch_npu_post11/results/all128/all128_window_maskout_on.json).
Logs, generated source/IR/metadata and a checksum inventory are retained beside
those records; full remote caches remain in `logs/post11-all128-maskout`.


## Post11 all-128 Inductor performance follow-up (2026-11-19)

The user limited this follow-up to **Inductor only**; Mojo was not rerun.
Both text/image and window use L=4096, B=1, Hq/Hkv=16/8, D=128, BF16,
`mask_out=True`, and 128×128 in forward, dQ and dK/dV. CANN remains 9.1.0.
Six trials (three seeds per mask) passed 72 independent CPU FP32 output/gradient
checks. Each trial measured 30 samples per scope after warmup; compiler state
was unchanged throughout timing. All workloads used the availability guard,
one idle device at a time, with both compilation parallelism limits set to 4.
The user allowed up to 2–3 free cards, but these short runs remained sequential
so reference calculation, compilation and profiling did not overlap timing.

| Wall time, ms; median of three trial medians | text/image | window |
| --- | ---: | ---: |
| CPU metadata preparation only | 0.090 | 0.086 |
| H2D and callback, synchronized | 0.172 | 0.398 |
| Fresh block-mask API, synchronized | 5.470 | 0.990 |
| Full forward API, synchronized | 0.373 | 0.310 |
| Full backward API, synchronized | 0.942 | 0.740 |
| Full E2E, including CPU metadata and H2D | 6.920 | 2.656 |
| E2E with metadata already staged (historical scope) | 6.546 | 1.880 |

Synchronized components are not additive. API walls include host dispatch,
waiting and internal auxiliary kernels; CPU metadata time is not total host
preparation/dispatch cost. Full-E2E trial medians ranged 6.851–7.468 ms for
text/image and 2.134–2.681 ms for window. Raw outliers were retained.

**Accounting clarification:** the historical Mojo E2E timer includes fresh
block-mask construction and any delayed mask precomputation inside attention.
Both the current full backward API and E2E include all executed reductions.
The post11 trace contains the independent `sum(output * grad_output)` reduction
(about 30.2/34.1 μs for text/image/window), compact-mask preparation, clears and
conversions. These are excluded only from explicitly labeled main-kernel times.
No task-list split/reduce kernel was observed in this selected mask_out route.

Main-kernel useful MFU is 39.20%/40.76% forward and 26.49%/29.71% backward
(text/image/window). Including internal auxiliary device tasks gives
30.20%/36.66% forward and 20.96%/24.55% backward. These use mask-aware useful
attention FLOPs and the same nominal 378-TFLOPS 28-Cube reference as before;
profiling times are instrumented and distinct from unprofiled E2E walls.

The two pipeline traces cover three mask variants each. Separate PMU collection
contains **18 attention-kernel invocations**, each with **28 core-group** durations.
Text/image dK/dV has the strongest tail: Cube max/mean = 1.139, 1.383, 1.316.
Window main kernels remain within 1.049–1.094. This is measured duration spread,
not an isolated load-balancing speedup. The profiler's frequency field is NA;
clocks were not locked and MFU uses a nominal rather than calibrated peak.

The main remaining end-to-end cost for text/image is fresh block-mask API work;
main attention kernels no longer resemble the old post8 small-tile baseline.
Complete per-variant pipeline metrics, raw samples, exclusions and core plots
are in the [Chinese performance report](../torch_npu_post11/results/performance/REPORT.md),
[machine-readable analysis](../torch_npu_post11/results/performance/analysis.json), and
[per-core evidence](../torch_npu_post11/results/performance/cores/core_profile_summary.json).


## Unified Mojo/post11 MFU accounting (2026-11-19)

A CPU-only reanalysis now compares the saved Mojo and post11 traces at identical
FLOP/time scopes; no new NPU workload was run. Every old Mojo device compute task
is assigned exactly once to mask building, forward or backward using the trace's
`torch_to_npu` asynchronous links. Host annotation containment alone would lose
late device work. Main-kernel results independently match the previous analysis.

The repository's `test_flex_attention_mfu.py` uses **4HDE forward, 6HDE dQ,
8HDE dK/dV** (E is the dense mask's allowed-position count), and a 378-TFLOPS peak.
Thus its backward numerator includes recomputation and totals **14HDE**. Our
previous **useful-attention** backward numerator is **8HDE**, excluding recomputation.
At the same duration, the repository-coefficient backward result is 1.75 times
higher; forward is unchanged. Neither numerator counts padded tile positions,
so the repository coefficient is not a PMU-measured actual hardware FLOP count.
The repository prints separate kernel MFUs; combined MFU requires summed FLOPs
and summed time, never a sum of the two MFU percentages. It also uses a different
mask-reuse/cache-flush sampling protocol, so coefficient conversion alone does
not reproduce its benchmark conditions.

Full forward now explicitly charges **fresh external mask building plus all
internal forward device tasks**. This is necessary because Mojo precomputes its
packed mask in its builder. Earlier post11 forward-stage 30.20%/36.66% included
internal auxiliaries but excluded the external builder. Full backward includes
its internal preparation/reductions and reuses the mask without charging the
forward preparation twice. All these denominators are device task durations,
not end-to-end wall time; CPU, H2D and idle gaps are excluded.

| Effective useful FLOPs | Mojo forward main / full | post11 forward main / full | Mojo backward main / full | post11 backward main / full |
| --- | --- | --- | --- | --- |
| text/image | 42.50% / 4.72% | 39.20% / 5.74% | 31.04% / 25.82% | 26.49% / 20.96% |
| window | 42.89% / 6.09% | 40.76% / 8.01% | 29.64% / 24.37% | 29.71% / 24.55% |

The complete [comparison report](../torch_npu_post11/results/mfu-comparison/REPORT.md)
also lists the repository-coefficient results and the raw task-duration sums.
[Machine-readable evidence](../torch_npu_post11/results/mfu-comparison/comparison.json)
retains all old Mojo task assignments. Mojo still uses its recorded post8 stack,
while Inductor uses post11; synchronization protocols and capture times differ.
This is a common-accounting comparison of existing evidence, not a new matched
runtime experiment or isolated scheduling ablation.


## Why mask preparation reverses the forward device-MFU ordering

A further CPU-only source/trace audit identifies the generic Mojo mask builder
as the largest extra device cost in this comparison. The measured path is
`create_block_mask_patched`, not the alternative dedicated `create_mask_kernel`
path. At L4096 the streaming formula selects **one stripe**, so both builders
still process the full 4096×4096 predicate domain; multiple-stripe loop overhead
cannot explain these results.

Mean over the three variants (μs): Mojo versus post11 external builder is
1407.3 versus 1059.1 for text/image, and 933.6 versus 652.3 for window.
Mojo's forward main kernel is slightly faster (176.5 versus 191.4; 156.0 versus
164.1), but full forward device time becomes 1590.1 versus 1307.5 and 1098.0
versus 834.8 after preparation and auxiliaries.

The strongest individual packing evidence is Mojo's one large BOOL advanced
index gather per variant: **183.3 μs text/image, 137.4 μs window** on average,
with output counts independently checked against the partial-block oracle.
Additional flags/nonzero/cumsum/max/table-write/cast/copy operations increase
external-builder task counts by 52 in both masks (167 versus 115, 149 versus 97).
Post11 instead materializes partial masks directly with dedicated compiled
offsets/mapping/compact-mask kernels inside forward, averaging **54.0/14.9 μs**.
This is source-supported attribution, not an isolated causal speedup estimate.
Both external builders still spend substantial device time on wide predicate
comparisons and classification reductions/casts/transposes.

These are device-task sums, not host wall latency: old Mojo text/image staged
E2E remains about 3.73 ms versus post11 6.55 ms. CPU coordination, dispatcher
work, readback and gaps are outside the device-MFU denominator; instrumented
kernel times cannot be subtracted from separate wall benchmarks to obtain an
exact CPU cost. Consequently the lower preparation-inclusive device MFU does
not by itself establish slower text/image end-to-end performance.

See [mask construction analysis](../torch_npu_post11/results/mfu-comparison/MASK_COST.md)
and [per-operator evidence](../torch_npu_post11/results/mfu-comparison/mask_breakdown.json).
No new NPU workloads or source optimizations were performed for this audit.


## Dedicated Mojo Triton mask builder (2026-11-19)

The requested controlled rerun is complete at L=4096, B=1, Hq/Hkv=16/8,
D=128, BF16, with mask blocks and forward/dQ/dK-dV tiles all 128×128.
Mojo's `hw/950-perf` source is unchanged (A5 attention SHA256
`ea1e43d854b2973eba30365c7b685a3c8febf59ec50fbc310e712f8cec07dee6`).
Both builders use the original Mojo environment, torch-npu 2.7.1.post8,
Triton-Ascend 3.2.2 and unchanged CANN 9.1.0. This isolates the builder change;
it is not a new post11 Inductor comparison.

The native `_build_packed_block_mask_streaming(..., classify_strategy="fused")`
uses sparse mode for text/image with its original segment/start/modality tables
and G=4. For window it uses one document, no images and G=0, which reduces to
the original causal sliding-window callback. Three dynamic metadata variants
per seed exercise changing boundaries, image regions and window widths.
36 complete 4096²-position mask checks and 144 output/dQ/dK/dV comparisons
against independent CPU FP32 math pass, with atol=rtol=0.005. Packed block
indices/offsets are also checked. Actual launch arguments verify all tiles;
no UB overflow occurred. Audit wrappers are removed before latency measurement.

Each mask has three seeded trials, each alternating both builders on the same
checked card. Each timing scope has 30 samples per builder per trial. Results
below are medians of the three trial medians, in milliseconds:

| Mask | Scope | Generic builder | Dedicated Triton builder |
| --- | --- | ---: | ---: |
| text/image | Complete mask builder | 2.406 | 1.482 |
| text/image | Staged metadata, mask + forward + backward | 4.093 | 3.058 |
| text/image | CPU preparation/H2D + mask + forward + backward | 4.145 | 3.131 |
| window | Complete mask builder | 1.958 | 1.458 |
| window | Staged metadata, mask + forward + backward | 3.262 | 2.758 |
| window | CPU preparation/H2D + mask + forward + backward | 3.472 | 2.897 |

Paired-trial full-E2E speedup medians are 1.325× and 1.203×. All scopes include
the complete builder, allocations, internal readbacks and final synchronization.
E2E includes attention scheduling and all forward/backward auxiliary kernels.
Full E2E includes each API's actual CPU metadata adaptation and transfers,
including the native host window scalar. Initial QKV/upstream-gradient random
generation and compilation are excluded; warmed compilation-cache inventories
remain unchanged during measurement. No timing outliers were removed.

Separate profiling, attributed through `torch_to_npu` links, gives mean total
mask-device task durations of **1375.0→569.7 μs** for text/image and
**924.6→565.7 μs** for window. The old large BOOL gather costs 182.8/135.9 μs
and disappears from the native path; native partial-block packing takes
6.4/5.5 μs. Native fused predicate generation/classification takes 308.4/308.6 μs.
Per-builder device task counts fall from 167/149 to 110 for both masks.
The remaining roughly 255/252 μs includes allocation initialization, casts,
prefix sums and sparse index assembly. These are instrumented device task sums,
not CPU time or uninstrumented wall latency. Native window uses the sparse
kernel with degenerate inputs, not a newly optimized window-specific kernel.

Fresh availability checks precede all six processes. Selected physical devices
are 4/4/4 for text/image and 4/6/2 for window, sequentially; only one device is
visible at a time. MAX_JOBS and TORCHINDUCTOR_COMPILE_THREADS are both 4.
No attention scheduling/load-balancing code or shared CANN files were changed.
The result isolates a mask-preparation improvement, not a load-balancing gain.

The [full report](results/mojo-native-mask/REPORT.md) and
[machine-readable attribution](results/mojo-native-mask/analysis.json) retain
trial distributions, correctness and launch evidence. The local and remote
export include raw profiles, compiled caches, source snapshots, availability
logs and SHA256SUMS. The first setup failure (wrong distribution lookup name,
before mask testing) is retained separately and excluded from measurements.


## First post11 migration checkpoint (2026-11-20, superseded below)

The dedicated Mojo builder work is paused at the user's request. The post11
Inductor continuation now has an explicit 173-job plan, reusing six existing
L4096 all128 timing trials and two existing trace cases. New work covers 30
small correctness cases, four compiler/recompilation cases, 84 main timing
cases, 18 whole-task tails, the missing video trace, and 36 tile profiles.
The prior all128 text/image and window per-core measurements are retained.

**Seven new L512 cases passed**: causal seeds 0/1/2, window seeds 0/1/2 and
text/image seed 0. Each checks three dynamic variants against CPU FP32 output
and analytic dQ/dK/dV, giving **84 passing comparisons**. Generated call sites
verify mask_out reads and 128×128 forward/dQ/dK-dV tiles. Torch-NPU is asserted
to be 2.7.1.post11, PyTorch 2.7.1, and CANN remains 9.1.0. Both compilation
parallelism settings are 4. The source Mojo branch remains unchanged.

Before the eighth case, `run_npu.py` found attached processes on every device;
card 3 additionally reported Alarm. It returned 75 without starting that case.
The runner and CPU-only reporting monitor have exited, leaving **166 new jobs
unstarted**, including all new performance and tile measurements. This is not
a completed migration or a new performance conclusion. No other user's process
was interrupted or device reset. The guard snapshot is preserved in the
unstarted text/image seed-1 log.

The portable [report, since updated to final coverage](../torch_npu_post11/results/completion/REPORT.md)
and [coverage/analysis](../torch_npu_post11/results/completion/analysis.json)
retain the complete plan, successful records, attempted commands, preflight
logs and readable compiler artifacts. Binary caches remain on the server.
The same-root resume command is recorded in `npu_env/README.md` and skips the
seven successful cases; it performs a new availability check before every case.
The main matrix uses all128 and the original metadata-staged wall-time scope.
Post11 tile sweeps use actual fixed two-stage/four-warp generation; the old
single-stage resource probe has no distinct supported configuration here.

## Completed post11 migration (2026-11-20)

All 173 new cases passed. The guard rechecked every launch and resumed from
availability deferrals. Two incomplete attempts on card 0 were retried after
occupancy changed. The final records include 30 small correctness cases,
four compiler cases, 84 main timing trials, 18 single-head tail cases, one
video trace and 36 generated-tile profiles. The six existing timing trials
and two existing traces are identified separately in the manifest.

At L=16,384 with one fresh mask per call, the median training times were
25.381 ms for causal, 16.542 ms for window, 46.249 ms for text/image,
36.505 ms for cross and 33.119 ms for video. Each is the median of three
trial medians with metadata already staged. In the 1,024-token compiler
tests, Dynamo retained one graph for fresh or in-place tensor data updates.
Switching the callback or changing a captured Python scalar produced a second
graph. The [final report](../torch_npu_post11/results/completion/REPORT.md)
contains the full timing, tail, compilation and tile results.
