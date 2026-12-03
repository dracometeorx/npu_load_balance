# M1.2 & M1.3 Kernel Design Note — Ascend A5 Static Load-Balanced Attention

> **Target Architecture**: `Ascend950PR_9579` (28 Cube / 56 Vector, 128 MiB dual-die L2 with `0–13` / `14–27` half-chip affinity, `L1=512 KiB`, `L0C=256 KiB`, `UB=248 KiB`).  
> **Code Base**: Native `mojo_opset/mojo_opset/backends/ttx/kernels/npu/a5/swa.py` (128×128 on-chip accumulation, `tl.make_block_ptr`) and A5 CV balance knobs from `sdpa.py` (`L99-125`, `L862-876`).  
> **Interface Discipline**: Strict adherence to `master_plan.md` §4 (unified 5-tuple micro-task contract, fixed-shape pre-allocated tensors with zero D2H, compiler artifact capture for M3.2).

---

## 1. Unified Micro-Task Execution Contract (`master_plan.md` §4)

To allow zero-rewrite portability from Phase 1A (static $O(1)$ rules) → Phase 1B (device-side CSR planner C2) → Phase 2A/2B (Inductor / Triton-Ascend C1 atomic work-stealing), the inner compute body of `Fwd`, `dQ`, and `dK/dV` consumes a unified logical **5-tuple** `(head_id, tile_coord, partial_span, full_span, out_spec)`, unpacked into scalar Triton registers:

### 1.1 `dK/dV` Micro-Task Contract (KV-Column Parallel)

```text
MicroTask_dKdV = (
    hkv,                 # int32: KV head index in [0, NUM_KV_HEADS)
    kv_col,              # int32: KV block index in [0, cdiv(kv_seq_len, BLOCK_N))
                         #        (for S2 narrow-sink pass: kv_col indexes [0, cdiv(G, BLOCK_N_sink)))
    (p_top_beg, p_top_end,
     p_bot_beg, p_bot_end),  # partial Q-block spans needing mask (top diag + bottom anti-diag/tail)
    (f_beg, f_end),          # full Q-block span: 100% valid, ZERO mask load / ZERO tl.where
    (out_mode, out_slot)     # out_mode in {0: DIRECT_KV, 1: PARTIAL_SLOT}
                             # out_slot: slice index s in [0, S_MAX) when out_mode == 1
)
```

> **Note on mapping `master_plan.md` §4 `(hkv, kv_col, p_beg, p_end, f_beg, f_end, out_mode/slot)`**:  
> For Causal (`M1.2`), at most 1 top diagonal block (`p_top`) and optionally 1 bottom OOB-Q tail block (`p_bot`, when `q_seq_len % BLOCK_M != 0`) are partial; for SWA (`M1.3`), `p_top` has at most 1 top diagonal block and `p_bot` has at most 1 bottom window-edge/tail block. Representing `partial` as `(p_beg, p_end)` with `p_bot` either folded as a 1-block boundary check or explicit `(p_top_*, p_bot_*)` keeps the `full` loop `[f_beg, f_end)` **completely branch-free and mask-free** inside the inner loop (avoiding `scf.if` in NPU HIVM codegen).

### 1.2 `Fwd / dQ` Micro-Task Contract (Q-Row Parallel)

```text
MicroTask_Q = (
    hq,                  # int32: Q head index in [0, NUM_Q_HEADS)
    q_row,               # int32: Q block index in [0, cdiv(q_seq_len, BLOCK_M))
    (p_beg, p_end),      # partial KV-block span (top/bottom window edges + main diagonal + tail)
    (f_beg, f_end),      # full KV-block span (mask-free fast path; empty if f_beg >= f_end)
    out_mode             # 0: DIRECT_Q (always full Q-row ownership in Phase 1A)
)
```

---

## 2. M1.2: `GQA + Causal` Full-Pipeline Kernel (`Fwd / dQ / dK-dV`)

### 2.1 Dual-Die L2 Affinity (`0–13` / `14–27`) & $O(1)$ Serpentine ZigZag

Ascend A5 splits its 128 MiB shared L2 across two dies (`Die 0`: cores `0–13`; `Die 1`: cores `14–27`), with `CORES_PER_DIE = 14`. Pinning each KV head (and all its GQA-grouped Q heads) to a single die maximizes L2 hit rate on `K`, `V`, `Q`, `dO`, `LSE`, and `delta` without cross-die traffic.

Let `DIE_CORES = 14` (`n_programs = 28`), `die_id = pid // 14`, `core_local = pid % 14`.  
Assume `NUM_KV_HEADS >= 2` and `NUM_KV_HEADS % 2 == 0` (`4` or `8` in all target shapes; if `NUM_KV_HEADS == 1` or odd, fall back to global `n_programs = 28` serpentine).

#### A. `dK/dV` Coordinate Formula (`kv_col` parallel)
Let `NK = tl.cdiv(kv_seq_len, BLOCK_N)`, `H_die = NUM_KV_HEADS // 2`, `tasks_per_die = NK * H_die`, `num_waves = tl.cdiv(tasks_per_die, DIE_CORES)`:

For `w in range(0, num_waves)`:
```text
slot_in_wave  = core_local if (w % 2 == 0) else (DIE_CORES - 1 - core_local)
local_task_id = w * DIE_CORES + slot_in_wave
if local_task_id < tasks_per_die:
    kv_col = local_task_id // H_die                  # monotone 0, 1, ..., NK - 1
    hkv    = die_id * H_die + (local_task_id % H_die)
```

*Why `kv_col` outer, `hkv` inner*: Weight `W(kv_col) = NQ - kv_col` decreases monotonically across `kv_col`, so pairing even/odd waves (`0..13` then `13..0`) cancels the linear gradient per 2-wave cycle (`max/mean = 1.01x` at `4K`, `1.00x` at `16K/52K`) while adjacent cores on the same die share `Q`/`dO` across `hkv` in L2.

#### B. `Fwd / dQ` Coordinate Formula (`q_row` parallel, GQA-aware L2 Affinity)
Let `NQ = tl.cdiv(q_seq_len, BLOCK_M)`, `G_gqa = NUM_Q_HEADS // NUM_KV_HEADS`, `Hq_die = NUM_Q_HEADS // 2`, `tasks_per_die = NQ * Hq_die`:

For `w in range(0, tl.cdiv(tasks_per_die, DIE_CORES))`:
```text
slot_in_wave  = core_local if (w % 2 == 0) else (DIE_CORES - 1 - core_local)
local_task_id = w * DIE_CORES + slot_in_wave
if local_task_id < tasks_per_die:
    q_row   = local_task_id // Hq_die                # monotone 0, 1, ..., NQ - 1
    hq_loc  = local_task_id % Hq_die
    if GQA_INTERLEAVE:
        # hkv in [die_id*H_die, (die_id+1)*H_die), r in [0, G_gqa)
        hkv_loc = hq_loc % H_die
        g_rpt   = hq_loc // H_die
        hkv     = die_id * H_die + hkv_loc
        hq      = hkv + g_rpt * NUM_KV_HEADS
    else:
        hq      = die_id * Hq_die + hq_loc
        hkv     = hq // G_gqa
```
Weight `W(q_row) = q_row + 1` increases monotonically across `q_row`; wave reversal cancels the slope while ensuring all `G_gqa` Q-heads of a `kv_head` reside strictly on the same die.

#### C. Small-`L` (`L=1024, 12Q/4KV`) Heavy-Column Split for `dK/dV`
As shown in `sim_m1_52k.md`, at `L=1024 (NK=8, Hkv=4)`, `KV0` has weight `8` while the 28-core mean is `5.14` (`144 / 28`), bounding any un-split 1-block-per-task schedule at `max/mean >= 1.56x`. When `NK * H_die < 2 * DIE_CORES` (i.e. `< 2` waves/die, `L <= 1792`), optionally enabling the same S1 Split-Q path (`thresh = 5`, splitting `kv_col in {0, 1, 2}` into 2 halves) lowers `1K Causal dK/dV` to **`1.17x`** (`28/28` active).

#### D. `bsz > 1` Generalization (Varlen)
Keep native `swa.py`'s `for b_id in range(bsz):` loop, maintaining `die_task_cursor` across batch items so wave parity `(die_task_cursor + local_task_id) // DIE_CORES` stays continuous across packed/batched sequences without resetting core bias.

---

### 2.2 Exact `full / partial` Split Loop (Mask-Free Fast Path)

In `sim_m1_52k.md`, `full` tiles account for **93.9%** (`4K`), **98.4%** (`16K`), and **99.0%** (`52K`) of all active tiles in `Causal`. Eliminating `gen_mask_causal_with_window` + `tl.where` on `full` tiles removes nearly all mask UB allocation and AIV vector masking.

Let `kv_computed_len = kv_seq_len - q_seq_len` (0 when `q_seq_len == kv_seq_len`).

#### A. `Fwd / dQ` (`q_row` given, `q_block_start = q_row * BLOCK_M`, `q_pos = q_block_start + kv_computed_len`)
1. `q_block_len = min(BLOCK_M, q_seq_len - q_block_start)`
2. `num_total_blocks = tl.cdiv(q_pos + q_block_len, BLOCK_N)`
3. **Full KV range `[f_beg, f_end)`**:  
   A KV block `kv_col` is 100% `full` iff `(kv_col + 1) * BLOCK_N <= q_pos + 1` (all keys `<=` smallest `q` in block) **and** `(kv_col + 1) * BLOCK_N <= kv_seq_len` (no K/V tail OOB):
   ```text
   f_beg = 0
   f_end = max(0, min((q_pos + 1) // BLOCK_N, kv_seq_len // BLOCK_N))
   f_end = min(f_end, num_total_blocks)
   ```
4. **Partial KV range `[p_beg, p_end)`**:
   ```text
   p_beg = f_end
   p_end = num_total_blocks    # typically 1 diagonal tile (+1 if kv_computed_len % 128 != 0)
   ```
5. **Loop execution**:
   - Loop 1 (`for kv_col in range(f_beg, f_end)`): pass `mask = True` (`compile-time specialization` in `_sdpa_acc_fwd_MxN` / `_sdpa_single_block_bwd_dq` → skips `gen_mask_*`, skips `tl.where`).
   - Loop 2 (`for kv_col in range(p_beg, p_end)`): compute lightweight `gen_mask_tril` + `kv_mask` (if `kv_col * BLOCK_N + BLOCK_N > kv_seq_len`) or `gen_mask_causal_with_window`.
   - **OOB Q rows in `Fwd / dQ`**: If `q_block_len < BLOCK_M` (bottom tail tile at `L=52000`, `52000 % 128 = 32`), `q` and `do` are zero-padded via `boundary_check=(0,1), padding_option="zero"`, `lse`/`delta` padded `0.0`, and `o`/`dq` written with `boundary_check=(0,1)`. Because softmax in `Fwd` and `dp` in `dQ` reduce strictly along `N` (columns), zero-padded Q rows never contaminate valid Q rows `[0, q_block_len)`! Thus `[f_beg, f_end)` remains valid even on the bottom Q tail block.

#### B. `dK/dV` (`kv_col` given, `kv_block_start = kv_col * BLOCK_N`, `kv_block_end = min(kv_block_start + BLOCK_N, kv_seq_len)`, `kv_block_len = kv_block_end - kv_block_start`)
1. `q_act_beg = max(kv_block_start - kv_computed_len, 0) // BLOCK_M`
2. `q_act_end = tl.cdiv(q_seq_len, BLOCK_M)`
3. **CRITICAL Correctness Guard on `dK/dV` OOB Rows**:  
   In `_sdpa_single_block_bwd_dkdv` (`swa.py:1891`), `p = tl.math.exp(qk - lse[:, None])`. If a Q tail block (`q_block_end > q_seq_len`, e.g. `q_row = 406` at `L=52000`) has zero-padded `q=0`, `lse=0.0` → `p = exp(0) = 1.0`! If `do` padding is zero, `dv += p^T @ 0 = 0`, and `ds = p * (0 - 0) = 0`, **unless** `lse` was `-inf` or NaN in uninitialized buffer or `q` wasn't masked on `p`. Keeping any Q tail block (`q_block_end > q_seq_len`) and any KV tail block (`kv_block_len < BLOCK_N`) in the **partial** path guarantees zero OOB `exp` leakage.
4. **Full Q range `[f_beg, f_end)`** (only when `kv_block_len == BLOCK_N`):
   ```text
   full_q_floor = kv_block_end - 1 - kv_computed_len
   f_beg = max(q_act_beg, tl.cdiv(max(full_q_floor, 0), BLOCK_M))
   f_end = max(f_beg, q_seq_len // BLOCK_M)       # excludes tail Q block if q_seq_len % 128 != 0
   if kv_block_len < BLOCK_N:
       f_beg = q_act_beg
       f_end = q_act_beg                          # rightmost tail KV col uses masked path
   ```
5. **Partial Q spans**:
   - Top diagonal: `[p_top_beg, p_top_end) = [q_act_beg, min(f_beg, q_act_end))` (1 tile at `q_row == kv_col`).
   - Bottom tail: `[p_bot_beg, p_bot_end) = [max(f_end, q_act_beg), q_act_end)` (0 tiles if `L % 128 == 0`, 1 tile if `L % 128 != 0`).
   - Note: inside `[f_beg, f_end)`, `gen_mask_causal_with_window` is completely bypassed (`mask = True`).

---

### 2.3 A5 CV Balance & Pipeline Knobs (Adopted from `sdpa.py`)

Native `swa.py` currently uses only `BLOCK_M=128, BLOCK_N=128, multibuffer=False` in Fwd (`L1499`) and lacks `enable_hivm_auto_cv_balance` / `tile_mix_*` hints in `dK/dV` (`L2566-2570`), causing `dK/dV` MAC stall / Fixpipe bottleneck. From `sdpa.py` (`L99-125`, `L862-876`), M1.2 sweeps:

| Knob | `Fwd` Candidate Space | `dQ` Candidate Space | `dK/dV` Candidate Space | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `BLOCK_M, BLOCK_N` | `(128, 128)` | `(128, 128)` | `(128, 128)` | Preserves L0C `Fixpipe=0.27` on-chip accum |
| `multibuffer` | `True` | `True` | `[False, True]` | Overlap MTE2 (`Q/dO` or `K/V`) with Cube/Vec |
| `unit_flag` | `True` | `True` | `True` | A5 Cube fixpipe fast-store (already in `swa.py` bwd) |
| `enable_hivm_auto_cv_balance` | `True` | `True` | `True` | Automatic Cube/Vector 1:2 pipeline pacing |
| `limit_auto_multi_buffer_only_for_local_buffer` | `False` | `False` | `False` | Required to unlock workspace & tile-mix knobs |
| `limit_auto_multi_buffer_of_local_buffer` | `"no-l0c"` | `"no-l0c"` | `"no-l0c"` | Protect 256 KiB L0C accumulator |
| `set_workspace_multibuffer` | `[2, 4]` | `[2, 4]` | `[2, 4]` | Double/quad L1↔UB workspace staging |
| `tile_mix_cube_loop` | `[2, 4]` | `[2, 4]` | `[2, 4]` | Target `MAC >= 0.85` on `dK/dV` |
| `tile_mix_vector_loop` | `[2, 4, 8]` | `[2, 4]` | `[2, 4]` | Keep Vector softmax/dS aligned with Cube |
| `compile_hint(..., "hivm.tile_mix_cube_num", 2)` | Inside `acc` loop | Inside `dq` loop | Inside `dk, dv` loop | Replace `matmul_at_least_once` / commented `tile_cube_loop` |

---

## 3. M1.3: `SWA` (With / Without Sink) Full-Pipeline Kernel

### 3.1 SWA Without Sink (`G = 0`) — 3-Segment `full / partial` Split + 28/28 Activation

With M1.1's `GLOBAL_WINDOW > 0` fix, `balance_ratio = 1` and all `NK * Hkv` tasks activate **28/28** cores (`max/mean = 1.00x` at `1K/4K/16K/52K` under 2-die Serpentine ZigZag).

#### Exact `full / partial` Bounds (`W = LOCAL_WINDOW`, `kv_computed_len = kv_seq_len - q_seq_len`)

* **For `dK/dV` (`kv_col` given, `k0 = kv_col * BLOCK_N`, `k1 = min(k0 + BLOCK_N, kv_seq_len)`, `klen = k1 - k0`)**:
  ```text
  q_act_beg = max(k0 - kv_computed_len, 0) // BLOCK_M
  q_act_end = min(tl.cdiv(max(k1 + W - kv_computed_len, 0), BLOCK_M), tl.cdiv(q_seq_len, BLOCK_M))
  if klen == BLOCK_N:
      # Every q in [q0, q1) satisfies: q + kv_computed_len >= k1 - 1  AND  q + kv_computed_len - W <= k0
      f_beg = max(q_act_beg, tl.cdiv(max(k1 - 1 - kv_computed_len, 0), BLOCK_M))
      f_end = min(q_act_end, max(0, (k0 + W + 1 - kv_computed_len) // BLOCK_M), q_seq_len // BLOCK_M)
      f_end = max(f_beg, f_end)
  else:
      f_beg = q_act_beg
      f_end = q_act_beg
  p_top_beg, p_top_end = q_act_beg, min(f_beg, q_act_end)   # <= 1 diagonal block
  p_bot_beg, p_bot_end = max(f_end, q_act_beg), q_act_end   # <= 1 anti-diag (+1 if tail straddles)
  ```
  For `W=1024` (`L=4K..52K`), `f_end - f_beg = 7` full blocks (`88.8%` `E/E_tile`), leaving only 2 masked blocks (`p_top`, `p_bot`).

* **For `Fwd / dQ` (`q_row` given, `q0 = q_row * BLOCK_M`, `q1 = min(q0 + BLOCK_M, q_seq_len)`, `q_pos = q0 + kv_computed_len`, `qlen = q1 - q0`)**:
  ```text
  k_act_beg = max(q_pos - W, 0) // BLOCK_N
  k_act_end = tl.cdiv(q_pos + qlen, BLOCK_N)
  # Full iff kv_end <= min(q_pos + 1, kv_seq_len)  AND  kv_start >= q_pos + qlen - 1 - W
  f_beg = max(k_act_beg, tl.cdiv(max(q_pos + qlen - 1 - W, 0), BLOCK_N))
  f_end = min(k_act_end, max(0, min(q_pos + 1, kv_seq_len) // BLOCK_N))
  f_end = max(f_beg, f_end)
  # Partial: [k_act_beg, f_beg) (left anti-diag) and [f_end, k_act_end) (right diag)
  ```

---

### 3.2 SWA + Sink (`G = 4 / 16`): Route S1 vs Route S2

Native `swa.py` (`L2048-2074`) bundles `balance_ratio = gw_task // lw_task` (`14` at `16K`, `45` at `52K`) local blocks into a single task to match `KV0`, leaving `20/28` active at `1K` (`2.15x`) and `CV=0.122` (`max/min=1.49x`) at `52K` while serializing `KV0` for `407` Q-steps. We specify two orthogonal static routes for head-to-head NPU validation:

#### Route S1: Analytic Split-Q + Light Vector Reduce (`128×128` Main Body)

1. **Exact $O(1)$ Split Count `S` (no D2H, purely deterministic from `L, W, G, Hkv`)**:
   ```text
   gw_task      = tl.cdiv(q_seq_len, BLOCK_M)
   lw_task      = tl.cdiv(LOCAL_WINDOW, BLOCK_M) + 1
   gw_kv_chunks = min(tl.cdiv(GLOBAL_WINDOW, BLOCK_N), NK)   # = 1 for G=4, 16
   # Target per-slice Q weight bounded by max(lw_task, ceil(gw_task / S_MAX))
   # Choose S_MAX = 16 (caps workspace <= 16.0 MiB at 52K, still gives max/mean = 1.00x!)
   target_load  = max(lw_task, tl.cdiv(gw_task, S_MAX))
   S_gw         = tl.cdiv(gw_task, target_load)              # e.g. L=1K:3, 4K:4, 16K:15, 52K:16
   ```
   - Total `dK/dV` micro-tasks per die: `tasks_per_die = ((gw_kv_chunks * S_gw) + (NK - gw_kv_chunks)) * H_die`.
   - Map `kv_col < gw_kv_chunks`: `task_idx = t // H_die` → `kv_col = task_idx // S_gw`, `out_slot = task_idx % S_gw`, `out_mode = 1 (PARTIAL_SLOT)`.
   - Map local chunks `t >= gw_kv_chunks * S_gw * H_die`: `kv_col = gw_kv_chunks + (t - gw_kv_chunks * S_gw * H_die) // H_die`, `out_mode = 0 (DIRECT_KV)`.
   - **Q-slice bounds for `(kv_col, s)`** inside `[q_act_beg, q_act_end)` (`0 .. NQ` for `KV0`):
     ```text
     total_q      = q_act_end - q_act_beg
     base, rem    = total_q // S_gw, total_q % S_gw
     q_slice_beg  = q_act_beg + s * base + min(s, rem)
     q_slice_end  = q_slice_beg + base + (1 if s < rem else 0)
     ```
   - **Intra-slice `full / partial` + Hoisted Sink Strip Mask**:  
     For `KV0` (`kv_col < gw_kv_chunks`), tokens `[0, G)` are **full across all rows `q >= G`** while tokens `[G, 128)` are only active for `q <= 127 + W`!
     - Slices inside `[0, f_loc_end)`: intersect `[q_slice_beg, q_slice_end)` with `(p_top, f_mid, p_bot)` of the local window (and note: if `q0 > W` and `q1 <= 128 + W`, rows `[W+1..127+W)` require the `SWA+Sink` boundary mask where `kv < G` OR `q - kv <= W`).
     - Slices strictly past `q_loc_end` (`q_slice_beg >= q_loc_end`): **every Q-block in the slice uses the exact same 1D vertical mask `kv < G`** (`tl.arange(0, BLOCK_N)[None, :] < GLOBAL_WINDOW`), hoisted **outside** the `q_block_id` loop (1 vector compare per slice, zero `gen_mask_causal_with_window`!).
2. **2-Die Placement**: Put heavy/sliced tasks in descending weight order (or `KV0` slices interleaved first across the 14 cores of each die, followed by local `KV1..NK-1` serpentine) → `max/mean = 1.00x–1.01x` at `4K–52K`, `1.35x` at `1K` (`28/28` active).
3. **Fixed-Shape Workspace & Light Epilogue Reduce**:
   - Pre-allocated fixed tensor: `partial_dk, partial_dv` of shape `[NUM_KV_HEADS, gw_kv_chunks, S_MAX, BLOCK_N, HEAD_DIM]` in `tl.float32` (for `S_MAX=16, Hkv=8, gw_kv_chunks=1`: **`16.0 MiB`**, comfortably resident in 128 MiB L2; `1.5 MiB` at `1K`, `4.0 MiB` at `4K`).
   - Epilogue kernel `_swa_sink_reduce_dkdv[(gw_kv_chunks * Hkv,)](...)` (or 56 Vector cores, 1 row-block per vector core): sums `s = 0 .. S_gw - 1` in FP32 and writes `dk/dv[kv_col]` in BF16 (only `128 × 128 × 8 = 128 KiB` output per head → `< 5 µs`).

---

#### Route S2: Narrow-Column Sink Channel (`BLOCK_N_sink = 16` or `32`, Tessera Idea)

Decouples the sink columns `[0, G)` from `[G, kv_seq_len)` so `128×128` tiles never pad `124` or `112` dead zeros across `407` Q-blocks.

1. **Why `BLOCK_N_sink ∈ {16, 32}`**:
   - Ascend A5 Cube (`mmad`) requires `N` to be a multiple of `16`.
   - For `G = 4`: `BLOCK_N_sink = 16` reduces sink-band compute/UB elements by **`8×`** vs `128×128` (`3.12% → 25.0%` sink-band density, lifting overall `E/E_tile` at `52K W=1024` from **`80.34% → 87.92%`** and at `1K W=170` from **`38.49% → 45.49%`**).
   - For `G = 16`: `BLOCK_N_sink = 16` achieves **`100%` column density** (zero column padding!).
   - Also benchmark `BLOCK_N_sink = 32` (`4×` reduction) in case A5 Cube `L0B`/`L0C` throughput saturates better at `N=32` than `N=16`.

2. **Two-Channel Execution in `dK/dV`**:
   - **Channel A — Local `128×128` Pass (`[G, L)`)**:
     - Runs all `NK` KV blocks over their local Q range `[q_act_beg, q_act_end)` **only**!
     - For `kv_col == 0`, apply a single hoisted column guard `kv_mask_g = (tl.arange(0, BLOCK_N)[None, :] >= GLOBAL_WINDOW)` on its `~9` Q-blocks so `[0, G)` is excluded from Channel A without touching `KV1..NK-1`.
     - Result: **Every single KV block `0 .. NK-1` in Channel A has equal local weight (`~9` blocks)** → `1.00x` balance with `0` Split-Q!
     - Writes `dk[G:128], dv[G:128]` for `kv_col == 0` (masked store `kv >= G`, or simply zero out `[0, G)` in Channel A and write to `dk/dv` via non-overlapping column ranges!).
   - **Channel B — Narrow Sink Pass (`[0, G)` with `BLOCK_M=128, BLOCK_N_sink=16/32`)**:
     - Covers `kv in [0, G)` across `q_row in [0, NQ)`:
       - `q_row = 0`: 1 partial tile (`tril` & `kv < G`, masking OOB `q_seq_len` if `NQ == 1`).
       - `q_row in [1, q_seq_len // BLOCK_M)`: **100% `full` along Q**, with static column mask `kv < G` (no mask needed at all when `G == BLOCK_N_sink == 16`!).
       - `q_row == q_seq_len // BLOCK_M` (if tail): 1 boundary-masked tile.
     - **Combine S2 + Split-Q on Channel B**: Since `128 × 16` has `1/8` the compute of `128 × 128`, total work of `[0, G)` across `52K` (`407` Q-blocks) is only `407 / 8 = 50.9` equivalent `128×128` tiles per head. Splitting Channel B into `S_sink = min(8, ceil(NQ * (BN_sink/128) / lw_task))` Q-slices requires only `8 × 8 × 128 × 16 × 8B = 1.0 MiB` FP32 workspace and yields **`1.00x` (`CV <= 0.002`)** at `4K–52K` and **`1.27x` (`CV = 0.111`)** at `1K`!
     - **Fused Single-Launch Option**: Pack Channel A (`NK * Hkv` tasks) and Channel B (`S_sink * Hkv` tasks) into one persistent grid `(28,)` kernel (dispatched by `out_mode`) + tiny `[0..G)` reduce, avoiding a second kernel launch bubble!

3. **Zero-Workspace Bonus in `Fwd / dQ` under S2**:
   In `Fwd / dQ`, each Q-block `q_row` (`q0 > W`) owns its entire output row (`acc` / `dq`). Replacing the `KV0` `128×128` step with a `128 × BLOCK_N_sink` (`16` or `32`) K/V load inside the `Fwd / dQ` kernel cuts `KV0` bandwidth and Cube FLOPs by **4×–8×** with **zero workspace and zero reduction kernel**.

---

## 4. Phase 1B / Phase 2 Handover Checklist

- [ ] Both M1.2 and M1.3 keep all auxiliary buffers (`partial_dk/dv`) statically sized (`[Hkv, gw_kv_chunks, S_MAX, BLOCK_N, D]`) with **zero D2H** (`fullgraph=True` & ACL Graph safe).
- [ ] Inner compute loops accept `(hkv, kv_col, p_top_beg, p_top_end, p_bot_beg, p_bot_end, f_beg, f_end, out_mode, out_slot)`, ready for Phase 1B C2 CSR planner output.
- [ ] Capture `.ttadapter` IR & compiler diagnostics during M1.2/M1.3 CV knob & `BLOCK_N_sink` sweeps to feed directly into M3.2 (`triton-ascend`).
