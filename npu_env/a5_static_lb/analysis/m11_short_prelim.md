# M1.1 Short-Tier Preliminary Analysis (`L=1024 / 4096`, Card 6 @1650 MHz)

> **Sources**: [m11_check_summary.json](file:///Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/results/m11_short_check/m11_check_summary.json), [m11_bench_summary.csv](file:///Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/results/m11_short_bench/m11_bench_summary.csv), [m11_bench_summary.json](file:///Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/results/m11_short_bench/m11_bench_summary.json), [m11_profile_summary.json](file:///Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/results/m11_short_profile/m11_profile_summary.json).  
> **Hardware**: Physical card `6` (`Ascend950PR_9579`, card 5 excluded, DSMI 1650 MHz gated). Long-tier (`L=16K / 52K`) runs are pending completion.

---

## 1. Accuracy, Bitwise Determinism & A/B Equivalence (`m11_short_check`)

- **All 10 short cases (`L=1024` 12Q/4KV & `L=4096` 16Q/8KV) PASSED** CPU FP32 chunked reference (`atol=rtol=0.005`, `violations = 0` across `out, dq, dk, dv`) and **100% bitwise BF16 determinism** (`repeat_equal = True`) for both `swa_native` and `swa_m11`.
- **A/B Equivalence (`swa_native` vs `swa_m11`)**: `bitwise_equal = True`, `violations = 0`, `max_abs = 0.0` across all 10 cases (`out, dq, dk, dv`) — confirming the `GLOBAL_WINDOW > 0` fix preserves exact BF16 numerical results even where `balance_ratio` changes (`L1024_window_*`).

---

## 2. Multi-Window Mask Cache Sweep (`L=1024`, `W ∈ {256, 204, 170} × G ∈ {0, 4}`)

| Benchmark Run | `swa_native` Steady Hit Rate | `swa_native` Steady Round (us) | `swa_m11` Steady Hit Rate | `swa_m11` Steady Round (us) | Speedup |
| :--- | :---: | ---: | :---: | ---: | ---: |
| `m11_short_check` (4 rounds) | `0.0%` (`0/18`) | `5,677.2 us` | **`100.0%`** (`18/18`) | **`413.3 us`** | **13.74×** |
| `m11_short_bench` (6 rounds) | `0.0%` (`0/30`) | `9,149.5 us` | **`100.0%`** (`30/30`) | **`414.5 us`** | **22.07×** |

Replacing the single-slot global cache with the 32-slot `OrderedDict` LRU eliminates `~5.3–8.7 ms` per 6-window sweep (`~0.9–1.5 ms` per window rebuild + H2D transfer), locking steady sweep latency at `~414 us/round` (`~69 us` per Fwd launch).

---

## 3. Paired Latency & Effective MFU (`m11_short_bench`, Synchronized Unprofiled Wall Clock)

| Case | `swa_native` Step (us) / MFU | `swa_m11` Step (us) / MFU | `flex_native` Step (us) / MFU | `swa_m11` Fwd / Bwd MFU | `1650 MHz` Accepted (`nat/m11/flex`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `L1024_causal` | `626.8` / `6.12%` | **`407.2`** / **`9.43%`** | `3041.9` / `1.26%` | `6.43%` / `10.91%` | `20 / 20 / 20` |
| `L1024_window_W256` | `336.9` / `5.00%` | `349.2` / `4.82%` | `900.4` / `1.87%` | `3.49%` / `5.43%` | `20 / 20 / 20` |
| `L1024_window_W204` | `491.7` / `2.81%` | `675.4` / `2.05%` | `1637.9` / `0.84%` | `1.43%` / `2.37%` | `20 / 20 / 20` |
| `L1024_window_W170` | `348.7` / `3.37%` | `355.7` / `3.30%` | `877.7` / `1.34%` | `2.36%` / `3.75%` | `20 / 20 / 20` |
| `L1024_sink_G4_W256` | `350.2` / `4.87%` | `356.6` / `4.79%` | `898.4` / `1.90%` | `3.36%` / `5.45%` | `20 / 20 / 20` |
| `L1024_sink_G4_W204` | `332.6` / `4.23%` | `373.0` / `3.77%` | `988.0` / `1.42%` | `2.64%` / `4.35%` | `20 / 20 / 20` |
| `L1024_sink_G4_W170` | `335.2` / `3.58%` | `379.3` / `3.16%` | `903.2` / `1.33%` | `2.18%` / `3.66%` | `20 / 20 / 20` |
| `L4096_causal` | `1301.9` / `62.85%` | **`1295.0`** / **`63.19%`** | `2293.4` / `35.68%` | `48.27%` / `69.14%` | `15 / 17 / 15` |
| `L4096_window_W1024` | `774.9` / `46.24%` | **`760.2`** / **`47.13%`** | `1537.9` / `23.30%` | `33.91%` / `53.13%` | `20 / 20 / 20` |
| `L4096_sink_G4_W1024` | `811.4` / `44.30%` | `813.8` / `44.17%` | `1738.0` / `20.68%` | `32.79%` / `49.01%` | `20 / 20 / 20` |

### Key Takeaways (`swa` vs `flex_native`)
- At `L=1024`, `swa_m11` is **2.4×–7.5× faster** than `flex_native`; at `L=4096`, `swa_m11` achieves **1.77× (`63.19%` vs `35.68%`)** on `causal`, **2.02× (`47.13%` vs `23.30%`)** on `window_W1024`, and **2.14× (`44.17%` vs `20.68%`)** on `sink_G4_W1024`.
- **Headroom motivating M1.2 & M1.3**: At `L=4096`, `swa_m11` `Fwd` MFU is still only `48.27%` (`causal`) and `32.79%–33.91%` (`window/sink`), and adding `G=4` sink drops Bwd MFU from `53.13% -> 49.01%` (`524.5 -> 570.4 us`, `+8.8%` latency) due to `KV0` imbalance (`CV=0.117`).

---

## 4. Anomaly & Diagnostic Audit

1. **`L1024_causal` (`626.8 -> 407.2 us`) & `L1024_window_W204` (`491.7 -> 675.4 us`) Bimodal Host-Regime Jitter**:
   - In `L1024_causal`, `swa_native` and `swa_m11` execute **identical** kernels (`balance_ratio=1` in both), yet both `fwd` (`199.2 -> 132.7 us`) and `bwd` (`424.2 -> 273.7 us`) shifted proportionally (`~1.5×`). Inspecting `samples` shows `swa_m11` started at `[780.9, 683.0, 667.6, 673.7, 535.9]` and dropped abruptly at iter 5 to `358–420 us`, while `swa_native` stayed in `[550–706 us]`.
   - The exact mirror occurred in `L1024_window_W204`: `swa_native` warmed down `[990.6 -> 464.1 us]`, while `swa_m11` ran `[490–564 us]` in iters 1–4 then jumped up to `[645–726 us]` (`fwd=215.4, bwd=454.5`).
   - Also note isolated single-iteration spikes (`L1024_window_W170` `swa_native` iter 12 `fwd=3194.2 us`; `L1024_sink_G4_W204` `swa_m11` iter 14 `1644.9 us`).
   - **Root cause**: At `L=1024`, device kernel time is small relative to host-side Python/ACL dispatch + CPU frequency/OS scheduling jitter across the container, and `L=1024` wall-clock `bwd_us` (`~235–250 us`) includes 3 kernel launches (`preprocess` + `dkdv` + `dq`), masking the `16/28 -> 28/28` `_swa_bwd_dkdv_kernel` improvement in total wall time. **`m11_short_profile` (`PipeUtilization` + `Occupancy`) is required** to isolate pure device `dkdv` duration and verify `16/28 -> 28/28` active cores.

2. **`L4096_causal` Clock Throttling (`15–17/20 @1650 MHz`)**:
   - DSMI caught transient AI Core frequency dips during `L4096_causal`: `swa_m11` dropped to `1550–1600 MHz` on iters 15–17 (`step_us` rose from `~1295` to `1355.8–1368.2 us`, `+5.6%`, then recovered to `1294.9 us` at `1650 MHz`), `swa_native` dropped to `1600 MHz` on 5 iters, and `flex_native` dropped to `1350–1450 MHz` on 3 iters (`2395–2701 us` vs `~2260 us`).
   - `bench_m11.py`'s strict `1650 MHz` gate automatically excluded those degraded samples from the reported medians.

---

## 5. `m11_short_profile` (`PipeUtilization` + `Occupancy` PMU, Card 6 @1650 MHz)

All 10 short cases (`swa_native` vs `swa_m11`) completed `PipeUtilization` and `msprof op Occupancy` (`replay_mode="kernel"`, `1650 MHz` confirmed on every kernel).

### 5.1 Device-Only `dK/dV` Proof of M1.1 `G=0` Fix & `G=4` Skew

| Case | Impl | `dkdv` Device Dur (us) | `dkdv` MFU | Cube `max/mean` | Cube `CV` | Active Compute Cores (per-core `cube_us` profile) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `L1024_window_W256` | `swa_native` | `35.49` | `21.09%` | `1.774` | `0.706` | **16/28** (`0–11`: `32.8–34.4us`, `12–15`: `21.6–23.0us`, `16–27`: `3.6–4.7us` prologue idle) |
| `L1024_window_W256` | `swa_m11` | **`22.80`** | **`32.84%`** | **`1.173`** | **`0.073`** | **28/28** (`0–27`: `19.1–24.9us`) — **-35.8% `dkdv` duration** |
| `L1024_window_W204` | `swa_native` | `34.91` | `17.60%` | `1.804` | `0.738` | **16/28** |
| `L1024_window_W204` | `swa_m11` | **`22.79`** | **`26.96%`** | **`1.176`** | **`0.075`** | **28/28** — **-34.7% `dkdv` duration** |
| `L1024_window_W170` | `swa_native` | `35.52` | `14.70%` | `1.808` | `0.741` | **16/28** |
| `L1024_window_W170` | `swa_m11` | **`23.00`** | **`22.69%`** | **`1.138`** | **`0.061`** | **28/28** — **-35.2% `dkdv` duration** |
| `L1024_sink_G4_W256` | `swa_m11` | `39.22` | `19.34%` | `1.794` | `0.664` | **20/28** (`0–3`: `37.6–39.3us`, `4–15`: `29.4–34.4us`, `16–19`: `10.5–12.2us`, `20–27`: `2.3–3.3us` idle) |
| `L4096_causal` | `swa_m11` | `450.47` | `80.73%` | `1.085` | `0.057` | **28/28** (matches offline sim `1.09x / CV=0.060`) |
| `L4096_window_W1024` | `swa_m11` | `223.03` | `71.39%` | `1.036` | `0.032` | **28/28** (matches offline sim `1.04x / CV=0.033`) |
| `L4096_sink_G4_W1024` | `swa_m11` | `255.16` | `62.61%` | `1.096` | `0.105` | **28/28** (`0–7`: `248–252us`, `8–23`: `228–240us`, `24–27`: `174–175us` — matches sim `1.12x / CV=0.117`) |

*(Note: in `summarize_occupancy_records`, cores with 0 tasks still report `2.3–4.7 us` kernel launch/teardown overhead, which exceeds `max(2.0, 0.05*c_max)` at `1K`; inspecting `cube_us_per_core` confirms the exact `16/28` and `20/28` active-work cliffs predicted by `sim_m1_52k.md`.)*

### 5.2 Pipeline Breakdown (`Fwd` vs `dQ` vs `dK/dV`) — Actionable Bottlenecks for M1.2 & M1.3

| Case (`swa_m11`) | Kernel | Dur (us) | MFU | `aic_mac` | `aic_fixpipe` | `aic_mte2` | `aiv_vec` | Occ `max/mean` (`CV`) | Primary Bottleneck |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `L1024_causal` | `fwd` | `26.60` | `32.07%` | `0.513` | `0.400` | `0.488` | **`0.621`** | `1.183` (`0.114`) | AIV vector mask + `multibuffer=False` |
| `L1024_causal` | `dq` | `28.51` | `44.87%` | `0.635` | `0.320` | `0.625` | `0.380` | `1.347` (`0.192`) | Mask load + wave skew |
| `L1024_causal` | `dkdv` | `39.39` | `43.31%` | `0.721` | `0.283` | `0.639` | `0.417` | `1.365` (`0.211`) | `KV0..2` imbalance (`1.56x` tile skew) |
| `L4096_causal` | `fwd` | `290.86` | `62.52%` | **`0.762`** | **`0.683`** | `0.780` | **`0.870`** | `1.051` (`0.032`) | **AIV Vector bound (`0.870`)** + Fixpipe (`0.683`) |
| `L4096_causal` | `dq` | `329.16` | `82.87%` | `0.910` | `0.441` | `0.917` | `0.502` | `1.051` (`0.029`) | Mask/MTE2 (`0.917`) |
| `L4096_causal` | `dkdv` | `450.47` | `80.73%` | `0.923` | `0.345` | `0.891` | `0.533` | `1.085` (`0.057`) | Causal `CV=0.057` + missing CV balance knobs |
| `L4096_window_W1024` | `fwd` | `156.92` | `50.73%` | **`0.669`** | `0.568` | `0.739` | **`0.790`** | `1.036` (`0.020`) | **AIV Vector (`0.790`)** + mask load |
| `L4096_window_W1024` | `dq` | `174.89` | `68.28%` | `0.815` | `0.403` | `0.855` | `0.462` | `1.036` (`0.020`) | Mask/MTE2 (`0.855`) |
| `L4096_window_W1024` | `dkdv` | `223.03` | `71.39%` | `0.859` | `0.332` | `0.844` | `0.499` | `1.036` (`0.032`) | Mask load on 7/9 `full` tiles |
| `L4096_sink_G4_W1024` | `fwd` | `167.61` | `47.66%` | `0.685` | `0.589` | `0.745` | **`0.803`** | `1.036` (`0.020`) | **AIV Vector (`0.803`)** + `KV0` sink waste |
| `L4096_sink_G4_W1024` | `dq` | `187.94` | `63.76%` | `0.829` | `0.413` | `0.869` | `0.469` | `1.041` (`0.019`) | `KV0` 96.9% sink-pad waste |
| `L4096_sink_G4_W1024` | `dkdv` | `255.16` | `62.61%` | `0.864` | `0.333` | `0.854` | `0.500` | `1.096` (`0.105`) | `KV0` imbalance (`CV=0.105`, cores 24–27 idle early) |

**Direct Implications for M1.2 & M1.3**:
1. **`Fwd` is strictly AIV Vector-bound (`aiv_vec_ratio = 0.790–0.870` vs `aic_mac = 0.669–0.762`)**: Eliminating `gen_mask_causal_with_window` + `tl.where` on `full` tiles (93.9% at `4K_causal`, 7/9 blocks at `4K_window`) plus enabling `multibuffer=True` & `enable_hivm_auto_cv_balance=True` in M1.2/M1.3 directly relieves the AIV bottleneck.
2. **`L1024_causal` `dkdv` (`max/mean = 1.365, CV = 0.211`)**: Confirms small-`L` Split-Q is needed alongside Serpentine ZigZag at `1K`.
3. **`L4096_sink_G4_W1024` vs `L4096_window_W1024`**: Adding `G=4` sink increases `dkdv` duration by **`+32.1 us` (`+14.4%`, `223.0 -> 255.2 us`)** and `fwd`/`dq` by **`+10.7 / +13.1 us`** due to `KV0` serial skew (`CV=0.105`) and 96.9% sink-band padding (`E/E_tile` `88.98% -> 81.81%`), validating both **M1.3 S1 (Split-Q)** and **M1.3 S2 (Narrow-Column Sink `BLOCK_N_sink=16/32`)**.

