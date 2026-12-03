# M1.1 Long-Tier Preliminary Analysis (`L=16384 / 52000`, Card 6 — Thermal/Power Throttling Audit)

> **Sources**: [m11_check_summary.json](file:///Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/results/m11_long_check/m11_check_summary.json), [m11_bench_summary.csv](file:///Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/results/m11_long_bench/m11_bench_summary.csv), [m11_bench_summary.json](file:///Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/results/m11_long_bench/m11_bench_summary.json), [m11_long_profile/](file:///Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/results/m11_long_profile/), [parse_m11_long_profile.py](file:///Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/analysis/parse_m11_long_profile.py), [m11_long_profile_parsed.json](file:///Users/boxuan/Projects/npu_load_balance/npu_env/a5_static_lb/analysis/m11_long_profile_parsed.json).  
> **Hardware & Audit Status**: Physical card `6` (`Ascend950PR_9579`, now permanently banned per user order `#43`). `m11_long_check` is **100% PASSED**; `m11_long_bench` suffered DVFS throttling (`750–1600 MHz`) on `L16384_causal` and all `L52000_*` cases. Recovered `m11_long_profile` raw exports (12 `PipeUtilization` `kernel_details.csv` + 7 `Occupancy` `visualize_data.bin`) confirm clean `1650 MHz` metrics on `16K_window/sink` and `52K_window` (`Fwd/dQ`), and recover cycle-equivalent `1650 MHz` projections for `16K_causal` and `52K_causal` (`swa_native`). Clean long-tier runs on a healthy non-`{4,5,6}` card remain pending.

---

## 1. Accuracy, Bitwise Determinism & A/B Equivalence (`m11_long_check`)

- **6/6 long cases (`L=16384` & `L=52000`, `16Q/8KV`, `D=128`) PASSED** exact subset CPU FP32 reference (`atol=rtol=0.005`, `violations = 0` across `out, dq, dk, dv`) and **100% bitwise BF16 determinism** (`repeat_equal = True`) for both `swa_native` and `swa_m11`.
- **A/B Equivalence (`swa_native` vs `swa_m11`)**: `bitwise_equal = True`, `violations = 0`, `max_abs = 0.0` on all 6 cases (`L=52000` non-128-aligned tail `52000 % 128 = 32` verified exact: `L52000_causal` `out max_abs=0.00814, dq=0.00117, dk=0.00001, dv=0.00000`).

---

## 2. Long-Tier Wall-Clock & Clock Audit (`m11_long_bench`, 3×128 MiB L2 Flush)

Per `master_plan.md` §1.3, **only `1650 MHz`-clean samples are valid**. Table below separates the `1650 MHz`-accepted subset from raw (throttled) medians:

| Case | Impl | Accepted `@1650 MHz` | Observed Clock Range (MHz) | `1650 MHz` Clean Step (us) / MFU | Clean Fwd / Bwd MFU | Raw Unfiltered Step (us) / MFU (INVALID if throttled) | Audit Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `L16384_causal` | `swa_native` | `1 / 20` | `850–1650` | `15,957.9` / **`82.03%`** | `71.22%` / `85.75%` | `21,659.9` / `60.44%` | **1 valid sample** (`19/20` throttled) |
| `L16384_causal` | `swa_m11` | `0 / 20` | `900–1650` | `—` | `—` | `20,588.2` / `63.58%` | **THROTTLED (exclude)** |
| `L16384_window_W1024` | `swa_native` | `5 / 20` | `1400–1650` | `2,743.7` / **`57.83%`** | `46.24%` / `62.35%` | `2,815.0` / `56.36%` | Valid (`5/20` subset) |
| `L16384_window_W1024` | `swa_m11` | `7 / 20` | `1400–1650` | `2,745.8` / **`57.78%`** | `45.66%` / `62.55%` | `2,785.1` / `56.97%` | Valid (`7/20` subset) |
| `L16384_sink_G4_W1024` | `swa_native` | `10 / 20` | `1450–1650` | `3,040.8` / **`52.37%`** | `43.00%` / `55.84%` | `3,070.6` / `51.87%` | Valid (`10/20` subset) |
| `L16384_sink_G4_W1024` | `swa_m11` | `7 / 20` | `1400–1650` | `3,038.0` / **`52.42%`** | `42.58%` / `56.06%` | `3,111.0` / `51.19%` | Valid (`7/20` subset) |
| `L52000_causal` | `swa_native` | `0 / 10` | `750–1650` | `—` | `—` | `243,250.8` / `54.21%` | **THROTTLED (exclude)** |
| `L52000_causal` | `swa_m11` | `0 / 10` | `750–1650` | `—` | `—` | `239,106.3` / `55.14%` | **THROTTLED (exclude)** |
| `L52000_window_W1024` | `swa_native` | `0 / 10` | `1350–1650` | `—` | `—` | `8,952.4` / `57.49%` | **THROTTLED (exclude)** |
| `L52000_window_W1024` | `swa_m11` | `0 / 10` | `900–1650` | `—` | `—` | `10,967.3` / `46.93%` | **THROTTLED (exclude)** |
| `L52000_sink_G4_W1024` | `swa_native` | `0 / 10` | `900–1650` | `—` | `—` | `12,005.1` / `43.04%` | **THROTTLED (exclude)** |
| `L52000_sink_G4_W1024` | `swa_m11` | `0 / 10` | `950–1650` | `—` | `—` | `10,101.7` / `51.15%` | **THROTTLED (exclude)** |

---

## 3. Key Findings & Root Cause of `L52K` Clock Collapse on Card 6

1. **Clean `L=16384` Baseline (`@1650 MHz` Subset)**:
   - **`swa_native` vs `swa_m11` parity at `16K` (`Hkv=8`)**: Identical within `0.1%` (`2,743.7 vs 2,745.8 us` on `window`, `3,040.8 vs 3,038.0 us` on `sink_G4`), confirming that at `16K` `Hkv=8`, `swa.py`'s `tail_kv_chunk_begin = 0` already bypassed `balance_ratio` for `G=0`.
   - **M1.3 `G=4` Sink Penalty at `16K`**: Adding `G=4` sink drops step MFU by **`-5.36 pp`** (`57.78% -> 52.42%`, `+292.3 us` / `+10.6%` step, `+236.4 us` / `+12.0%` Bwd) and leaves **`Fwd` at `42.6%–45.7%` MFU** (vs `62.5%` Bwd), matching the `L=4K` finding that M1.2/M1.3 must target `Fwd` AIV masking AND `G=4` `KV0` imbalance/padding.
   - **M1.2 `L=16384_causal` Ceiling (`1650 MHz` single sample)**: `82.03%` step MFU (`71.22%` Fwd, `85.75%` Bwd). Eliminating masks on `98.4%` `full` tiles + CV balance knobs should push `Fwd` from `71%` toward `80%+` and Bwd higher.

2. **DVFS Thermal/Power Throttling Diagnosis (`L16384_causal` & `L52000_*`)**:
   - **Quantitative Impact**: On `L16384_causal`, `swa_native`'s single `1650 MHz` sample ran **`15,957.9 us` (`82.03%` MFU)**, whereas the 19 throttled samples (`850–1600 MHz`) ran **`16,285–22,892 us` (`60.4%` raw MFU, up to `+43%` slower)**! Similarly, `L52000_causal` ran continuously for `~240 ms` per step and throttled to `750–1600 MHz` on `10/10` samples (`54–55%` raw MFU).
   - **Order-Dependent Cumulative Heat**: On `L52000_window_W1024`, the second-running implementation (`swa_m11`) throttled down to `900 MHz` (`10.97 ms` vs `8.95 ms`); on `L52000_sink_G4_W1024`, the second-running implementation (`swa_native`) throttled harder (`12.01 ms` vs `10.10 ms`).
   - **Action for Next Run (on healthy non-`{4,5,6}` card)**:
     1. Re-run `m11_long_bench` and `m11_long_profile` on a healthy card outside `{4,5,6}`.
     2. For `L=52000` sustained runs (`52K_causal` takes `~180–240 ms`/iter), consider adding a brief inter-iteration cooldown (e.g., `0.2–0.5s` sleep between `52K` timed iterations) or splitting `52K` `bench` runs with cooldown so DVFS stays locked at `1650 MHz`, and rely on `PipeUtilization` + `Occupancy` (fewer back-to-back active steps) to verify `1650 MHz` device kernel durations.


---

## 4. `m11_long_profile` (`PipeUtilization` + `Occupancy` PMU, Card 6)

### 4.1 Artifact Coverage & Clock Deconvolution

- **Recovered exports**: **12/12 `PipeUtilization` `kernel_details.csv`** captures across all 6 long cases (`swa_native` & `swa_m11`, 3 active launches per kernel), plus **7/12 `msprof op Occupancy` `visualize_data.bin`** captures (`L16384_*` for both `swa_native` & `swa_m11`, and `L52000_causal` for `swa_native`; `L52000_causal/swa_m11` was interrupted before `.bin` export and `L52000_window/sink` were not reached).
- **Disentangling core imbalance from DVFS throttling**:
  1. In CANN 9.1 `kernel_details.csv`, `cube_utilization(%) = aic_total_cycles / (28 * aicore_time_us * 1650) * 100 = (mean_core_cycles / max_core_cycles) * (actual_freq / 1650)`. Multiplying `implied_MHz = aic_total_cycles / (28 * aicore_time_us)` by `Occupancy` `cube_max_over_mean` yields the **imbalance-corrected active AI Core clock** `corr_MHz` per launch (`>= 1625 MHz` verifies clean `1650 MHz`). For example, `L16384_sink_G4_W1024` `swa_m11` `dkdv` reports `cube%=94.8%` (`implied_MHz = 1564.4`), which multiplied by `max/mean = 1.055` equals **`1650.0 MHz`** (no throttling — pure `5.2%` tail-wave imbalance).
  2. In `msprof op Occupancy`, `Cube0 Duration (μs)` (`cube_max_us`) converts hardware cycles at nominal `1650 MHz`, whereas `duration` (`task_us`) is wall-clock task time. Thus `eff_MHz = 1650 * cube_max_us / task_us` reveals intra-kernel throttling even when `cur_freq` samples `1650 MHz` (`L52000_causal/swa_native`: `eff_MHz = 1360 / 1231 / 1146 MHz`), while `cube_max_us` (and `PipeUtilization` `cyc1650 = dur * corr_MHz / 1650`) gives the **cycle-equivalent `1650 MHz` kernel duration & MFU**.

---

### 4.2 `PipeUtilization` Kernel Breakdown (`L=16384` & `L=52000`)

Tables show `Fwd` (`4HDE`), `dQ` (`6HDE`), `dK/dV` (`8HDE`), and 3-kernel `Step` (`18HDE`) effective MFU vs `378 TFLOPS` BF16 peak. For cases with partial/full throttling, **`1650 MHz` clean launches** (`corr_MHz >= 1625`) and **cycle-equivalent `1650 MHz` projections** (`cyc1650`) are reported alongside raw 3-launch means. Pipe ratios (`mac / fix / mte2 / vec`) are `pipe_time / active_core_time`.

| Case & Impl | Kernel | Raw Dur (us) / MFU | Clean `@1650 MHz` Dur / MFU | `cyc1650` Proj Dur / MFU | `aic_mac` | `aic_fix` | `aic_mte2` | `aiv_vec` | `corr_MHz` Range (MHz) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `L16384_causal` (`swa_native`) | `Fwd` | `4053.0` / `71.77%` | `—` (`0/3`) | `3935.7` / **`73.91%`** | `0.842` | `0.786` | `0.846` | **`0.941`** | `1578–1623` |
| | `dQ` | `4903.1` / `88.99%` | `—` (`0/3`) | `4577.0` / **`95.33%`** | `0.975` | `0.468` | `0.971` | `0.526` | `1495–1602` |
| | `dK/dV` | `7770.8` / `74.87%` | `—` (`0/3`) | `6547.5` / **`88.86%`** | `0.934` | `0.341` | `0.924` | `0.539` | `1330–1487` |
| `L16384_causal` (`swa_m11`) | `Fwd` | `4137.0` / `70.31%` | `—` (`0/3`) | `3924.1` / **`74.13%`** | `0.843` | `0.786` | `0.841` | **`0.942`** | `1484–1622` |
| | `dQ` | `4781.1` / `91.26%` | `4641.7` / `94.00%` (`1/3`) | `4582.4` / **`95.22%`** | `0.975` | `0.468` | `0.971` | `0.526` | `1539–1629` |
| | `dK/dV` | `7205.5` / `80.74%` | `—` (`0/3`) | `6677.7` / **`87.12%`** | `0.932` | `0.330` | `0.914` | `0.521` | `1465–1607` |
| `L16384_window_W1024` (`swa_native`) | `Fwd` | `649.4` / `54.29%` | `649.4` / **`54.29%`** (`3/3`) | `648.9` / `54.33%` | `0.690` | `0.587` | `0.806` | **`0.813`** | `1647–1650` (clean) |
| | `dQ` | `728.9` / `72.55%` | `728.9` / **`72.55%`** (`3/3`) | `731.9` / `72.26%` | `0.840` | `0.416` | `0.882` | `0.474` | `1656–1658` (clean) |
| | `dK/dV` | `937.3` / `75.23%` | `937.3` / **`75.23%`** (`3/3`) | `939.7` / `75.04%` | `0.879` | `0.339` | `0.876` | `0.510` | `1652–1655` (clean) |
| `L16384_window_W1024` (`swa_m11`) | `Fwd` | `648.8` / `54.34%` | `648.8` / **`54.34%`** (`3/3`) | `647.1` / `54.49%` | `0.690` | `0.587` | `0.807` | **`0.813`** | `1645–1646` (clean) |
| | `dQ` | `730.9` / `72.36%` | `730.9` / **`72.36%`** (`3/3`) | `731.1` / `72.34%` | `0.839` | `0.415` | `0.883` | `0.473` | `1648–1655` (clean) |
| | `dK/dV` | `954.9` / `73.85%` | `954.9` / **`73.85%`** (`3/3`) | `954.3` / `73.90%` | `0.883` | `0.333` | `0.850` | `0.499` | `1647–1650` (clean) |
| `L16384_sink_G4_W1024` (`swa_native`) | `Fwd` | `706.9` / `50.06%` | `706.9` / **`50.06%`** (`3/3`) | `705.3` / `50.18%` | `0.703` | `0.614` | `0.828` | **`0.820`** | `1644–1647` (clean) |
| | `dQ` | `808.4` / `65.67%` | `792.0` / **`67.03%`** (`2/3`) | `791.7` / `67.05%` | `0.855` | `0.425` | `0.899` | `0.481` | `1551–1655` |
| | `dK/dV` | `1117.5` / `63.34%` | `1106.3` / **`63.98%`** (`2/3`) | `1104.3` / `64.10%` | `0.863` | `0.329` | `0.896` | `0.499` | `1598–1650` |
| `L16384_sink_G4_W1024` (`swa_m11`) | `Fwd` | `707.1` / `50.05%` | `707.1` / **`50.05%`** (`3/3`) | `705.7` / `50.15%` | `0.702` | `0.613` | `0.828` | **`0.820`** | `1646–1647` (clean) |
| | `dQ` | `791.0` / `67.12%` | `791.0` / **`67.12%`** (`3/3`) | `792.7` / `66.97%` | `0.855` | `0.425` | `0.900` | `0.480` | `1652–1658` (clean) |
| | `dK/dV` | `1127.3` / `62.79%` | `1127.3` / **`62.79%`** (`3/3`) | `1127.3` / `62.79%` | `0.865` | `0.325` | `0.874` | `0.487` | `1647–1652` (clean) |
| `L52000_causal` (`swa_native`) | `Fwd` | `66,337.7` / `44.17%` | `—` (`0/3`) | `38,005.3` / **`77.10%`** | `0.877` | `0.844` | `0.869` | **`0.962`** | `927–961` (throttled) |
| | `dQ` | `72,543.3` / `60.59%` | `—` (`0/3`) | `44,781.2` / **`98.15%`** | `0.992` | `0.471` | `0.990` | `0.532` | `1006–1029` (throttled) |
| | `dK/dV` | `98,753.6` / `59.34%` | `—` (`0/3`) | `64,911.1` / **`90.28%`** | `0.930` | `0.339` | `0.923` | `0.537` | `1074–1097` (throttled) |
| `L52000_causal` (`swa_m11`) | `Fwd` | `67,090.2` / `43.67%` | `—` (`0/3`) | `38,399.7` / **`76.31%`** | `0.877` | `0.844` | `0.872` | **`0.962`** | `917–975` (throttled) |
| | `dQ` | `71,457.1` / `61.51%` | `—` (`0/3`) | `45,196.6` / **`97.25%`** | `0.992` | `0.472` | `0.987` | `0.532` | `1040–1048` (throttled) |
| | `dK/dV` | `98,086.0` / `59.75%` | `—` (`0/3`) | `67,345.9` / **`87.02%`** | `0.922` | `0.324` | `0.928` | `0.516` | `1116–1149` (throttled) |
| `L52000_window_W1024` (`swa_native`) | `Fwd` | `2098.0` / `54.52%` | `2078.7` / **`55.02%`** (`2/3`) | `2083.1` / `54.91%` | `0.698` | `0.594` | `0.813` | **`0.822`** | `1607–1656` |
| | `dQ` | `2404.4` / `71.35%` | `2345.8` / **`73.14%`** (`2/3`) | `2359.8` / `72.70%` | `0.847` | `0.418` | `0.888` | `0.477` | `1540–1663` |
| | `dK/dV` | `3106.5` / `73.64%` | `2988.9` / **`76.53%`** (`2/3`) | `2980.1` / `76.76%` | `0.890` | `0.343` | `0.869` | `0.516` | `1469–1649` |
| `L52000_window_W1024` (`swa_m11`) | `Fwd` | `2078.4` / `55.03%` | `2078.4` / **`55.03%`** (`3/3`) | `2080.2` / `54.98%` | `0.697` | `0.594` | `0.814` | **`0.821`** | `1651–1652` (clean) |
| | `dQ` | `2347.0` / `73.10%` | `2347.0` / **`73.10%`** (`3/3`) | `2355.0` / `72.85%` | `0.846` | `0.417` | `0.889` | `0.476` | `1655–1656` (clean) |
| | `dK/dV` | `3080.1` / `74.27%` | `3036.6` / **`75.33%`** (`2/3`) | `3037.8` / `75.30%` | `0.893` | `0.337` | `0.847` | `0.505` | `1583–1651` |
| `L52000_sink_G4_W1024` (`swa_native`) | `Fwd` | `2277.7` / `50.41%` | `2277.7` / **`50.41%`** (`3/3`) | `2273.2` / `50.51%` | `0.711` | `0.623` | `0.829` | **`0.828`** | `1637–1652` (clean) |
| | `dQ` | `2555.9` / `67.38%` | `2555.9` / **`67.38%`** (`3/3`) | `2563.5` / `67.18%` | `0.861` | `0.427` | `0.908` | `0.482` | `1654–1657` (clean) |
| | `dK/dV` | `3594.6` / `63.88%` | `3504.8` / **`65.52%`** (`1/3`) | `3495.7` / `65.69%` | `0.885` | `0.338` | `0.895` | `0.512` | `1572–1650` |
| `L52000_sink_G4_W1024` (`swa_m11`) | `Fwd` | `2286.2` / `50.22%` | `2271.1` / **`50.56%`** (`2/3`) | `2271.6` / `50.54%` | `0.712` | `0.623` | `0.829` | **`0.829`** | `1616–1652` |
| | `dQ` | `2555.4` / `67.40%` | `2555.4` / **`67.40%`** (`3/3`) | `2565.4` / `67.13%` | `0.861` | `0.427` | `0.908` | `0.482` | `1656–1657` (clean) |
| | `dK/dV` | `3636.9` / `63.14%` | `3580.1` / **`64.14%`** (`1/3`) | `3587.5` / `64.01%` | `0.884` | `0.332` | `0.869` | `0.498` | `1608–1655` |

**3-Kernel Device Step MFU Summary (`Fwd + dQ + dK/dV`) & `_swa_bwd_preprocess` Overhead**:
- `L16384_causal`: `swa_native` `cyc1650 = 86.92%` (`85.91%` incl. `prep=177.1 us`, raw `78.26%`); `swa_m11` `cyc1650 = 86.21%` (`85.21%` incl. `prep=177.5 us`, raw `81.19%`).
- `L16384_window_W1024`: `swa_native` clean `68.52%` (`63.58%` incl. `prep=174.9 us`); `swa_m11` clean `67.96%` (`63.27%` incl. `prep=175.1 us`).
- `L16384_sink_G4_W1024`: `swa_native` clean `61.13%` (`57.37%` incl. `prep=174.6 us`, raw `60.49%`); `swa_m11` clean `60.66%` (`56.86%` incl. `prep=175.0 us`).
- `L52000_causal`: `swa_native` `cyc1650 = 89.27%` (`88.92%` incl. `prep=584.7 us`, raw throttled `55.49%`); `swa_m11` `cyc1650 = 87.35%` (`87.01%` incl. `prep=594.1 us`, raw throttled `55.72%`).
- `L52000_window_W1024`: `swa_native` clean `69.43%` (`cyc1650=69.34%`, `65.28%` incl. `prep=461.1 us`, raw `67.64%`); `swa_m11` clean `68.97%` (`cyc1650=68.87%`, `64.87%` incl. `prep=461.3 us`, raw `68.57%`).
- `L52000_sink_G4_W1024`: `swa_native` clean `61.96%` (`cyc1650=62.01%`, `58.75%` incl. `prep=461.6 us`, raw `61.30%`); `swa_m11` clean `61.46%` (`cyc1650=61.33%`, `58.15%` incl. `prep=461.0 us`, raw `60.94%`).

---

### 4.3 28-Core `Occupancy` Load Balance vs Offline Simulation (`sim_m1_52k`)

All 7 recovered `Occupancy` captures (`replay_mode="kernel"`) report `28/28` active compute cores and `cur_freq = 1650 MHz`. Using `eff_MHz = 1650 * cube_max / task_us`, all 6 `L16384` captures ran at **`1612–1649 MHz`**, while `L52000_causal` (`swa_native`) throttled intra-kernel to **`1146–1360 MHz`**.

| Case & Impl | Kernel | `task_us` (Wall) | `cube_max_us` (`1650`-eq) | `eff_MHz` | `1650`-eq MFU (`cube_max`) | Occ `max/mean` | Occ `CV` | Offline Sim `max/mean` (`CV`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `L16384_causal` (`swa_native`) | `Fwd` | `4028.36` | `3934.88` | `1611.7` | `73.93%` | `1.016` | `0.007` | `—` |
| | `dQ` | `4581.43` | `4577.22` | `1648.5` | `95.33%` | `1.013` | `0.007` | `—` |
| | `dK/dV` | `6638.93` | `6504.58` | `1616.6` | `89.44%` | `1.025` | `0.017` | `1.0234` (`0.0156`) |
| `L16384_causal` (`swa_m11`) | `Fwd` | `3927.70` | `3923.14` | `1648.1` | `74.15%` | `1.015` | `0.007` | `—` |
| | `dQ` | `4585.86` | `4582.16` | `1648.7` | `95.23%` | `1.014` | `0.008` | `—` |
| | `dK/dV` | `6658.63` | `6651.24` | `1648.2` | `87.47%` | `1.013` | `0.009` | `1.0234` (`0.0156`) |
| `L16384_window_W1024` (`swa_native`) | `Fwd` | `644.80` | `642.91` | `1645.2` | `54.84%` | `1.008` | `0.004` | `—` |
| | `dQ` | `731.78` | `730.83` | `1647.9` | `72.36%` | `1.013` | `0.005` | `—` |
| | `dK/dV` | `929.76` | `928.15` | `1647.2` | `75.97%` | `1.014` | `0.010` | `1.0130` (`0.0088`) |
| `L16384_window_W1024` (`swa_m11`) | `Fwd` | `643.21` | `641.72` | `1646.2` | `54.94%` | `1.005` | `0.004` | `—` |
| | `dQ` | `728.34` | `727.29` | `1647.6` | `72.72%` | `1.010` | `0.004` | `—` |
| | `dK/dV` | `944.87` | `943.51` | `1647.6` | `74.74%` | `1.011` | `0.007` | `1.0130` (`0.0088`) |
| `L16384_sink_G4_W1024` (`swa_native`) | `Fwd` | `700.62` | `699.02` | `1646.2` | `50.63%` | `1.005` | `0.004` | `—` |
| | `dQ` | `791.20` | `790.11` | `1647.7` | `67.19%` | `1.010` | `0.005` | `—` |
| | `dK/dV` | `1067.44` | `1065.83` | `1647.5` | `66.41%` | **`1.055`** | **`0.119`** | `1.0628` (`0.1215`) |
| `L16384_sink_G4_W1024` (`swa_m11`) | `Fwd` | `700.84` | `698.93` | `1645.5` | `50.64%` | `1.006` | `0.003` | `—` |
| | `dQ` | `791.99` | `791.00` | `1647.9` | `67.11%` | `1.011` | `0.005` | `—` |
| | `dK/dV` | `1095.03` | `1093.41` | `1647.6` | `64.73%` | **`1.055`** | **`0.115`** | `1.0628` (`0.1215`) |
| `L52000_causal` (`swa_native`) | `Fwd` | `46,372.48` | `38,231.42` | `1360.3` | `76.64%` | `1.004` | `0.003` | `—` |
| | `dQ` | `60,113.09` | `44,846.49` | `1231.0` | `98.00%` | `1.005` | `0.002` | `—` |
| | `dK/dV` | `93,332.73` | `64,804.20` | `1145.7` | `90.43%` | `1.008` | `0.005` | `1.0073` (`0.0049`) |

---

### 4.4 Actionable Engineering Conclusions for M1.2 & M1.3

1. **`Fwd` is strictly AIV Vector-bound at BOTH `16K` and `52K` (`+15–20 pp` Primary Target)**:
   - On `L52000_causal`, clean/cycle-equiv `dQ` hits **`97.3%–98.2%`** MFU and `dK/dV` hits **`87.0%–90.4%`** (`CV = 0.005–0.009`), yet `Fwd` caps at **`73.9%–74.1%`** (`16K`) and **`76.3%–77.1%`** (`52K`) because **`aiv_vec_ratio = 0.941–0.962`** vs `aic_mac = 0.842–0.877`, `aic_fixpipe = 0.786–0.844`. Almost all `16K/52K` causal tiles (`98.4%` at `16K`, `99.0%` at `52K`) are `full`, so stripping `gen_mask_causal_with_window` + `tl.where` off full tiles and enabling `multibuffer=True` + CV balance knobs is essential to unblock `Fwd`.
   - On `window_W1024`, `Fwd` stays flat at **`54.3%` (`16K`) / `55.0%` (`52K`)** (`aiv_vec = 0.813–0.822`, `aic_mac = 0.690–0.698`), leaving a ~20 pp gap below `dQ`/`dK-dV` (`72.4%–76.5%`).
2. **`G=4` Sink Cost & Exact `CV=0.115–0.122` Wave Cliff at Long `L`**:
   - Adding `G=4` sink (`W=1024`) drops clean step MFU by **`-7.3 pp`** at `16K` (`68.5% -> 61.1%` / `68.0% -> 60.7%`) and **`-7.4 pp`** at `52K` (`69.4% -> 62.0%` / `69.0% -> 61.5%`).
   - `L16384_sink_G4_W1024` `Occupancy` directly verifies `sim_m1_52k.json`: in `dkdv`, cores `0–23` execute `1,051–1,093 us` while cores `24–27` finish early at **`713.9–746.0 us`** (`max/mean = 1.055`, **`CV = 0.115–0.119`** vs predicted `1.063 / 0.122`), alongside `E/E_tile` dropping `88.98% -> 80.71%` (`80.34%` at `52K`) from `KV0` sink padding — directly motivating M1.3 S1 (`Split-Q`) and S2 (`BLOCK_N_sink=16/32`).
3. **Thermal/Power Gate Validation on Long Kernels**:
   - `PipeUtilization` and `Occupancy` (`cube_max_us` vs `task_us`) independently explain the `52K_causal` raw collapse (`~240 ms` continuous runtime -> `917–1149 MHz` throttled clocks, `-37%` raw MFU), confirming the need to re-run `m11_long_bench` and `m11_long_profile` on a healthy non-`{4,5,6}` card with `--cooldown 0.5`.
