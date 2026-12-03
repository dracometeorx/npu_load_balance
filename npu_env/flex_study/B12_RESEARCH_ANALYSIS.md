# Ascend A5 短序列 Attention（12Q/4KV, L=1024）性能归因研究报告

> **核心研究问题**：在 BF16、B=1、L=1024、Hq/Hkv=12/4（连续 3 个 Q 头共享 1 个 KV 头）、D=128、全 128×128 主核的短序列 attention 场景下，**有效密度（块稀疏度）**、**核间负载长尾**与**主核之外的开销**分别能解释哪些性能差异？对端到端单步最值得优先优化的环节是什么？

---

## 0. 核心结论与一页定量摘要

### 一句话总结论

在 `B=1, L=1024, 12Q/4KV, D=128` 这一极短序列形状下，**有效计算量极小**（单步训练有效 FLOPs 仅 `2.96–9.67 GFLOPs`，按 28-Cube A5 标称 BF16 峰值 `378 TFLOPS` 折算，全芯片满算力理论下限仅 `7.8–25.6 µs`）：
1. **主核内部（~70–140 µs）**：**有效密度折损（`E/E_tile = 0.385–0.890`）**与**核间负载长尾 + 核内流水线非饱和**共同占据同一段主核时间（不可重复扣减），把主核有效 MFU 从 `100%` 压低至健康卡的 **`7.6%–18.4%`**（纯前向 `24.4%–30.7%`）；其中在 `window → window_sink` 同 W 配对中，仅给 `k<4` 增加 4 个全局 sink 位置就使有效密度下降 `17.5%–18.2%`、首 KV 块权重由 `3` 跃升至 `8`，导致普通调度 `post11` 的 `dK/dV` 主核变慢 **`+35.6% 至 +51.5%`**、Mojo tasklist 变慢 **`+48.5% 至 +63.3%`**、SWA 变慢 **`+11.7% 至 +13.2%`**。
2. **主核到完整设备阶段（~101–203 µs ready / ~140–610 µs fresh）**：`ready` 档设备辅助核（清零、cast、归约、post11 内部 `mask_out`/compact、SWA 预处理）增加 `30–88 µs`（占健康卡设备并集的 `26%–47%`），使设备阶段有效 MFU 再降约 `24%–49%`；`fresh` 档外部构建与布局转换额外增加 `32–463 µs` 设备任务。
3. **设备阶段到端到端单步墙钟（~358–514 µs ready / ~1,561–6,339 µs fresh）**：**主核之外的宿主机开销、构图/元数据构建与同步空档是端到端绝对主导瓶颈**。在健康卡（`1650 MHz`）上，`ready` 单步设备活动并集占空比仅 **`3.0%–22.0%`**（无 profiler 实测墙钟中约 **`60%–85%`** 为固定 CPU/启动/同步开销），`fresh` 单步占空比仅 **`3.4%–14.8%`**（其中 `build + H2D + CPU` 占 **`65%–91%`**）。因此，**单纯把主核优化数微秒几乎无法传导到端到端单步墙钟**（如第二阶段 `B-swa/n64` 在 `window_sink` 上将 `dK/dV` 压快 `-4.26 µs`、核间 `max/mean` 从 `1.753` 压至 `1.393`，但 3-seed `ready` 整步墙钟仅变 `-0.002 ms`，完全淹没于 ~345 µs 的固定开销与采样波动中）。
4. **物理卡混杂审计（关键方法论发现）**：本轮归档中 **物理卡 5 在第一阶段及第二阶段前半段处于 `875 MHz` 降频且 14–27 号 Cube 核组耗时暴涨 10–15×（核间 CV 异常升至 `0.71–0.79`）的退化态**，直接扭曲了原始汇总表中的 `mojo-text_image ready`（原始 `2.226 ms` vs 健康卡 `0.419 ms`）、`flash-causal-forward ready`（原始 `0.689 ms` vs 健康卡 `0.104 ms`）、多条第一阶段 trace 及第二阶段 `B-swa/default/swa-window-train ready`（导致原始配对表出现反向变慢 `+15.2 µs` 却墙钟快 `-0.336 ms` 的假象）。本报告所有核心结论均给出**原始汇总与健康卡（`1650 MHz`）双口径配对值**。

### 核心定量归因速览表（健康卡 `1650 MHz` 口径，单位按列标注）

| 归因维度 | 代表对比（同口径健康卡） | 关键量化变化 | 直接决定什么 | 核心证据路径 |
|---|---|---|---|---|
| **有效密度 `E/E_tile`** | `causal` (`0.890`) vs `window_sink W=170` (`0.385`) | 同 `128×128` 块内有效位置占比降 **56.7%**；`window` W=256→170 块数同为 21（`E_tile=344,064`），`E` 降 **30.3%** | 决定有效 MFU 理论天花板；块级无效计算直接拉低 `ps/E` 与主核 MFU | `truth/index.json`、`analysis/stage_mfu.csv` |
| **核间负载长尾** | `window → window_sink` (`W=170`, `KV0: 3→8`)；`text_image` (`W=256`, `rr → generic`) | post11 `dK/dV` `40.2→58.2 µs` (`+45.0%`)、`max/mean` `1.616→2.114`（W=256 卡4/6）；Mojo tasklist 在 `text_image W=256` 将 `dK/dV` 从 `61.5→38.5 µs`（`-37.4%`）、`max/mean` 从 `1.890→1.270` | 决定 `dK/dV` 主核时长（占反向主核 `58%–70%`）及核心利用率 | `analysis/core_balance.csv`、`analysis/stage_mfu.csv` |
| **核组闲置（源码映射）** | SWA `window` (`G=0`) vs `window_sink` (`G=4`)，第一阶段 `128×128` | `swa.py` 对 `G=0` 仍触发 `balance_ratio_=2`，仅激活 **16/28**（`window`）与 **20/28**（`window_sink`）核组；改 `BLOCK_N=64` 后激活 **28/28** 核组（`max/mean` 降至 `1.164/1.393`） | 解释为何 SWA `128×128` 在 `window` 下 `max/mean=1.82–1.87` 且 `CV=0.77–0.80` | `mojo_opset/.../a5/swa.py#L2043-L2075`、`phase2/pmu.json` |
| **主核外设备辅助任务** | `window_sink W=256 ready` 三实现（健康卡 trace） | 辅助核耗时：Mojo `30.4 µs`（22%）、SWA `36.1 µs`（30%）、post11 `45.6 µs`（27%）；`post11-text_image ready` 辅助核高达 `87.5–88.0 µs`（占设备并集 `43%–47%`） | 把训练有效 MFU 从主核 `9.3%–13.6%` 压低至完整设备 `6.8%–9.6%` | `analysis/auxiliary_and_gaps.csv`、`analysis/trace.json` |
| **外部构建与 CPU/同步空档** | `ready`（`0.36–0.51 ms`）vs `fresh`（`1.56–6.34 ms`） | `ready` 设备占空比仅 **`6.7%–22.0%`**（纯前向 `3.0%–5.7%`）；`fresh` 构建段占整步 **`65%–91%`**（post11 `text_image` 构建独耗 `5.504 ms`，占 `87.4%`） | **端到端单步墙钟的第一主导项**：`fresh` 由构建主导，`ready` 由 CPU 发射/框架/同步主导 | `analysis/components.csv`、`analysis/wall_by_W.csv`、`analysis/auxiliary_and_gaps.csv` |

---

## 1. 快照校验、实验口径与物理卡 5 混杂审计

### 1.1 已核验主快照与 `-handoff` 快照对账

按 `B12_ANALYSIS_HANDOFF.md` 第 11 行约定，核验了本地更新归档 `npu_env/flex_study/results/b12q4kv-l1024-all128/` 的 SHA-256 清单、运行状态与两阶段覆盖清单，确认其为第一阶段零差异、第二阶段补全全部 6 个可测 arm 的完整快照，**下文所有相对证据路径均默认相对于 `npu_env/flex_study/results/b12q4kv-l1024-all128/`**（项目源码路径则相对于仓库根目录 `/Users/boxuan/Projects/npu_load_balance/`）：

| 核验维度 | 主快照 `b12q4kv-l1024-all128/`（本文采用） | 交接快照 `b12q4kv-l1024-all128-handoff/` | 差异说明 |
|---|---|---|---|
| 清单哈希 `manifest_sha256` | `93309eb5170686b3499041f6328da0d70ad269f2687df55adad06807d9679fcc` | `194850ab4c53007ca1946651a5605db81778086f882750d0e0159596bfa13913` | 本地 `shasum -a 256 SHA256SUMS` 与两份 `LOCAL_VERIFICATION.json` 均一致 |
| 文件数 / 字节 / 校验失败 | `23,050` 文件 / `483,061,791 B` / `0` 失败 | `23,046` 文件 / `482,996,756 B` / `0` 失败 | 多出的 4 文件为补齐的 `B-swa/n64/swa-window_sink-train` seed 0 ready 产物 |
| 第一阶段覆盖 (`coverage_check.json`) | 15 用例、35/35 变体、105/105 正确性、2,700 独立墙钟、142 trace 步，缺失 0 | 完全一致（`diff -q` 零差异） | `REPORT.md` 完全一致 |
| 第二阶段覆盖 (`phase2/coverage_check.json`) | **6/6 可测 arm 完成**（24/24 墙钟格完成）、2 项 `A-post11/split` 编译期 UB 溢出 | 5/6 可测 arm 完成（缺 `B-swa/n64/swa-window_sink-train` seed 0 ready）、2 项 UB 溢出 | 唯一数值变化：`B-swa/n64/swa-window_sink-train ready` 墙钟由 2-seed `0.366 ms` (`Δ=-0.057 ms`) 变为 3-seed 完整中位数 **`0.421 ms` (`Δ=-0.002 ms`)** |
| 软件栈（实测记录） | CANN `9.1.0`；Mojo：`torch 2.7.1+cpu` / `torch-npu 2.7.1.post8` / `triton 3.2.0` / `triton-ascend 3.2.2`；基线：`torch-npu 2.7.1.post11` | 完全一致 | 证据：`environment/cann-version.info`、`mojo-causal-train/validate-0-fresh.json`、`post11-causal-train/validate-0-fresh.json` |

### 1.2 统一计量分母与口径定义

- **固定输入形状**：BF16，`B=1, L=1024, Hq=12, Hkv=4, D=128`（连续 3 个 Q 头共享 1 个 KV 头，`kv_head = q_head // 3`），`scale = 1/√128 ≈ 0.08838835`，`dropout = 0`，第一阶段稀疏块与前向/dQ/dK/dV 计算 tile 均实测审计为 `128×128`。
- **有效 FLOPs 与 MFU 分母**：令单头可见位置数为 `E`，则有效 FLOPs 为前向 `4HDE`、反向 `8HDE`、完整训练 `12HDE`（`H=12, D=128`）；分母统一为 28-Cube A5 标称 BF16 峰值 **`378 TFLOPS`**。
- **Tile 级矩阵乘估算（仅作核内算力效率参照，非有效 MFU）**：令非空块覆盖面积 `E_tile = (full + partial) × 128 × 128`，按前向系数 `4`（`QK^T + PV`）、dQ 系数 `6`（重算 `QK^T + dO V^T + dS K`）、dK/dV 系数 `8`（重算 `QK^T + dO V^T + P^T dO + dS^T Q`）估算整块执行时的矩阵乘工作量，与有效 MFU 严格分列。
- **墙钟与设备口径**：`fresh` 与 `ready` 墙钟均来自无 profiler 独立同步样本（每轮 30 样本，动态 mask 每个 W 占 10 样本），主表取三轮各自 p50 的中位数；分段测量（`analysis/components.csv`）因含额外同步仅用于相对占比诊断，不替代整步墙钟；设备占空比取同一条 trace 单步内所有设备活动区间并集（含已记录拷贝）除以该步同步墙钟。

### 1.3 物理卡 5 退化态专项审计（实测铁证）

**【实测】** 在 `analysis/pmu.json`（207 条启动记录）和 `phase2/pmu.json` 中，物理卡 `0/1/2/3/4/6` 均运行在 **`1650 MHz`**，而 **物理卡 5 在 2026-11-21（第一阶段）及 2026-11-23 17:44–17:49（第二阶段 `A-post11`）运行在 `875 MHz`**，且 28 个 Cube 核组呈现剧烈二分：
- **核 0–13**：耗时约为正常 `1650 MHz` 卡的 `1.85–1.95×`（与 `1650 / 875 = 1.886×` 频率比一致）；
- **核 14–27**：耗时暴涨至 **`232–518 µs`**（约为正常卡的 **`10–15×`**），将整核时长拖长 **15–20×**，并将核间 `CV` 从正常卡的 `0.12–0.38` 异常拉高至 **`0.71–0.80`**。
- **典型实测对照**（`analysis/pmu.json`、`analysis/core_balance.csv`）：
  - `mojo-window-train` `v=0`（`card=5, 875 MHz`）：`task_us = 666.71 µs`，核 0–13 中位数 `58.0 µs`、核 14–27 中位数 `370.3 µs`，`max/mean = 1.861`，`CV = 0.713`；同实现 `v=1`（`card=2, 1650 MHz`）：`task_us = 31.91 µs`，核 0–13 / 14–27 中位数 `23.5 / 24.4 µs`，`max/mean = 1.280`，`CV = 0.122`。
  - `post11-window-train` `v=1`（`card=5, 875 MHz`）：`task_us = 716.66 µs`，核 0–13 / 14–27 中位数 `48.4 / 358.6 µs`，`max/mean = 2.016`，`CV = 0.760`；同用例在 `paired_retest/post11-window-train/pmu-0-fresh-v1.json`（`card=4, 1650 MHz`）复测 `max/mean = 1.714`（3 次样本 `1.716 / 1.674 / 1.714`）。
- **状态恢复证据**：到 2026-11-23 19:28（第二阶段 `B-swa/default/swa-window-train` PMU 采集）时，物理卡 5 的 PMU 报告频率已恢复至 **`1650 MHz`**，但此前在 `B-swa/default/swa-window-train/bench-0-fresh/ready-v2.json`（`2.458 / 1.909 ms`）仍处于慢态，随后在 `bench-1/2` 降至 `0.723/0.659 ms`（fresh）与 `0.629/0.334 ms`（ready）。

**受物理卡 5 退化态影响的第一阶段全部条目汇总**（共 14/90 轮墙钟、9/30 组 trace、11/35 变体 PMU）：

| 数据类型 | 受卡 5 影响的条目 | 卡 5 实测值 | 同用例健康卡（1650 MHz）实测值 | 对原始汇总的影响 | 证据路径 |
|---|---|---|---|---|---|
| **第一阶段墙钟（重度扭曲中位数）** | `mojo-text_image-train ready`（seed 0, 1） | `2.226 / 2.258 ms` | seed 2（c6）：**`0.419 ms`** | **极严重**：原始中位数被拉高 `5.3×` 至 `2.226 ms` | `analysis/rounds.csv#L41-L43` |
| **第一阶段墙钟（重度扭曲中位数）** | `flash-causal-forward ready`（seed 0, 1） | `0.693 / 0.689 ms` | seed 2（c6）：**`0.104 ms`** | **极严重**：制造出 `ready (0.689)` 慢于 `fresh (0.544)` 的假象 | `analysis/rounds.csv#L77-L79` |
| **第一阶段墙钟（重度扭曲中位数）** | `swa-window_sink-train fresh`（seed 1, 2） | `3.259 / 3.147 ms` | seed 0（c0）：**`1.910 ms`** | **显著**：原始中位数 `3.147 ms` 偏高 `+64.8%` | `analysis/rounds.csv#L56-L58` |
| **第一阶段墙钟（单轮污染，中位数轻微偏移或未偏）** | `mojo-window ready (s2)`、`post11-window fresh (s0)`、`swa-window fresh (s0)`、`mojo-window_sink fresh (s1) / ready (s2)`、`post11-window_sink ready (s2)`、`rr-text_image ready (s0)`、`mojo-causal-fwd ready (s2)` | 分别为 `1.899 / 5.632 / 2.939 / 6.916 / 2.300 / 2.641 / 2.472 / 0.583 ms` | 健康卡中位数分别为 `0.445 / 1.570 / 2.743 / 2.243 / 0.445 / 0.378 / 0.489 / 0.111 ms` | `rr-text_image ready` 原始 `0.543` vs 健康卡2轮均值 `0.489 ms`；其余中位数偏差 `≤ 0.06 ms` | `analysis/rounds.csv#L19,20,27,31,37,50,67,89` |
| **第一阶段 Trace（主核慢 15–18×）** | `mojo-causal-train (fresh/ready)`、`post11-causal-train (ready)`、`post11-window (fresh)`、`mojo-window_sink (fresh)`、`mojo-text_image (fresh)`、`mojo-causal-fwd (fresh)`、`post11-causal-fwd (fresh)` | `F = 348–578 µs`、`dK/dV = 657–1161 µs`，占空比虚高至 `57%–91%` | 正常卡 `F = 18.6–35.0 µs`、`dK/dV = 29.6–68.3 µs`，占空比 `3%–22%` | **极严重**：`REPORT.md` 设备表中上述 8 条 trace 不可用于跨实现主核或占空比对比 | `analysis/stage_mfu.csv`、`analysis/auxiliary_and_gaps.csv` |
| **第一阶段 PMU（`875 MHz`, `CV > 0.71`）** | `mojo-window (v0)`、`post11-window (v1)`、`mojo-window_sink (v1)`、`post11-window_sink (v1, v2)`、`swa-window (v2)`、`mojo/generic-text_image (v2)`、`post11-text_image (v1, v2)`、`rr-text_image (v1)`、`flash-causal-fwd (v0)` | `task_us = 486–1030 µs`，`CV = 0.426–0.803` | 正常卡 `task_us = 28.4–72.5 µs` | `post11-window/window_sink (v1)` 已有 `paired_retest` 卡 4 复测；其余标明卡号与待补项 | `analysis/core_balance.csv`、`analysis/pmu.json` |

> **报告呈现约定**：下文所有表格均保留原始快照口径（与 `wall_by_W.csv`、`phase2/fixed_W.csv` 可逐行核对），同时凡涉及卡 5 污染的格子均并列标注 **健康卡（`1650 MHz`）配对值**，所有机理归因与优化建议均仅基于健康卡同口径证据。

---

## 2. CPU 真值、四类训练主对比与跨实现配对

### 2.1 CPU 真值与几何特征（`truth/index.json`）

| mask | W | G | 单头可见位置 `E` | 非空块覆盖 `E_tile` | 有效密度 `E/E_tile` | full / partial / empty | 各 KV 块关联 Q 块数 | 有效 FLOPs（F / B / 训练，GFLOPs） | Tile 矩阵乘估算（F / dQ / dK/dV，GFLOPs） |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| `causal` | 1023 | 0 | 524,800 | 589,824 | **0.8898** | 28 / 8 / 28 | `[8, 7, 6, 5, 4, 3, 2, 1]` | `3.224 / 6.449 / 9.673` | `3.624 / 5.436 / 7.248` |
| `window` | 256 | 0 | 230,272 | 344,064 | **0.6693** | **7** / 14 / 43 | `[3, 3, 3, 3, 3, 3, 2, 1]` | `1.415 / 2.830 / 4.244` | `2.114 / 3.171 / 4.228` |
| `window` | 204 | 0 | 189,010 | 344,064 | **0.5493** | **0** / 21 / 43 | `[3, 3, 3, 3, 3, 3, 2, 1]` | `1.161 / 2.323 / 3.484` | `2.114 / 3.171 / 4.228` |
| `window` | 170 | 0 | 160,569 | 344,064 | **0.4667** | **0** / 21 / 43 | `[3, 3, 3, 3, 3, 3, 2, 1]` | `0.987 / 1.973 / 2.960` | `2.114 / 3.171 / 4.228` |
| `window_sink` | 256 | 4 | 233,334 | 425,984 | **0.5478** | **7** / 19 / 38 | `[8, 3, 3, 3, 3, 3, 2, 1]` | `1.434 / 2.867 / 4.301` | `2.617 / 3.926 / 5.235` |
| `window_sink` | 204 | 4 | 192,280 | 425,984 | **0.4514** | **0** / 26 / 38 | `[8, 3, 3, 3, 3, 3, 2, 1]` | `1.181 / 2.363 / 3.544` | `2.617 / 3.926 / 5.235` |
| `window_sink` | 170 | 4 | 163,975 | 425,984 | **0.3849** | **0** / 26 / 38 | `[8, 3, 3, 3, 3, 3, 2, 1]` | `1.008 / 2.015 / 3.022` | `2.617 / 3.926 / 5.235` |
| `text_image` | 256 | 4 | 268,352 | 475,136 | **0.5648** | 7 / 22 / 35 | `[4, 4, 4, 5, 4, 5, 2, 1]` | `1.649 / 3.298 / 4.946` | `2.919 / 4.379 / 5.839` |
| `text_image` | 204 | 4 | 199,274 | 425,984 | **0.4678** | 2 / 24 / 38 | `[4, 4, 4, 1, 4, 4, 4, 1]` | `1.224 / 2.449 / 3.673` | `2.617 / 3.926 / 5.235` |
| `text_image` | 170 | 4 | 188,064 | 442,368 | **0.4251** | 1 / 26 / 37 | `[5, 3, 4, 2, 4, 3, 3, 3]` | `1.156 / 2.311 / 3.466` | `2.718 / 4.077 / 5.436` |

**【几何推导】** 三个关键结构性特征直接埋下后续性能差异的伏笔：
1. `window` 在 W=256/204/170 下的非空块总数恒为 `21`（`E_tile = 344,064`），`window_sink` 恒为 `26`（`E_tile = 425,984`）；但 **`W=256` 存在 7 个 `full` 块（主对角下方整条次对角带），而 `W=204/170` 的 `full` 块骤降为 `0`**。
2. 同 W 下给 `k<4` 增加 sink 仅增加 **`3,062–3,406`** 个可见位置（`E` 仅增 `+1.33%` 至 `+2.12%`），却把 `KV0`（`k ∈ [0,127]`）关联的 Q 块数从 **`3` 拉到 `8`**（新增 5 个每个仅含 `512 / 16,384 = 3.125%` 有效位置的极稀疏 partial 块），使 `E_tile` 暴涨 **`+23.81%`**、有效密度净降 **`17.5%–18.2%`**。
3. 在 `128×128` 块粒度下，总 KV 块数 `Hkv × (L/128) = 4 × 8 = 32`，而 A5 有 `28` 个 Cube 核组。`32 % 28 = 4` 形成典型的**“1 轮满载 + 4 块尾部波次”**几何形态。

### 2.2 四类 Mask 训练跨实现配对总表（原始 3-seed 中位数 + 健康卡配对）

数据来源：`analysis/wall_by_W.csv`、`analysis/rounds.csv`、各用例 `bench-*.json`（单位 ms，有效 MFU 分母为 `12HDE / 378 TFLOPS`；括号内标注健康卡数 `n` 与健康卡中位数）。

| mask | 实现 | fresh 原始 p50 (ms) | fresh 健康卡 p50 (ms) | fresh 健康卡 MFU (%) | ready 原始 p50 (ms) | ready 健康卡 p50 (ms) | ready 健康卡 MFU (%) | 按 W 健康卡 `ready` p50 (ms) `[W256 / W204 / W170]` | 关键观察（实测） |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `causal` | `mojo` | 2.164 | 2.164 (n=3) | 1.183 | 0.464 | 0.464 (n=3) | 5.518 | `0.464` (W=1023) | 3 轮均健康卡（c2/c4/c6） |
| `causal` | `post11` | **1.632** | **1.632** (n=3) | **1.568** | **0.393** | **0.393** (n=3) | **6.518** | `0.393` (W=1023) | ready 比 Mojo 快 `-0.071 ms`（-15.3%），尽管主核更慢（见 §4） |
| `window` | `mojo` | 2.077 | 2.077 (n=3) | 0.420 | 0.445 | 0.445 (n=2) | 2.05 | `0.445 / 0.443 / 0.445` | 三 W 几乎无差异（±2 µs），完全受限于固定框架开销 |
| `window` | `post11` | **1.596** | **1.570** (n=2) | **0.58** | 0.500 | 0.500 (n=3) | 1.832 | `0.514 / 0.497 / 0.489` | ready 三轮（c2/c2/c4）波动较大（`0.500 / 0.604 / 0.427 ms`） |
| `window` | `swa` | 2.939 | 2.743 (n=2) | 0.34 | **0.442** | **0.442** (n=3) | **2.011** | `0.439 / 0.442 / 0.444` | fresh 在多 W 切换下每次重做单槽模板（c6 `1.365 ms`, c4 `4.120 ms`） |
| `window_sink` | `mojo` | 2.306 | 2.243 (n=2) | 0.42 | 0.454 | 0.445 (n=2) | 2.08 | `0.450 / 0.442 / 0.440` | ready 相对 `window` 几乎无变化（+0–5 µs） |
| `window_sink` | `post11` | **1.971** | **1.971** (n=3) | **0.462** | **0.382** | **0.378** (n=2) | **2.50** | `0.392 / 0.370 / 0.373` | ready 反而快于 `post11-window`（`-0.122 ms`），系跨轮物理卡/发射抖动而非主核更快（主核反而慢 `+17.4–19.8 µs`） |
| `window_sink` | `swa` | 3.147 | 1.910 (n=1) | 0.50 | 0.452 | 0.452 (n=3) | 2.074 | `0.462 / 0.452 / 0.450` | fresh seed 1/2 均落卡 5（`3.259 / 3.147 ms`），seed 0 卡 0 仅 `1.910 ms` |
| `text_image` | `mojo` | **2.204** | **2.204** (n=3) | **0.438** | 2.226* | **0.419** (n=1) | **2.32** | `0.421 / 0.419 / 0.419` | *原始 ready `2.226 ms` 被卡 5（s0/s1）严重扭曲；c6 s2 为 `0.419 ms` |
| `text_image` | `post11` | 6.296 | 6.296 (n=3) | 0.155 | **0.364** | **0.364** (n=3) | **2.679** | `0.373 / 0.363 / 0.358` | `create_block_mask` 通用 `vmap` 构图高达 `5.504 ms`，fresh 慢 Mojo `2.86×` |

> **关键发现（实测）**：在健康卡 `ready` 档中，`post11` 的整步墙钟在 `causal`（`0.393 vs 0.464 ms`）、`window_sink`（`0.378 vs 0.445 ms`）与 `text_image`（`0.364 vs 0.419 ms`）上**反而快于或接近 Mojo Flex/SWA**，尽管 `post11` 的设备主核与设备总时长反而**更慢**（例如 `text_image W=170`：post11 完整设备 `185.3 µs` vs Mojo `122.9 µs`）。原因在于 `torch.compile(fullgraph=True)` 减少了 Python eager 调度与多次小算子发射的宿主机开销（见 §4.2）。

---

## 3. 同 W 下的 `window` 与 `window_sink` 配对归因

### 3.1 同 W、同实现、健康卡口径的 `dK/dV` 与完整反向/整步配对表

数据来源：`analysis/stage_mfu.csv`、`analysis/pipelines.csv`、`analysis/core_balance.csv`、`phase2/decisions.json`（含 `paired_retest/` 卡 4 复测）、`analysis/wall_by_W.csv` 与 `bench-*.json`。表中 `dK/dV µs`、`Cube MAC` 与完整反向均取健康卡 `ready` trace 中位数；`ps/E = dK/dV_us × 10⁶ / E`；`Cube max/mean` 与 `CV` 标注 PMU 物理卡号（**带 `†` 者该单次 PMU 落于卡 5 `875 MHz`，受半核退化影响**）。

| 实现 | W | 有效密度 `E/E_tile` (`win → ws`) | `dK/dV` 主核 µs (`win → ws`, 增幅) | `ps/E` (`win → ws`, 增幅) | Cube `max/mean` (`win → ws`) [PMU 卡号] | Cube `CV` (`win → ws`) | 活跃核组 (`win → ws`) | `Cube MAC` 比例 (`win → ws`) | 完整反向设备 µs (`win → ws`) | 健康卡 `ready` 整步 ms (`win → ws`) |
|---|---:|---|---|---|---|---|---|---|---|---|
| **post11** | 256 | `0.669 → 0.548` (-18.2%) | `48.76 → 66.12` (**+35.6%**) | `211.8 → 283.3` (+33.8%) | `1.750 → 2.114` [c6 / c4] | `0.286 → 0.358` | `28/28 → 28/28` | `0.423 → 0.487` | `105.9 → 127.9` (+22.0 µs) | `0.514 → 0.392` |
| **post11** | 204 | `0.549 → 0.451` (-17.8%) | `38.33 → 58.08` (**+51.5%**) | `202.8 → 302.1` (+49.0%) | **卡4复测 `1.714 → 2.132`** [c4 / c4]（原始含c5† `2.016 → 2.474`） | c5† `0.760 → 0.785` | `28/28 → 28/28` | `0.531 → 0.556` | `92.2 → 117.1` (+24.9 µs) | `0.497 → 0.370` |
| **post11** | 170 | `0.467 → 0.385` (-17.5%) | `40.16 → 58.22` (**+45.0%**) | `250.1 → 355.0` (+42.0%) | `1.616 → 2.582†` [c4 / c5†] | `0.226 → 0.788†` | `28/28 → 28/28` | `0.523 → 0.571` | `93.9 → 116.5` (+22.6 µs) | `0.489 → 0.373` |
| **mojo** | 256 | `0.669 → 0.548` (-18.2%) | `36.64 → 54.41` (**+48.5%**) | `159.1 → 233.2` (+46.6%) | `1.874† → 1.809` [c5† / c6] | `0.713† → 0.329` | `28/28 → 28/28` | `0.431 → 0.503` | `92.1 → 110.6` (+18.5 µs) | `0.445 → 0.450` |
| **mojo** | 204 | `0.549 → 0.451` (-17.8%) | `29.56 → 48.27` (**+63.3%**) | `156.4 → 251.0` (+60.5%) | `1.301 → 1.899†` [c2 / c5†] | `0.138 → 0.711†` | `28/28 → 28/28` | `0.534 → 0.582` | `78.8 → 101.6` (+22.8 µs) | `0.443 → 0.442` |
| **mojo** | 170 | `0.467 → 0.385` (-17.5%) | `30.12 → 48.25` (**+60.2%**) | `187.6 → 294.3` (+56.9%) | **`1.314 → 1.910`** [c4 / c2] | **`0.143 → 0.371`** | `28/28 → 28/28` | `0.528 → 0.586` | `80.7 → 99.7` (+19.0 µs) | `0.445 → 0.440` |
| **swa** | 256 | `0.669 → 0.548` (-18.2%) | `35.35 → 39.49` (**+11.7%**) | `153.5 → 169.2` (+10.2%) | **`1.867 → 1.757`** [c4 / c4] | **`0.803 → 0.662`** | **`16/28 → 20/28`** | `0.638 → 0.655` | `74.0 → 81.4` (+7.4 µs) | `0.439 → 0.462` |
| **swa** | 204 | `0.549 → 0.451` (-17.8%) | `34.91 → 39.49` (**+13.1%**) | `184.7 → 205.4` (+11.2%) | **`1.824 → 1.747`** [c6 / c2] | **`0.768 → 0.642`** | **`16/28 → 20/28`** | `0.632 → 0.668` | `71.6 → 78.6` (+7.0 µs) | `0.442 → 0.452` |
| **swa** | 170 | `0.467 → 0.385` (-17.5%) | `35.05 → 39.68` (**+13.2%**) | `218.3 → 242.0` (+10.9%) | `1.784† → 1.789` [c5† / c6] | `0.729† → 0.680` | **`16/28 → 20/28`** | `0.642 → 0.662` | `72.7 → 79.6` (+6.9 µs) | `0.444 → 0.450` |

### 3.2 哪些变化与 `KV0` 权重从 `3 → 8` 相符？

**【实测 + 源码推导】** 在固定 `W` 下，`window → window_sink` 的总可见位置 `E` 仅增加 `1.3%–2.1%`，总非空块数增加 `23.8%`（`21 → 26`），但最重单个 KV 块（`KV0`，4 个 KV 头各 1 个）的 Q 块权重从 **`3` 增至 `8`**（`2.67×`）：
1. **对无 KV 块拆分的两条 Flex 路径（`post11` 普通调度、`mojo` direct-only tasklist），`dK/dV` 增幅远超 `E_tile` 增幅（`+23.8%`）**：
   - **post11 普通静态分派**（`32` 块静态轮转映射到 `28` 核，其中 4 个核各承担 2 块）：在 `window` 下最重核是承担 2 块的尾波核（权重 `3+3=6` 或 `3+1=4`，如 `post11-window v=2 c4` 逐核最慢 4 核 `41.85 / 41.25 / 37.64 / 32.45 µs`，其余核 `17.4–26.2 µs`）；到 `window_sink` 后，**核 0 同时背负了权重 `8` 的 `KV0` 与一个尾块（总权重 `8+3=11` 或 `8+1=9`）**，从 `analysis/pmu.json` 可直接看到 `post11-window_sink v=0 c4` 核 0 飙升至 **`66.82 µs`**，而其余 3 个 `KV0` 核（核 8/16/24，仅单块权重 8）为 `45.4–47.4 µs`，普通单块核（权重 3）仅 `26.5–28.9 µs`！因此 `max/mean` 在同为健康卡的 `W=256`（c6→c4）从 **`1.750 → 2.114`**，在 `paired_retest` 同卡 `c4` `W=204` 从 **`1.714 → 2.132`**，`dK/dV` 主核上涨 **`+35.6% 至 +51.5%`**，`ps/E` 上涨 **`+33.8% 至 +49.0%`**。
   - **Mojo direct-only tasklist**（`mojo_opset/.../a5/flex_attention.py#L2164-L2260`）：通过 heavy-light 装箱把 `window` 的 32 块均衡分给 28 核（`W=170 c4` `max/mean` 仅 `1.314`，`CV = 0.143`，最慢 4 核 `36.7–37.1 µs`，其余 `24.1–30.3 µs`），因此 `window` 下比 `post11` 快 `10–12 µs`。但因采用 **direct-only（不拆分单个 KV 块）**，面对 `window_sink` 中 4 个不可拆分的权重-8 `KV0` 块时，装箱最多只能让每个 `KV0` 独占 1 核（不再叠尾块），最慢核下界被锁死在 **8 个 Q 块串行时长（~48–54 µs）**，而其余 24 核平均仅承载 `~3.0` 个 Q 块（`~24.5 µs`）。于是在完全干净的健康卡配对 `W=170`（c4 → c2）中，Mojo 的 `max/mean` 从 **`1.314 → 1.910`**，`CV` 从 **`0.143 → 0.371`**，`dK/dV` 飙升 **`+60.2%`**（`30.12 → 48.25 µs`）——**Mojo 与 post11 之间 ~10 µs 的差距，恰好对应 post11 核 0 额外叠加的 1 个尾块（~10–18 µs）**。
2. **SWA 表现出截然不同的低增幅（`+11.7% 至 +13.2%`）与 `max/mean` 反降（`1.867 → 1.757`）**：
   - **【源码推导 + PMU 实测】** 由 `mojo_opset/.../a5/swa.py#L2047-L2074` 可见：第一阶段显式传入 `global_window_size=0`（而非 `None`）时，`window` 仍满足 `GLOBAL_WINDOW is not None and LOCAL_WINDOW is not None`，算出 `gw_task=8, lw_task=3, balance_ratio_=8//3=2`。结果：
     - `window`（`G=0`）：`gw_kv_chunks=0`、`lw_kv_chunks=cdiv(8,2)=4`，总任务 `4×4=16`，**16 个核各打包 2 个局部 KV 块（单核权重 `3+3=6`），剩余 12 个核完全空转**（`pmu.json` 实测前 16 核 `20–36 µs`，后 12 核 `0.7–3.3 µs`，`active=16/28`，`CV=0.77–0.80`）。
     - `window_sink`（`G=4`）：`gw_kv_chunks=1`、`lw_kv_chunks=cdiv(7,2)=4`，总任务 `5×4=20`，**4 个核独跑权重-8 的 `KV0`，16 个核打包局部块（权重 `≤6`），仅 8 个核空转**（`active=20/28`）。
   - 因为 `window` 本身就已经把每核堆到了权重 6 且有 12 个空核，切到 `window_sink` 时最重核只是从“权重 6”涨到“权重 8”（`+33%` 理论，实测 `35.0 → 39.7 µs` 仅 `+13.2%`，因 5 个新增 sink 块仅 4 列有效且模板读取更短），且活跃核数从 `16 → 20` 反而缩小了全芯片 28 核均值分母里的零值占比，导致表观 `max/mean` 和 `CV` 反而略降！

### 3.3 影响归因的四大混杂与非线性因素（不可忽略）

1. **`W=256` 相对 `W=204/170` 在 Flex 中反而更慢（Full/Partial 双循环效应）**：`mojo-window` 与 `post11-window` 在 `W=256`（`36.6 / 48.8 µs`，`Cube MAC = 0.43 / 0.42`）均明显慢于 `W=204`（`29.6 / 38.3 µs`，`MAC = 0.53 / 0.53`）和 `W=170`（`30.1 / 40.2 µs`，`MAC = 0.53 / 0.52`），尽管三者非空块数完全相同（21 块）。唯一几何差异是 `W=256` 为 **`7 full + 14 partial`**，而 `W=204/170` 为 **`0 full + 21 partial`**。Flex 内核为 full 与 partial 维护两条独立循环，当同一 KV 块同时含 full 与 partial 时会执行两次循环建置与累加切换，显著拉低 MAC 比例；而采用单一连续循环的 SWA 在三 W 上耗时恒定（`35.35 / 34.91 / 35.05 µs`，`MAC = 0.63–0.64`）。
2. **`window_sink` 的 `Cube MAC` 比例反而普遍高于 `window`**：所有三实现、三 W 下 `window_sink` 的 `aic_mac_ratio` 均高于同 W `window`（例如 post11 `0.423→0.487` / `0.531→0.556` / `0.523→0.571`，mojo `0.431→0.503` / `0.534→0.582` / `0.528→0.586`）。这是因为 `KV0` 内循环从 3 步增至 8 步，摊薄了内核启动/尾声/L0C 写出固定周期，**提高了有效运行期内的 MAC 活跃占比，但做的矩阵乘有 `96.9%` 是被 mask 掉的无效填充计算（每块仅 `512/16,384` 有效）**。这也直接解释了为何第二阶段 `B-post11` 未触发。
3. **主核增量未能等幅传导到整步 `ready` 墙钟**：在健康卡上，`window → window_sink` 使完整反向设备时间增加 `+18.5–24.9 µs`（Flex）或 `+6.9–7.4 µs`（SWA），但无 profiler `ready` 整步墙钟中，Mojo 变化仅 `-5 至 +5 µs`、SWA 变化 `+6 至 +23 µs`，而 `post11-window_sink ready`（`0.370–0.392 ms`）甚至比 `post11-window ready`（`0.489–0.514 ms`）更快——因为 `post11-window ready` 跨轮运行在 c2/c2/c4 上且 c2 波动偏高（`0.500 / 0.604 ms`），而 `post11-window_sink ready` 健康轮在 c0/c6 上（`0.375 / 0.382 ms`），**~100 µs 级别的跨卡/宿主机发射抖动完全盖过了 ~22 µs 的主核真实差异**。
4. **物理卡 5 混杂**：原始 `REPORT.md` 归因表中 `post11 W=204/170 (ws)`、`mojo W=256 (win) / W=204 (ws)`、`swa W=170 (win)` 的 PMU `max/mean` 均混入了卡 5 数据（表 3.1 已标 `†` 并补充了 `paired_retest` 卡 4 复测结果 `1.714 → 2.132`）。

---

## 4. 主核 MFU 如何传导至端到端单步

### 4.1 三级 MFU 漏斗（主核 → 完整设备阶段 → 端到端墙钟）

为避免重复扣减，按时间轴严格分层：
- **第 1 层（主核有效 MFU）**：同一段主核耗时内部包含三项耦合损失——① 块内有效密度 `E/E_tile`、② 核内流水线非饱和（`Cube MAC < 1.0`，受 `MTE2`/`Fixpipe`/`Vector` 制约）、③ 核间长尾与空核（`max/mean > 1.0`）。**三者作用于同一段主核时间，不可相加扣减**；通过对比“基于有效 `E` 的主核 MFU”与“基于 `E_tile` 的 Tile 矩阵乘吞吐占比（`tile_FLOPs / kernel_us / 378T`）”即可分离密度折损与核内/核间硬件效率。
- **第 2 层（完整设备阶段 MFU）**：在主核总和之上叠加同步内的设备辅助核（清零、cast、归约、`mask_out`/compact、外部构建等）。
- **第 3 层（单步墙钟 MFU）**：在设备活动并集之上叠加 CPU 元数据/构图、Python/Dynamo/算子发射与同步等待空档（`1 - 设备占空比`）。

下表全部选用**健康卡（`1650 MHz`）**代表用例（来源：`analysis/stage_mfu.csv`、`analysis/trace.json`、`analysis/auxiliary_and_gaps.csv`、`analysis/wall_by_W.csv`）：

| 用例与 W | 档 | 有效密度 `E/E_tile` | 主核 F / dQ / dK/dV (µs) | 主核总和 (µs) | 完整设备并集 (µs) | 辅助核占比 (%) | 主核有效 MFU (%) [Tile 估 F/dQ/dKdV %] | 完整设备 MFU (%) | 健康卡墙钟 ms (MFU %) | Trace 占空比 (%) | 最大设备空档 µs（同期主要 CPU 调用） |
|---|---|---:|---|---:|---:|---:|---|---:|---|---:|---|
| `post11-causal` (1023) | fresh | 0.890 | `34.4 / 36.3 / 68.3` | 139.0 | 386.4 | 64.0% | **18.41%** `[27.9/39.6/28.1]` | 6.62% | `1.632` (**1.57%**) | 7.4% | `488.1` (`backward 269, forward 210, Torch-Compiled 185`) |
| `mojo-window` (256) | ready | 0.669 | `22.6 / 26.3 / 36.6` | 85.5 | 117.4 | 27.2% | **13.12%** `[24.7/31.9/30.5]` | 9.57% | `0.445` (**2.52%**) | 14.3% | `173.2` (`MojoFlexBwd 173, aten::zeros 21, zero_ 17`) |
| `post11-window` (256) | ready | 0.669 | `24.1 / 26.8 / 48.8` | 99.6 | 142.7 | 30.2% | **11.26%** `[23.2/31.3/22.9]` | 7.87% | `0.514` (**2.18%**) | 19.0% | `120.9` (`forward 79, CompiledRegion 68, backward 37`) |
| `swa-window` (256) | ready | 0.669 | `19.5 / 19.9 / 35.4` | 74.7 | 107.1 | 30.3% | **14.95%** `[28.7/42.2/31.6]` | 10.48% | `0.439` (**2.56%**) | 7.7% | `245.9` (`MojoSWAFunction 246, zeros_like 20, add 14`) |
| `mojo-window_sink` (256) | ready | 0.548 | `24.3 / 28.2 / 54.4` | 106.9 | 138.3 | 22.7% | **10.60%** `[28.5/36.8/25.5]` | 8.23% | `0.450` (**2.53%**) | 17.0% | `194.7` (`MojoFlexFwd 195, to 14, zeros 13`) |
| `post11-window_sink` (256) | ready | 0.548 | `27.1 / 29.2 / 66.1` | 122.4 | 167.3 | 26.8% | **9.33%** `[25.6/35.6/20.9]` | 6.80% | `0.392` (**2.90%**) | 20.9% | `162.4` (`backward 85, forward 74, CompiledBwd 47`) |
| `swa-window_sink` (256) | ready | 0.548 | `22.0 / 22.3 / 39.5` | 83.8 | 117.9 | 28.9% | **13.63%** `[31.5/46.6/35.1]` | 9.65% | `0.462` (**2.47%**) | 16.2% | `138.9` (`MojoSWAFunction 139, add 11, zeros_like 9`) |
| `mojo-window_sink` (170) | ready | 0.385 | `21.3 / 23.7 / 48.3` | 93.3 | 123.9 | 24.7% | **8.57%** `[32.5/43.8/28.7]` | 6.45% | `0.440` (**1.82%**) | 17.3% | `162.3` (`MojoFlexBwd 162, zeros 14, zero_ 11`) |
| `post11-window_sink` (170) | ready | 0.385 | `23.4 / 24.4 / 58.2` | 105.9 | 153.4 | 31.0% | **7.56%** `[29.6/42.6/23.8]` | 5.21% | `0.373` (**2.14%**) | 18.0% | `170.3` (`backward 86, forward 79, CompiledRegion 67`) |
| `swa-window_sink` (170) | ready | 0.385 | `22.5 / 22.5 / 39.7` | 84.7 | 115.8 | 26.9% | **9.44%** `[30.8/46.2/34.9]` | 6.90% | `0.450` (**1.78%**) | 15.4% | `138.5` (`MojoSWAFunction 139, add 12, zeros_like 8`) |
| `mojo-text_image` (256) | ready | 0.565 | `26.8 / 30.0 / 41.3` | 98.1 | 133.5 | 26.5% | **13.34%** `[28.8/38.6/37.4]` | 9.80% | `0.421` (**3.10%**) | 6.7% | `410.9` (`forward 336, MojoFlexFwd 248, empty_like 57`) |
| `post11-text_image` (256) | ready | 0.565 | `29.0 / 30.8 / 55.6` | 115.4 | 202.9 | **43.1%** | **11.34%** `[26.6/37.6/27.8]` | 6.45% | `0.373` (**3.51%**) | 11.2% | `595.5` (`forward 561, CompiledRegion 352, DynamoLookup 114`) |
| `post11-text_image` (256) | fresh | 0.565 | `30.6 / 32.2 / 60.7` | 123.6 | 525.4 | **76.5%** | **10.59%** `[25.2/36.0/25.5]` | 2.49% | `6.339` (**0.21%**) | **4.1%** | `1128.3` (`external_build_layout 1128, VmappedModIndex 302`) |
| `mojo-causal-fwd` (1023) | ready | 0.890 | `27.7 / — / —` | 27.7 | 31.8 | 12.7% | **30.74%** `[34.6 / — / —]` | 26.85% | `0.111` (**7.69%**) | **3.0%** | `432.9` (`forward 360, MojoFlexFwd 278, empty_like 78`) |
| `post11-causal-fwd` (1023) | ready | 0.890 | `35.0 / — / —` | 35.0 | 43.2 | 19.0% | **24.37%** `[27.4 / — / —]` | 19.74% | `0.101` (**8.43%**) | **4.6%** | `632.1` (`forward 585, CompiledRegion 371, DynamoLookup 134`) |
| `flash-causal-fwd` (1023) | ready | 0.890 | `28.1 / — / —` | 28.1 | 39.3 | 28.5% | **30.37%** `[34.1 / — / —]` | 21.72% | `0.104` (**8.22%**) | **5.7%** | `293.4` (`forward 293, empty_like 43, tril 24`) |

> **注**：`mojo-causal-train` 两条 trace 及 `post11-causal-train ready` trace 均落于卡 5（`875 MHz`），故训练级 causal 以 `post11-causal-train fresh`（c6）及 `mojo-causal-train` PMU（c6：`F=28.44, dQ=32.10, dK/dV=55.30 µs`，总主核 `115.8 µs`，折合主核 MFU **`22.09%`**）作为健康卡参照。

### 4.2 独立分段与“主核 MFU 更高为何端到端未必更快”

结合独立同步分段 `analysis/components.csv`（健康卡中位数，单位 ms）：

| 场景与代表实现 | `cpu` | `h2d` | `build` | `forward` | `bwd / sync` | 分段之和 (ms) | 独立整步健康卡 p50 (ms) | 核心瓶颈归属 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `mojo-window-train` fresh | 0.022 | 0.099 | **1.191** | 0.493 | 0.339 | 2.144 | 2.077 | `build` 占 56%，`fwd` 含懒建 tasklist 计划（~0.32 ms） |
| `post11-window-train` fresh | 0.015 | 0.052 | **1.084** | 0.183 | 0.267 | 1.601 | 1.570 | `build` 占 68%；无宿主计划重建，`fwd` 仅 `0.183 ms` |
| `swa-window-train` fresh | 0.015 | 0.044 | 0.120 | **1.926** | 0.299 | 2.404 | 2.743 | **多 W 切换下 `fwd` 每次重建单槽模板**（`tril/triu/zeros/H2D`） |
| `mojo-text_image-train` fresh | 0.074 | 0.156 | **1.230** | 0.527 | 0.323 | 2.310 | 2.204 | 专用 Triton builder 仅 `1.230 ms`（比 post11 快 `4.47×`） |
| `post11-text_image-train` fresh | 0.082 | 0.143 | **5.504** | 0.213 | 0.311 | 6.254 | 6.296 | PyTorch `create_block_mask` 4 重 `vmap` 构图占整步 **87.4%** |
| `mojo-window_sink-train` ready | — | — | — | 0.166 | 0.300 | 0.467 | 0.445 | 完整设备仅 `0.138 ms`，**宿主机发射/同步占 ~69%** |
| `post11-window_sink-train` ready | — | — | — | 0.154 | 0.330 | 0.484 | 0.378 | 完整设备 `0.167 ms`，但无分段同步时 `torch.compile` 流水隐藏更好 |
| `swa-window_sink-train` ready | — | — | — | 0.182 | 0.282 | 0.464 | 0.452 | 完整设备仅 `0.118 ms`，**宿主机与多核清零发射占 ~74%** |

**为什么主核 MFU 提高难以传导至端到端单步？**
1. **乘法漏斗的极端压缩**：以 `swa-window_sink (W=256) ready` 为例，Tile 级 `dQ` 矩阵乘可达 `46.6%` 峰值、`dK/dV` 可达 `35.1%` 峰值，经过密度折损（`×0.548`）后主核有效 MFU 为 **`13.63%`**；叠加 `36.1 µs` 辅助核（`aclnnInplaceZero 27.0 µs + _swa_bwd_preprocess 5.6 µs + aclnnAdds 3.4 µs`）降至完整设备 **`9.65%`**；再叠加无 profiler 下约 `344 µs` 的 Python/Autograd/ACL 发射与同步空档（trace 占空比 `16.2%`），端到端 `ready` 墙钟有效 MFU 跌至 **`2.47%`**。
2. **主核更快反被宿主机开销反超**：在 `window_sink W=256 ready` 中，SWA 主核仅 `83.8 µs`（比 post11 `122.4 µs` 快 `38.6 µs`，主核 MFU 高 `4.30` 个百分点），但 SWA 的 `ready` 整步墙钟（`0.462 ms`）反而慢于 post11（`0.392 ms`）。对比 `components.csv` 与 `auxiliary_and_gaps.csv` 可见，eager Python 路径（Mojo/SWA）在每次前向/反向需经历多层 `autograd.Function`、张量 `zeros_like`/`empty_like`/`to`/`add` 与多次 ACL `Enqueue/Dequeue` 调度，而 `post11` 在 `fullgraph=True` 编译图中将图内小算子融合并由统一 C++/Inductor wrapper 连续发射，在整步不插额外同步时抵消了 ~40 µs 的主核劣势。

---

## 5. 实测调度审计、`text_image` 定点诊断与 `causal` 三路纯前向

### 5.1 `post11` 逐变体实际调度审计

**【实测 + 源码核对】** 来源：`analysis/post11_dispatch.csv`、`analysis/dispatch.csv`、各 `post11-*/trace-0-ready.json`、`environment/config.py#L296-L318`、`environment/flex_attention.py#L2614-L2619,L3319-L3465`、`environment/flex_attention_tasklist.py#L70-L99`。

| 用例 | W（变体） | 环境变量 / 解析值 | 实际 dK/dV 路径 | 实际生成 Wrapper（相对 `cache/`）与调用行号 | 设备 trace 实测 dK/dV 核 | 归约核 / 主机建表 | 内部 `mask_out` 辅助核（设备耗时） |
|---|---|---|---|---|---|---|---|
| `post11-causal-train` | 1023 (v0) | 未设置 / `None` | **普通** | fwd: `5s/c5si...7t.py:670-701`<br>bwd: `jd/cjdc...6v.py:1500+` | `triton_flex_attention_bwd_dkdv_mask_out_8` | `0 / 0` | `workspace_mask_compact_3`、`bwd_mask_compact_2`（fresh fwd/bwd 辅助合计 `~30 µs`） |
| `post11-window-train` | 256/204/170 (v0-2) | 未设置 / `None` | **普通** | 同上结构（独立 cache） | `triton_flex_attention_bwd_dkdv_mask_out_8` | `0 / 0` | `compact_mapping_1` (`5.9–7.8 µs`) + `fwd_workspace_mask_compact_3` (`~5.2 µs`) + `bwd_mask_compact_2` + zeros（ready 辅助总 `42.9–44.5 µs`） |
| `post11-window_sink-train` | 256/204/170 (v0-2) | 未设置 / `None` | **普通** | fwd: `ac/cacy...rk.py`<br>bwd: `g3/cg3p...` | `triton_flex_attention_bwd_dkdv_mask_out_8` | `0 / 0` | 同上，ready 辅助总 **`45.6–48.3 µs`** |
| `post11-text_image-train` | 256/204/170 (v0-2) | 未设置 / `None` | **普通** | fwd: `ls/clsy...eq.py`<br>bwd: `qw/cqwc...` | `triton_flex_attention_bwd_dkdv_mask_out_8` | `0 / 0` | **`bwd_mask_compact_2` (`27.1–27.6 µs`) + `fwd_workspace_mask_compact_3` (`23.4–23.9 µs`) + `compact_mapping_1` (`7.3–8.4 µs`)**，ready 辅助总 **`87.0–88.0 µs`** |
| `post11-causal-forward` | 1023 (v0) | 未设置 / `None` | 纯前向 | `vw/cvww...yh.py:625-657` | — | `0 / 0` | `fwd_workspace_mask_compact_3` (`4.0 µs`) + `compact_mapping_1` (`2.3 µs`) + `workspace_offsets_0` (`1.9 µs`)，共 `8.2 µs` |

> **说明**：`dispatch.csv` 中 `post11-window_sink/text_image` 的 `source_launch` 列出现 `..._15` / `..._14`（来自 `validate` 阶段图编号），而 `trace_names` 与 `post11_dispatch.csv` 中均为 `triton_flex_attention_bwd_dkdv_mask_out_8` / `..._dq_mask_out_7`（来自独立编译缓存的 `trace-0-ready`），两者均为同款普通 `mask_out` 核，**均未启动 tasklist 或 reduce**。

**为何满足 `32 % 28 = 4` 尾部判据（`has_significant_tail = True`）却未触发拆分？**
- **【源码实证】** 在 `environment/config.py#L300` 中，`flexattention_dispatch_strategy` 默认值为 `None`；在 `environment/flex_attention.py#L2617-L2619` 中，仅当 `flexattention_dispatch_strategy == "bwd_dkdv"` 时 `use_dkdv_dispatch` 才为 `True`。因此默认配置下压根不进入 `is_dkdv_tasklist_eligible` 与 `should_use_dkdv_tasklist`（后者仅在显式开启 `bwd_dkdv` 时按 `full_rounds=1 <= 2` 且 `4/28 = 14.3% < 50%` 返回 `True`）。
- **内部 `mask_out` 代价**：`text_image` 因同时含文档隔离、前缀 sink 与图像双向规则，其 `mask_mod` 更复杂，导致 `post11` 每次公开前向/反向内部执行的 `fwd_workspace_mask_compact_3`（`~23.6 µs`）与 `bwd_mask_compact_2`（`~27.3 µs`）高达 **`~51 µs`**（几乎是 `window/window_sink` ~10 µs 的 5 倍！），使 `post11-text_image ready` 辅助核占比飙升至 `43%–47%`。

### 5.2 `text_image` 定点诊断：两次独立配对

`dispatch.csv#L16-L18,L31-L36` 已证实实际执行计划：**`mojo` 与 `generic` 均启用 `q_tasklist=True, dkdv_tasklist=True`（走 `flex_attention_backward_dkdv_kernel_tasklist`），而 `rr` 为 `q_tasklist=False, dkdv_tasklist=False`（走静态轮转 `flex_attention_backward_dkdv_kernel`）**。

#### 配对 ①：专用 Builder（`mojo`）vs 通用 Builder（`generic`）——比预计算构建

| 指标（同调度：`tasklist=True`） | `mojo`（专用 Triton builder） | `generic`（通用 builder） | 差值（`generic - mojo`） | 证据与解释 |
|---|---:|---:|---:|---|
| `fresh` 整步墙钟 p50（3 轮均健康卡） | **2.204 ms** | 2.644 ms | **+0.440 ms** (+20.0%) | `analysis/wall_by_W.csv#L42,L86` |
| 分段 `build` 中位数（`components.csv`） | **1.230 ms** | 1.701 ms | **+0.471 ms**（单步差值报告 +0.478 ms） | `analysis/components.csv#L86-L94,L176-L184`；`generic` 的 `external_build_layout` 设备工作量高达 `444–458 µs`（其中 `aclnnIndex 73–82 µs`） |
| 分段 `cpu / h2d / fwd / bwd`（fresh） | `0.074 / 0.156 / 0.527 / 0.323 ms` | `0.074 / 0.123 / 0.516 / 0.337 ms` | 几乎一致（±0.03 ms） | 说明 `fresh` `+0.440 ms` 差值几乎 100% 来自 builder 预计算 |
| `ready` 主核 `F / dQ / dK/dV` (`W=256/204/170`, c4) | `26.8/30.0/41.3` · `24.3/27.0/40.6` · `22.6/25.5/44.2 µs` | `26.0/30.5/38.5` · `23.3/27.0/40.3` · `23.3/25.1/46.1 µs` | `±1–3 µs`（同一主核路径） | `analysis/stage_mfu.csv#L33-L35,L63-L65` |
| `ready` 整步墙钟（**必须剥离卡 5**） | 原始 `2.226 ms`*；**健康卡 c6 (s2)：`0.419 ms`** | **健康卡 3 轮 (c0/c2/c0)：`0.438 ms`** | 健康卡差值仅 **`+0.019 ms`** | *`mojo ready` seed 0/1 落于卡 5（`2.226/2.258 ms`），剥离后二者 `ready` 几乎等价 |
| （对照）`post11-text_image` `fresh` | `6.296 ms`（`build = 5.504 ms`） | 比 `generic` 慢 `+3.652 ms`，比 `mojo` 慢 **`+4.092 ms`** | — | PyTorch `create_block_mask` 对复杂 `text_image` 的 4 重 `vmap` 构图是 `fresh` 最大灾难 |

#### 配对 ②：通用 Builder 下默认调度（`generic`, tasklist）vs 轮转调度（`rr`）——比负载均衡

| 指标（同 builder：通用） | `generic` (`tasklist=True`) | `rr` (`tasklist=False`) | 差值（`rr - generic`） | 证据与解释 |
|---|---:|---:|---:|---|
| `ready` `dK/dV` 主核 µs (`W=256 / 204 / 170`, 均 c4) | **`38.5 / 40.3 / 46.1 µs`** | `61.5 / 54.5 / 54.2 µs` | **`+23.0 / +14.2 / +8.1 µs`** (+18%–60%) | `analysis/stage_mfu.csv#L63-L65,L69-L71`；tasklist 在 `W=256` 压降 `dK/dV` 高达 **37.4%** |
| `ready` `F / dQ` 主核 µs (`W=256`, c4) | **`26.0 / 30.5 µs`** | `29.6 / 32.4 µs` | `+3.6 / +1.9 µs` | `q_tasklist=True` 同步均衡了前向与 dQ 的 Q 块分布 |
| `dK/dV` PMU `max/mean` & `CV` (`W=256`, c6 vs c2) | **`1.270` (`CV=0.146`)** | `1.890` (`CV=0.301`) | **`+0.620`** (`CV +0.155`) | `analysis/core_balance.csv`；`rr` 的 `max/mean=1.890` 与 `post11` 普通调度（`1.904`, c2）几乎一致 |
| `ready` 整步墙钟（原始 3-seed / 健康卡） | **`0.438 ms`** (c0/c2/c0: `0.445/0.422/0.438`) | 原始 `0.543 ms`（s0 c5=`2.472`）；**健康卡 2 轮 (c6/c4)：`0.435 / 0.543`（中位 `0.489 ms`）** | 原始 `+0.105 ms`；健康卡 **`+0.051 ms`** | `analysis/rounds.csv#L83-L85,L89-L91`；受 s2 c4 波动影响，但方向与主核一致（+28.5 µs 主核改善被放大/保留） |
| **`fresh` 整步墙钟（3 轮均健康卡）** | `2.644 ms`（`fwd = 0.516 ms`） | **`2.493 ms`**（`fwd = 0.217 ms`） | **`-0.151 ms`**（`rr` 反而更快！） | **【实测 + 源码推导】** `fresh` 模式下 tasklist 计划在首次 `forward` 中懒构建（含 D2H 权重同步 + Python/NumPy 装箱 + H2D，`fwd` 净增 `+0.299 ms`），单步内无法靠节省 `~20 µs` 主核时间回本；仅在 `BlockMask` 跨步复用（`ready` / 多层共享）时转正！ |

### 5.3 `causal` 三路纯前向对比（单列）

数据来源：`analysis/wall_by_W.csv#L74-L85`、`analysis/rounds.csv#L62-L79`、`analysis/stage_mfu.csv#L54-L59`、`analysis/auxiliary_and_gaps.csv#L54-L59`、`analysis/components.csv#L158-L175`。有效 FLOPs = `4HDE = 3.2244 GFLOPs`（`E=524,800`）。

| 实现 | `fresh` 3-seed p50 (ms, 均健康卡) | `fresh` MFU (%) | `ready` 原始 p50 (ms) | **`ready` 健康卡 p50 (ms)** | `ready` 健康卡 MFU (%) | 主核 `F` µs (健康卡) | 主核 MFU (%) | 完整设备 `F` µs (MFU %) | `ready` Trace 占空比 (%) | 公开接口内部仍执行的工作（实测 + 源码） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`post11`** | 1.121 | 0.761 | **0.101** | **0.101** (n=3: c4/c4/c6) | **8.43%** | 35.0 (c4) | 24.37% | 43.2 (19.74%) | 4.6% | 内部执行 3 个辅助核（`fwd_workspace_mask_compact_3 4.0 µs`、`compact_mapping_1 2.3 µs`、`workspace_offsets_0 1.9 µs`，共 `8.2 µs`）；CPU 侧含 `TorchDynamo Cache Lookup` 与 `empty_strided` |
| **`mojo`** | 1.648 | 0.518 | 0.112 | **0.111** (n=2: c4/c2; s2 c5=`0.583`) | **7.69%** | **27.7** (c6) | **30.74%** | **31.8 (26.85%)** | 3.0% | 设备辅助核极轻（`aclnnInplaceZero 2.5 µs + Cast 1.5 µs`，共 `4.0 µs`）；但 CPU 侧 `MojoFlexAttentionFunction` + `empty_like`/`zeros` 发射开销略高于编译图，故 `ready` 比 post11 慢 `+10 µs`（尽管主核快 `-7.3 µs`） |
| **`flash`** (`MojoPagedPrefillGQA`) | **0.544** | **1.569** | 0.689* | **0.104** (n=1: c6; s0/s1 c5=`0.693/0.689`) | **8.22%** | 28.1 (c4) | 30.37% | 39.3 (21.72%) | 5.7% | **【源码实证】** `mojo_opset/.../a5/flash_attention.py#L620-L621`：公开调用未传 `aux_mask` 时，每次前向均在设备现场创建 `torch.ones(1024, 3072, dtype=torch.bool).tril(1024)`，引入 `aclnnTril (4.0 µs) + OnesLike (3.6 µs) + Sub (3.6 µs)` 共 **`11.2 µs`** 辅助核及额外 CPU 发射！ |

**核心结论**：
1. 剥离卡 5 污染后，**规则固定的 `causal` 纯前向在 `ready` 档三者已收敛到 `0.101–0.111 ms`（差距仅 `10 µs`）**——并非原始表所呈现的“Flash 慢 6.8×”。
2. 真正的主核差距在于：**Mojo Flex（`27.7 µs`, MFU `30.74%`, `max/mean=1.092`）与 Flash Paged Prefill（`28.1 µs`, MFU `30.37%`）几乎打平，两者均快于 post11（`35.0 µs`, MFU `24.37%`, `max/mean=1.336`）约 `21%`**。
3. 在 `fresh` 档，Flash 凭借极轻的分页与 `prepare_metadata`（`build=0.377 ms`）远快于 post11（`1.121 ms`, `build=1.034 ms`）和 Mojo Flex（`1.648 ms`, `build=1.185 ms` + 首次计划构建 `~0.24 ms`）。

---

## 6. 第二阶段固定 `W=170` 消融与 SWA 单槽模板缓存因果链

### 6.1 第一阶段触发判定总表（`phase2/decisions.json`、`phase2/APPENDIX.md`）

| 消融项 | 状态 | 选中 `W` | 触发/未触发核心依据（按 `BENCHMARK_12Q4KV_1024_PLAN.md` §4） |
|---|---|---|---|
| **A-post11** (`bwd_dkdv` split/reduce) | **已触发** | **170** | post11 默认走普通 `dK/dV`；三 W 均满足 `KV0` 权重 `3→8`、`ps/E` 上升、Cube `max/mean` 上升；`W=170` 处表观 `max/mean` 增幅最大（`1.616 → 2.582`，注：后值落卡 5，但即使在健康卡 `W=256` `1.750→2.114` 与卡 4 复测 `W=204` `1.714→2.132` 均满足触发条件）。 |
| **B-post11** (`128×64` tile) | **未触发** | — | 虽然 `dK/dV` 是反向最大单个核，但两项附加条件均不满足：① 28/28 核组均分到 KV 工作（无空闲核）；② `window_sink` 的 `Cube MAC`（`0.487 / 0.556 / 0.571`）反而**高于**对应 `window`（`0.423 / 0.531 / 0.523`）。 |
| **B-swa** (`128×64` tile) | **已触发** | **170** | `dK/dV` 是反向最大单个核，且第一阶段任务映射与 PMU 证实存在空闲核组（`window` 仅 `16/28`、`window_sink` 仅 `20/28`）；在三 W 中取 `dK/dV` 主核最长者 `W=170`（`39.675 µs`）。 |

### 6.2 `A-post11`（显式 `bwd_dkdv` split/reduce）：编译期 UB 溢出，收益不可测

**【实测失败】** 显式设置 `TORCHINDUCTOR_ASCEND_FLEX_ATTENTION_DISPATCH_STRATEGY=bwd_dkdv` 后，`window` 与 `window_sink` 均通过资格检查并进入 tasklist 代码生成，但**在 Triton-Ascend 编译 `triton_flex_attention_bwd_dkdv_tasklist_15`（`BLOCK_M=128, BLOCK_N=128`）时发生 UB 溢出**：
- **精确报错原文**：`error: ub overflow, requires 2562048 bits while 2031616 bits available!`
  - 换算：需求 `2,562,048 / 8 / 1024 = 312.75 KiB`，可用 `2,031,616 / 8 / 1024 = 248.00 KiB`（`ub_bytes = 262,144 B = 256 KiB`，编译器保留 `8 KiB` 后可用 `248 KiB`），超出 **`+64.75 KiB` (+26.1%)**。
- **定位与复现证据**：
  - `window`：`phase2/A-post11/split/post11-window-train/validate-0-fresh-v2.json`（复现脚本 `validate-0-fresh-v2.command.sh`，生成核 `phase2/A-post11/split/cache/post11-window-train/inductor/t5/ct54zm5lw3yd5hqsnegkntk56yjpczoryxrme2bgpronxi4u256x.py:25`）。
  - `window_sink`：`phase2/A-post11/split/post11-window_sink-train/validate-0-fresh-v2.json`（复现脚本 `validate-0-fresh-v2.command.sh`，生成核 `phase2/A-post11/split/cache/post11-window_sink-train/inductor/bp/cbpwqxehccepbrqra4chasm6abebamqqjfvn2pxhzez3zsji6qgr.py:25`）。
- **结论边界**：**`post11` split/reduce 路径的耗时、reduce 开销及端到端收益均标记为不可测（编译失败）**。此外，同期固定 `W=170` 重测的 `A-post11/default` 基线墙钟与 fresh trace/PMU 几乎全部落在退化态卡 5（`875 MHz`，fresh 墙钟 `5.448 / 5.888 ms`、ready 墙钟 `2.270 / 2.776 ms`、fresh `dK/dV = 667.6 / 983.0 µs`），仅 `ready` trace 落在健康卡（`window c1: 38.91 µs`、`window_sink c4: 58.44 µs`）与 `window_sink fresh seed 1` 落在 `c6`（`1.519 ms`），与第一阶段健康卡主核（`40.16 / 58.22 µs`）吻合。跨实现对照上，Mojo 采用 direct-only tasklist（无 split/reduce 缓冲）在 `128×128` 下无 UB 溢出，可将 `window_sink W=170` 的 `dK/dV` 压至 `48.25 µs`（比 post11 普通路径快 `-9.96 µs`）。

### 6.3 `B-swa`（固定 `W=170`，`dK/dV` `128×128 → 128×64`）完整因果链检验

数据来源：`phase2/fixed_W.csv`、`phase2/paired_deltas.csv`、`phase2/trace.json`、`phase2/pmu.json`、`phase2/B-swa/*/*/bench-*.json` 及 `kernel_details.csv`。两套配置均通过 3-seed 正确性检验（`atol=rtol=0.005`），实际发射核均为 `_swa_bwd_dkdv_kernel`，且前向与 `dQ` 保持 `128×128`。

| mask | 配置 (`tile_n`) | 单头子块访问数（源码推导） | 单头总覆盖面积 (Δ) | 首个 128-token 区间覆盖面积 (Δ) | Trace `ready` `F / dQ / dK/dV` µs [卡号] | Trace `dK/dV` `MAC / MTE2` | PMU `dK/dV` `task / cube_max` µs [卡, 频率] | PMU 活跃核 & `max/mean` (`CV`) | 完整反向 Trace µs (`ready`) | 3-seed `ready` 墙钟明细 ms `[s0, s1, s2]` → 中位数 (Δ) |
|---|---|---:|---:|---:|---|---|---|---|---:|---|
| **`window`** | `default` (`128`) | 21 | 344,064 | 49,152 | `19.4 / 19.5 / 34.89` [c5] | `0.629 / 0.523` | `65.97* / 34.36` [c5, 1650] | `16/28` · `1.915` (`0.823`) | 71.87 | `[c5:1.909†, c5:0.629, c5:0.334]` → **0.629** |
| **`window`** | `n64` (`64`) | **36** (+71.4%) | **294,912** (-49,152, -14.3%) | **40,960** (-8,192, -16.7%) | **`28.7‡ / 29.0‡ / 40.46‡`** [c3] | `0.520 / 0.718` | **`27.24 / 26.52`** [c4, 1650] | **`28/28` · `1.164` (`0.107`)** | 87.09‡ | `[c6:0.423, c5:0.277, c5:0.293]` → **0.293** (`-0.336†`) |
| **`window_sink`** | `default` (`128`) | 26 | 425,984 | 131,072 | `21.5 / 22.1 / 39.56` [c3] | `0.675 / 0.574` | `39.56 / 38.88` [c3, 1650] | `20/28` · `1.753` (`0.642`) | 79.47 | `[c6:0.439, c5:0.304, c5:0.423]` → **0.423** |
| **`window_sink`** | `n64` (`64`) | **42** (+61.5%) | **344,064** (-81,920, -19.2%) | **90,112** (-40,960, -31.25%) | `21.6 / 22.0 /` **`35.30`** [c4] | `0.567 / 0.757` | **`35.63 / 34.97`** [c4, 1650] | **`28/28` · `1.393` (`0.171`)** | **74.53** (-4.95) | `[c4:0.421, c5:0.428, c5:0.303]` → **0.421** (**`-0.002`**) |

> **表注**：
> - `*` `B-swa/default/swa-window-train` PMU 在 c5 (`1650 MHz`) 上实测 `cube_max = 33.18–36.40 µs`（与 trace `34.89 µs` 一致），但 `task_us = 64.91–68.62 µs`（连同 `dq`/`fwd #1,#2` 的 `task_us` 均约为 `2×cube_max`），属 PMU 两次采样/波次计量或卡 5 调度特征，不代表单核耗时翻倍。
> - `‡` **关键证据分歧警示**：在 `B-swa/n64/swa-window-train` 的两次 trace 采集（`fresh c4` 与 `ready c3`）中，**连完全未改动（仍为 `128×128`）的前向 `F` 与反向 `dQ` 也同步从 `19.4 / 19.5 µs` 暴涨 `+48%–75%` 至 `28.7 / 29.0 µs`（ready）与 `34.4 / 34.0 µs`（fresh）**，而同配置的 `1650 MHz` PMU（c4）实测 `F = 19.15–20.09 µs`、`dQ = 19.35–20.67 µs`、**`dK/dV = 27.24 µs`（`cube_max = 26.52 µs`，快于 default `34.89 µs` 约 `-7.6 µs`！）**。

**逐项检验四步因果链**：
1. **是否减少了无效计算？（【源码推导】均减少，`window_sink` 减幅更大）**：
   - SWA 逐 KV 子块精确计算可见 Q 块范围（`per_kv_subblock`：`window` 为 `[2,3,2,3,2,3,2,3,2,3,2,3,2,2,1,1]` 共 36 子块；`window_sink` 为 `[8,3,2,3,2,3,2,3,2,3,2,3,2,2,1,1]` 共 42 子块）。
   - `window_sink` 首个 128-token 区间拆成 `[0..63]`（含 `k<4` sink，关联 8 个 Q 块）与 `[64..127]`（不含 sink，仅关联 3 个 Q 块！），使首区间覆盖面积直接削减 **`-40,960`（-31.25%）**，单头总覆盖面积削减 **`-81,920`（-19.2%）**。
   - `window` 单头覆盖面积亦削减 **`-49,152`（-14.3%）**，首区间削减 `-8,192`（-16.7%）。
2. **是否改善了核间均衡，副作用是什么？（【PMU 实测】均衡大幅改善，但显著转向 MTE2 访存受限）**：
   - `BLOCK_N=64` 将总 KV 块翻倍至 16，触发 `swa.py#L2057-L2071` 尾块重分，**两类 mask 均彻底消灭空核（`16/28 → 28/28`、`20/28 → 28/28`）**，`window` `max/mean` 从 `1.915 → 1.164`（`CV: 0.823 → 0.107`），`window_sink` `max/mean` 从 `1.753 → 1.393`（`CV: 0.642 → 0.171`）。
   - **但副作用清晰可见**：`BLOCK_N` 减半导致每个 Q/dO 块被重复搬运近一倍（子块访问数 `+61.5%` 至 `+71.4%`），`kernel_details.csv` 实测 `_swa_bwd_dkdv_kernel` 的 **`aic_mte2_ratio` 从 `0.52–0.58` 飙升至 `0.72–0.76`**，同时 `aic_mac_ratio` 从 `0.63–0.69` 跌至 `0.52–0.57`——算子从计算主导明显移向搬运主导。
3. **实际主核是否变快？**
   - **`window_sink`（【证据一致】确定变快）**：trace 与 PMU 高度一致，且未改动核 `F`/`dQ` 完全稳定（`21.5→21.6 µs`、`22.1→22.0 µs`）。`dK/dV` 主核从 `39.56 → 35.30 µs`（**`-4.26 µs` / `-10.8%`**；PMU `39.56 → 35.63 µs`），完整反向从 `79.47 → 74.53 µs`（**`-4.95 µs` / `-6.2%`**）。覆盖面积减幅（-19.2%）与全核激活的收益净胜过 MTE2 搬运上升的代价。
   - **`window`（【证据存在分歧，标为不充分】）**：按 `phase2/fixed_W.csv` 原始 trace 口径，`dK/dV` 从 `34.89 → 40.46 µs`（`+5.57 µs`）、完整反向 `+15.22 µs`；但因同一 trace 中未改动的 `F` 和 `dQ` 也异常暴涨 `+48%–75%`，而独立 `1650 MHz` PMU 中 `F/dQ` 正常且 `dK/dV` 反降至 **`27.24 µs`**（快于 default），**现有离线数据无法唯一判定 `n64` 在 `window` 下是变慢还是变快，须待同健康卡补测 trace 后定论**。
4. **收益是否传导到整步墙钟？（【实测】未传导）**：
   - **`window_sink`**：主快照补齐 3-seed 后，`ready` 墙钟为 `0.423 → 0.421 ms`（**`Δ = -0.002 ms` / `-0.5%`**），`fresh` 为 `0.518 → 0.520 ms`（`Δ = +0.002 ms`）。`-4.95 µs` 的完整反向收益完全被 ~345 µs 的宿主机固定开销与 10–120 µs 级跨轮波动淹没。
   - **`window`**：原始 `paired_deltas.csv` 中的 `ready Δ = -0.336 ms`（`0.629 → 0.293 ms`）和 `fresh Δ = -0.201 ms`（`0.723 → 0.522 ms`）**并非 `n64` 真实加速**——因为 `default` seed 0 落在退化态卡 5（`ready 1.909 ms, fresh 2.458 ms`），把 3 轮中位数推至偏高的 seed 1（`0.629 ms`），而 `default` seed 2（`0.334 ms`）与 `n64` seed 1/2（`0.277 / 0.293 ms`）处于同一量级（仅差 ~40 µs，且跨卡波动 `c6 0.423 ms` vs `c5 0.277 ms` 达 `0.146 ms`）。

### 6.4 SWA 单槽模板缓存命中对比（第一阶段多 W 切换 vs 第二阶段固定 W）

| 阶段与场景 | 缓存设计（`swa.py#L59-L128`） | `fresh` 前向命中 | `fresh` 反向命中 | `ready` 前向命中 | `ready` 反向命中 | 对 `fresh` 墙钟的实测影响 |
|---|---|---:|---:|---:|---:|---|
| **第一阶段多 W 轮换**（W=256/204/170 交替，`swa_template_hits.csv`） | 全局单槽 `_COMPRESSED_MASK`，键为 `(GW, LW, BLOCK_M, BLOCK_N)` | **0 / 180** (0%) | **180 / 180** (100%) | **180 / 180** (100%) | **180 / 180** (100%) | 每次 `fresh` 步更换 `W` 必 miss，在前向内重建模板（`tril/triu/zeros + H2D`），使 `fresh` 墙钟高达 **`1.91–3.15 ms`**（健康卡 `fwd = 1.47–1.93 ms`），而反向复用刚建好的单槽模板 |
| **第二阶段固定 `W=170`**（`phase2/B-swa/*/*/bench-*.json`） | 同上，但连续 30 步 `W` 恒为 170（热身后已驻留） | **360 / 360** (100%) | **360 / 360** (100%) | **360 / 360** (100%) | **360 / 360** (100%) | 模板全命中后，SWA `fresh` 墙钟从第一阶段的 **`1.91–3.15 ms` 骤降至 `0.518–0.522 ms`**（仅比 `ready` 慢 ~0.10 ms，用于输入转置与元数据）！ |

**【实测结论】** 单槽模板缓存对多变长/多窗口动态训练极为脆弱：在第一阶段多 W 切换时造成了约 **`1.4–2.4 ms/步`** 的无谓重建开销（占整步 `70%+`）；一旦固定 W（或改为多槽 LRU 缓存），该开销立刻归零。

---

## 7. 待补数据、编译失败项与证据边界清单

| 类别 | 具体项目 | 当前状态与原因 | 原始证据路径 |
|---|---|---|---|
| **编译失败（不可测）** | `phase2/A-post11/split/post11-window-train` 与 `post11-window_sink-train` | `triton_flex_attention_bwd_dkdv_tasklist_15` (`128×128`) 编译期 UB 溢出（`312.75 KiB > 248.00 KiB`），未进入计时 | `phase2/A-post11/split/*/validate-0-fresh-v2.json`、`.command.sh` |
| **待补测（第一阶段墙钟被卡 5 污染导致健康轮 `< 2`）** | `mojo-text_image-train ready` (s0/s1)、`flash-causal-forward ready` (s0/s1)、`swa-window_sink-train fresh` (s1/s2) | 仅剩 1 个健康卡 seed（c6/c0），三轮健康卡中位数缺失 | `analysis/rounds.csv#L41-43,56-58,77-79` |
| **待补测（第一阶段 trace/PMU 落卡 5）** | `mojo-causal-train` (fresh/ready trace)、`post11-causal-train` (ready trace)、`post11-window`/`mojo-window_sink`/`mojo-text_image`/`mojo-causal-fwd`/`post11-causal-fwd` (fresh trace)；以及 11 变体卡 5 PMU（除已复测的 `post11 W=204`） | 卡 5 `875 MHz` 且核 14–27 慢 10–15×，主核与占空比失真 | `analysis/stage_mfu.csv`、`analysis/core_balance.csv`、`analysis/pmu.json` |
| **待补测（第二阶段分歧与卡 5 污染）** | `phase2/B-swa/n64/swa-window-train`（fresh/ready trace）；`phase2/B-swa/default/swa-window-train`（seed 0 退化态卡 5）；`phase2/A-post11/default`（全部 bench 及 fresh trace/PMU 落卡 5） | `n64/swa-window` trace 连 `F`/`dQ` 也慢 `48%–75%`，与 1650 MHz PMU（`27.24 µs`）矛盾；`B-swa/default` seed 0 拉偏 3-seed 中位数 | `phase2/trace.json`、`phase2/pmu.json`、`phase2/B-swa/*/*/bench-*.json` |
| **证据尚不充分的解释** | 1. 物理卡 5 核 14–27 慢 10–15× 的底层硬件成因（例如单 die 降频/热节流/外部任务干扰）；<br>2. 同为 `1650 MHz` 健康卡间（如 c0/c2/c4/c6）仍存在 ~50–150 µs `ready` 墙钟波动（如 `post11-window ready` c2 `0.604 ms` vs c4 `0.427 ms`）的具体宿主机/CPU 亲和性成因 | 离线快照仅含 `npu-smi` 可用性检查与算子级 PMU/trace，缺乏芯片温度、功率墙、CPU 核绑定与系统负载日志 | `analysis/rounds.csv`、`analysis/pmu.json` |

---

## 8. 按证据排序的端到端优化优先级与适用边界

### 8.1 优先优化环节排序（按预期端到端收益从高到低）

#### 面向 `fresh`（每步动态掩码 / 变长变窗）场景

| 优先级 | 优化环节 | 实测问题规模与证据 | 预期端到端收益上限 | 具体技术方向 |
|---:|---|---|---|---|
| **P0** | **替换通用 `vmap` BlockMask 构建 & 消除 SWA 单槽模板颠簸** | `post11-text_image` `build = 5.504 ms`（占整步 **87.4%**）；`swa` 多 W 切换模板重建耗 **`1.4–2.4 ms`**（占整步 **70%+**）；Mojo 通用 builder 比专用 Triton builder 慢 `+0.471 ms` | `post11 text_image` 可减 **4.2–5.0 ms**（**-70%+**）；SWA 多 W 切换可减 **1.4–2.4 ms**（**-65%–75%**） | 1. 为 SWA 模板缓存改为按 `(GW, LW, BLOCK_M, BLOCK_N)` 索引的多槽 LRU 缓存（固定 W 实证即可把 fresh 压至 `0.52 ms`）；<br>2. 将 `post11` 与通用 Flex 的多文档/多模态掩码生成下沉为融合 Triton/C++ 专用 builder，消除 4 重 `vmap` 与大量 `aclnnIndex` 小核 |
| **P1** | **消除/延迟 Mojo 首次 `forward` 内的宿主机 tasklist 建表同步** | `fresh` 模式下 Mojo 默认 tasklist 在首次 `forward` 内因 D2H 权重同步 + Python/NumPy 装箱 + H2D 净增 **`~0.30 ms`**（见 `generic` vs `rr` `fwd: 0.516 vs 0.217 ms`），超过单步节省的 `~20 µs` 主核时间 | 单步动态 mask 可减 **~0.25–0.30 ms**（**-10%–14%**） | 1. 在极短序列（`L ≤ 1024, B=1`）且不复用 `BlockMask` 时跳过 host 侧 D2H 建表，或将轻量级装箱下沉为纯设备端小核（无 D2H 同步）；<br>2. 仅在跨层/跨步复用（`reuse ≥ 15`）或长序列时启用 host 建表 |
| **P2** | **降低 `BlockMask` 元数据构建本身的 `~1.1–1.2 ms` 固定延迟** | 即使是专用 Triton builder（`mojo-window` `1.191 ms`）或 `post11-window`（`1.084 ms`），`build` 仍占 `fresh` 整步 **55%–68%**，而对应设备工作仅 `233–253 µs`（占空比 `< 15%`） | 可减 **0.5–0.8 ms**（**-30%–45%**） | 合并 `create_mask_kernel` 前后的零散 `Cast`/`Zeros`/`Sort`/`Cumsum` 与同步点，减少 CPU-NPU 往返 |

#### 面向 `ready`（`BlockMask` / 模板 / 分页资源跨层复用）场景

| 优先级 | 优化环节 | 实测问题规模与证据 | 预期端到端收益上限 | 具体技术方向 |
|---:|---|---|---|---|
| **P0** | **压缩宿主机框架发射、Python/Autograd 包装与同步空档** | 健康卡 `ready` 整步 `358–514 µs` 中，完整设备活动并集仅 **`101–203 µs`**（占空比 `6.7%–22.0%`，纯前向仅 `3.0%–5.7%`），**60%–85% 墙钟为宿主机与空档**；`post11` 靠 `fullgraph=True` 即可在主核更慢的情况下反超 Mojo/SWA 整步墙钟 | 可减 **150–250 µs**（**-40%–55%**，潜在把 `ready` 有效 MFU 翻倍） | 使用 NPU Graph / ACL Graph 捕获整步计算流，或将 Mojo/SWA 的 C++/Dispatch 包装与清零/布局校验合并，消除逐算子 Python 发射空档 |
| **P1** | **精简公开接口内部的设备辅助核** | 1. `post11-text_image ready` 辅助核高达 **`87.5–88.0 µs`**（`bwd_mask_compact_2 + fwd_workspace_mask_compact_3` 占 `~51 µs`）；<br>2. Flash 公开前向每次现场构造 `1024×3072` 布尔 `aux_mask` 耗 **`11.2 µs`** 设备 + CPU 发射；<br>3. Mojo/SWA 每次反向 `ZerosLike`/`Cast`/`ReduceSum` 耗 `30–36 µs` | `post11 text_image` 可减 **~50–60 µs**（设备耗时 **-30%**）；Flash 纯前向可减 **~15–25 µs**（**-15%–24%**） | 1. 将 `post11` `mask_out` 压缩结果缓存到 `BlockMask` 对象跨层复用；<br>2. 缓存 Flash 默认 `aux_mask`（类似 SWA）而非每次调用重建；<br>3. 在主核内就地累加初始化 `dK/dV/dQ` 与融合 `delta` 预处理，省去独立 `ZerosLike`/`Cast` |
| **P2** | **修复 SWA `G=0` 误触发 `balance_ratio_=2` 与解决 `post11` `bwd_dkdv` UB 溢出** | 1. SWA `G=0` 误触发双块合并导致 **12/28 核空转**（`swa.py#L2047`）；<br>2. `post11` 显式 `bwd_dkdv` 因 `312.75 > 248 KiB` UB 溢出无法编译；<br>3. Mojo direct tasklist 在 `window_sink` 上 `KV0`（权重 8）不可拆导致 `max/mean=1.91` | 在 `L=1024` 短序列下，主核可再减 **5–18 µs**（对 `ready` 整步直接贡献 `< 5%`，但在 **P0/P1 消除后或长序列下收益将成倍放大**） | 1. 将 `swa.py#L2047` 判定改为 `GLOBAL_WINDOW is not None and GLOBAL_WINDOW > 0`；<br>2. 压缩 `post11` `bwd_dkdv_tasklist` 的 UB 生命周期（或调整 `intra_cache_num`/分块）以压入 `248 KiB`；<br>3. 仅在 `KV0` 极重且 MTE2 未饱和时采用局部 KV 细分（避免全局降 `BLOCK_N=64` 引发 `MTE2=0.76` 反噬） |

### 8.2 结论适用边界

1. **序列长度与批大小边界（关键外推警示）**：本结论严格适用于 **短序列、单样本（`B=1, L=1024, 12Q/4KV`，总有效计算仅 `3–10 GFLOPs`）** 场景。当 `L` 增长至 `4096–16384` 或 `B ≥ 4` 时，主核计算量按 `O(B·L·W)` 或 `O(B·L²)` 增长，而宿主机固定开销（`~250–350 µs`）与部分元数据构建开销增长远慢于计算量：
   - 届时设备占空比将从 `15%` 迅速攀升至 `70%–95%`，**有效密度（`E/E_tile`）与核间负载长尾（`KV0` 权重在 `L=16384` 下可达 `128` 而局部块仅 `3`！）将反超宿主机开销，成为端到端的第一决定因素**；
   - Mojo/post11 的 host 侧 tasklist 建表成本（~0.30 ms）也会在单步内即可完全回本，且 `bwd_dkdv` split/reduce（解决 UB 溢出后）的收益将变得至关重要。
2. **模型头数与硬件核数映射边界**：本实验 `Hkv × (L/128) = 4 × 8 = 32` 恰好略大于 A5 的 `28` Cube 核组（`32 % 28 = 4`），放大了单波尾块与 `KV0` 独占核的敏感度。若 `Hkv` 增大（如 8/16）或 `B` 增大使任务数远大于 `28`，静态轮转的相对尾波损失会自然收敛，但极端 sink 块（`KV0`）的串行长尾仍需靠 `KV` 维细分或 Q 维 split/reduce 破解。
3. **分块与融合边界**：`B-swa/n64` 证明在 `128×128 → 128×64` 的全局降块中，**减少块内无效面积（-14% 至 -19%）与抬高 Q/dO 重复访存（`MTE2: 0.52→0.76`）之间存在明确的平衡点**；对更窄窗口（如 `W ≤ 64`）或更长序列的 `window_sink`，`BLOCK_N=64` 的有效密度红利更大，而对高密度 `causal`/`window (W≥256)` 则会因算术强度减半而得不偿失。
4. **单卡单次采样边界**：本文所有分析基于单张 A5 卡串行执行（`MAX_JOBS=4`），未计入多卡通信、梯度累积或整模型其余层与 attention 之间的流水重叠；在实际训练整网中，若 attention 与前序线性层共享同一 `BlockMask` 且以异步流流水执行，端到端形态将更接近本文的 **`ready` + 设备阶段**口径，而非每次独立同步的 `fresh` 口径。
