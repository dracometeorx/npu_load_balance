# 给分析 Agent 的任务

请在 `/Users/boxuan/Projects/npu_load_balance` 离线分析下面这轮 Ascend A5 短序列 attention 实验。先读根目录 `AGENTS.md`，再读 `npu_env/flex_study/BENCHMARK_12Q4KV_1024_PLAN.md`。请回答一个研究问题：**在这组形状下，块稀疏度、核间负载长尾和主核之外的工作，分别能解释哪些性能差异？对端到端单步最值得优先优化的环节是什么？**

## 数据与口径

- 最终分析数据位于 `npu_env/flex_study/results/b12q4kv-l1024-all128/`。以下文件名均相对此目录。23,050 个文件已逐文件核验，清单 SHA-256 为 `93309eb5170686b3499041f6328da0d70ad269f2687df55adad06807d9679fcc`。先看 `LOCAL_VERIFICATION.json`、`coverage_check.json` 和 `phase2/coverage_check.json`，再看 `REPORT.md`、`phase2/APPENDIX.md`。同级带 `-handoff` 后缀的目录保留了补测之前的快照。
- 实验固定 BF16、B=1、L=1024、Hq/Hkv=12/4、D=128、连续三个 Q 头共享一个 KV 头。Mojo A5 为 `hw/950-perf` 的 post8，基线为已部署的 torch-npu 2.7.1.post11 Inductor，CANN 为 9.1.0。第一阶段的 mask、前向、dQ、dK/dV 都是 128×128；window 显式传整数 G=0，window_sink 传 G=4。变体 W 为 256、204、170。
- 第一阶段有 15 个实现与用例组合、35 个变体、105 项正确性和 2,700 个独立墙钟样本。fresh 和 ready 都是每个样本独立同步的**一次公开调用**。保留每轮 p50/p95，主比较用三轮 p50 的中位数。训练和 causal 纯前向各自比较。分段测量有额外同步，整步墙钟取独立实测值。
- 第二阶段选中 W=170。post11 显式 split/reduce 的两个 mask 都在编译时发生 UB 溢出，需要 312.75 KiB，可用 248 KiB。可分析触发依据和已测默认路径，split 的耗时及收益标为不可测。post11 的 128×64 未触发。SWA 的 128×64 已触发，只有 dK/dV 的 KV 边变为 64。
- 最终归档中 SWA 的四组配置均通过三 seed 正确性，24/24 组墙钟、8/8 份 trace 和 4/4 组逐核 PMU 均齐全。`B-swa/n64/swa-window_sink-train` 的 seed 0、ready 已补齐 30 个样本。请据最终附表重算三轮配对汇总。

## 分析顺序

1. **从同 W 的 window 与 window_sink 入手。** 用 `truth/index.json` 核对单头可见位置 E、非空块数、首个 KV 块关联的 Q 块数和有效密度 `E/E_tile`。按 W、实现和计时口径配对，比较 dK/dV 的 µs、µs/E、Cube 核组时长 max/mean 与 CV，再看完整反向和整步墙钟。说明哪些变化与首个 KV 块从 3 个关联 Q 块增至 8 个相符，并列出影响归因的因素。
2. **解释主核 MFU 如何传导至单步。** 依次核对前向与反向主核、完整设备阶段、fresh/ready 墙钟的分母。有效 FLOPs 分别用 4HDE、8HDE、训练 12HDE；同型 A5 的标称峰值为 378 TFLOPS。结合 trace 区间并集、辅助任务、CPU 调用和同步空档，解释主核 MFU 较高时端到端是否也改善。密度、Cube MAC 与核间长尾可同时影响同一段耗时，归因时避免重复扣减。
3. **用实测调度检验假设。** 查 `analysis/post11_dispatch.csv`、生成 wrapper、实际调用点及设备 trace，逐变体说明 dK/dV 路径和 reduce 是否启动。对 text_image 的三组分别做两次配对：专用与通用 builder 比构建，通用 builder 下默认调度与轮转比负载。用实际 plan、构建分段和 fresh/ready 差值解释。causal 三路纯前向单列，说明公开接口内部仍做了哪些工作。
4. **用 SWA 的固定 W 消融检验因果链。** 用 `phase2/fixed_W.csv`、`paired_deltas.csv`、`trace.json` 和 `pmu.json`，核对实际 launch、每头子块访问数、首个 128-token 区间的覆盖面积、dK/dV 时长、完整反向及两个墙钟口径。分别判断两种 mask 是否减少了无效计算、实际主核是否变快以及收益是否传到整步。固定 W 配对和第一阶段多 W 切换的 SWA 单槽模板命中情况应分别核对。

关键证据入口还有 `analysis/wall_by_W.csv`、`rounds.csv`、`stage_mfu.csv`、`core_balance.csv`、`pipelines.csv`、`components.csv`、`auxiliary_and_gaps.csv` 和 `swa_template_hits.csv`（均在 `analysis/`）。分歧回到具体用例目录的样本、原始 trace、PMU 及实际代码。记录物理卡差异和重复采样波动；报告里区分实测、源码推导及仍无充分证据的解释。

## 交付

请把中文技术分析写到 `npu_env/flex_study/B12_RESEARCH_ANALYSIS.md`。先给最重要的结论与关键数值，然后用配对表呈现四类训练、causal 纯前向、text_image 定点诊断和第二阶段消融。每条核心判断都给可复核的相对文件路径、行标识或用例/seed/W/口径，以及分母和单位。结尾按证据给优化方向排序，说明结论的适用边界。直接使用本地文件完成，无需登录服务器或启动 NPU 任务；全部可运行配置的数据均已归档。
