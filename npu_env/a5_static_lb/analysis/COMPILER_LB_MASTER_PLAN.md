# Ascend A5 Attention 核间负载均衡：编译器落地项目级规划（Inductor + Triton-Ascend）

> **最终目标**：将针对 Ascend 950PR (A5) 实机验证有效的 Attention 核间负载均衡与片上流水优化，从手工算子原型沉淀至 **编译器层（`torch_npu._inductor` + `triton-ascend` / BiShengIR）**，实现对 **任意动态 Mask（FlexAttention）** 与结构化 Mask（Causal / SWA ± Sink）的统一、零 D2H、UB 安全、全长度高性能编译生成。  
> **硬件与环境红线**：`Ascend950PR_9579`（28 Cube / 56 Vector，双 Die L2 `0–13` / `14–27`，`L1=512 KiB / L0C=256 KiB / UB=248 KiB`，健康核频 `1650 MHz`）；**CANN `9.1.0` 保持不变**；单卡顺序执行（每次经 `run_npu.py --device auto` 预检）；`MAX_JOBS=4`、`TORCHINDUCTOR_COMPILE_THREADS=4`。
>
> **【2026-12-10 最新排期调整与全 Agent 分工】**
> 1. **原 P0（Phase 1 `torch_npu._inductor` M2.1–M2.4 源码落地）→ 主动延后**：**任何 Agent 暂不启动 Inductor 大规模代码改造**，待 P1+P2 完成并通过总部领导长期规划评审（锁定目标软件基线与跨团队分工）后再开机执行。
> 2. **P1（由其他 Agent 承接）→ Gate 0 实机收尾与证据归档**：待 `ascend-950pr` 出现健康且无进程的空卡（严禁 5 号卡），补跑 `venvs/triton-3.6.0.post2` CANN 9.1 冒烟 + **仅安全探针** `probe_gate0_atomics.py --phase run --probes cas_vec cas_simt`（严禁跑 `cas_mix` / `add_masked` / `xchg_lock`），拉回远端 `ir_compile_{322,360}.json` 及 `b64_dkdv_probe` 输出并统一推送远端。
> 3. **P2（已完成，由主控 Agent 交付）→ 底层编译器洞察与总部提案**：已输出 [`P2_COMPILER_INSIGHTS_AND_RFCS.md`](./P2_COMPILER_INSIGHTS_AND_RFCS.md)（A5 硬件纠偏 + M3.1–M3.5 RFC 包）与 [`HQ_LEADERSHIP_PROPOSAL.md`](./HQ_LEADERSHIP_PROPOSAL.md)（提报总部决策版）。

---

## 一、已由 A5 实机钉死的事实基线（项目立项依据）

在进入编译器设计前，前期原型与实机剖析已锁定以下 6 条硬件级铁律（数据均来自本项目 `flex_study`、`a5_lb_experiments`、`a5_static_lb`；注：M1.2/M1.3 Round-2 代码与实机报告及 `bench_b64_dkdv.py` 均已合入 `main`，仅 `b64_dkdv_probe` 原始结果文件尚未归档入库）：

1. **Host 侧 D2H + CPU 装箱在新鲜 Mask (`K=1`) 必然负优化**：`STUDY.md` 实测 `0.4–0.6 ms` 同步开销使带权重的 Mojo/Inductor tasklist 在 `L=4K K=1` 全 15 组配对中输给 Round-Robin `5%–22%`。**调度规划必须留在设备端，零 D2H。**
2. **A5 双 Die (`0–13` / `14–27`) L2 亲和收益巨大**：M1.2 Round-2 实测把 `H_kv` 均分给双 Die 后，`16K/52K` 三核 `aic_mte2` 统一压低 `3–10 pp`，在 TDP 功耗墙下持续核频提升 `+72 ~ +136 MHz`，叠加总周期降低使 `16K` 3 核快 `-7.6%`、`52K` 3 核快 `-11.8%`；`4K` `dkdv` 达 `86.8% MFU`、`Occupancy max/mean = 1.010, CV = 0.005`。
3. **248 KiB UB 硬墙决定 `128×128` 必须与 `mask_in` 解耦**：`128×128` 主核 Softmax/Bwd 底盘已逼近 UB 边界，inline 复杂 2D 广播 `mask_in` 会飙到 `384–512 KiB` 溢爆；外提为 `PARTIAL_MASK_PACKED`（`mask_out`，仅占 `16 KiB/块`）后 `128×128` 稳定不爆 UB，且 `52K` 下 `partial` 块仅占 `0.5%–1.1%`（`12–30 MiB`）。
4. **多段顺序循环在当前 BiShengIR/HIVM 下代价惨重**：Bwd 多段循环重复分配 Fixpipe UB 缓冲导致爆 UB；Fwd 拆 3–4 段循环打断 `inter_cache_num=2` CV 软流水（M1.3 `W=1024` 固定亏 `+28% ~ +52%`）。**在编译器修好跨循环 Fixpipe/CV 流水前，Bwd 必须单循环，Fwd 仅在长序列 `full` 占压倒性比例时才拆 2 段。**
5. **短序列 `dK/dV` 最优 Tile 分界清晰，盲开 `64×64` 全 `multibuffer` 反而暴跌**：`b64_dkdv_probe` 实测证明：
   - `NK_128 × H_kv <= 32`（核不够分，如 `4KV` 的 `L=512/1024`）→ **`128×64`（`multibuffer=True, no-l0c, intra=1`）** 最优（`L=512` `-29.2%`、`L=1024` `-4.0%`，以零 Reduce 核反超 `128×128 + Split-Q`）；
   - `NK_128 × H_kv > 32` → **`128×128`（`multibuffer=True, no-l0c, intra=1`）** 绝对领先（`2K` 快 `26%`、`4K` 快 `37%`）；
   - `64×64` 强开全 `multibuffer`（`L0C="no-limit" + inter=2, intra=3`）虽不爆 UB，但因小块同步气泡爆炸，实机反而慢 **`35%–50%`**。
6. **短序列端到端 70%+ 被 Host 发射开销主导**：`L=1024` 纯核仅 `~90–100 µs`、整步墙钟 `320–417 µs`；因此编译器输出的规划表与归约缓冲必须采用**定长静态 Shape**，才能完整捕获进 **ACL Graph**。

---

## 二、Gate 0（前置必过门禁）：动态任务窃取（Dynamic Work-Stealing）终审实机穿刺

> **当前状态（2026-12-14 Gate 0 + Layer 1–3 底层 IR 穿刺全闭环）**：
> - **现状不改编译器（Gate 0）**：`triton-ascend 3.2.2` / `3.6.0(.post2)` 下原生原子仍为 **`NO-GO`**（软件 `sync_block_lock` 串行/死锁）；
> - **底层 IR 穿刺终极突破（Layer 1–3）**：已在健康 A5 卡（`NPU 3, Health=OK`）上证实 **纯 SIMD CV-Mix 模式可直接发射 A5 `PIPE_S` 标量硬件原子 `llvm.hivm.atom.ADD.G.s32` + 3 KB 片上 `SSBuffer (!llvm.ptr<11>)` + Mode 4 `PIPE_S` 广播**，**零 SIMT、0 B UB 税、完整保住 `248 KiB` UB**，满血 **`128×128, D=128, L=4096`** Attention Fwd 实测 `causal` 打平 M1.2（`565.77 vs 565.34 µs`）、`doc_skew` `-4.1%`、`flex_burst` 反超 **`2.17×`**（`274.09 vs 595.51 µs`）；
> - **最终分工**：静态已知 Mask 走静态双 Die 降序蛇形；任意动态 Mask 走 **`AutoBlockify` Per-Die 双游标动态任务窃取**（前提：修通 M3.3 原子与 `SSBuffer` 广播 Pass）；单瓦片热点列（低并发 2–4 核）并行对比独立规约核、核内自旋锁与 FP32 硬件原子加。完整证据见 **[`GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md`](./GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md)**。
>
> **目标**：在正式锁定编译器架构前，对“类 NVIDIA FA3 / Blackwell CLC 的片内动态原子任务窃取”做**穷尽式实机穿刺**——不仅覆盖 `triton-ascend 3.2.2`，更覆盖兼容 CANN 9.1.0 的最新版本 **`triton-ascend 3.6.0.post2`**（源码审计显示其 `AtomicCASConverter` 已升级为 `hfusion::AtomicCasOp` 且支持 Ascend 950 SIMT `__builtin_indirect_atomic`），给出**无争议的 GO / NO-GO 终审结论**。

### 2.1 为什么要补这一轮穿刺（Stage 0 尚未覆盖的盲区）

| 维度 | Stage 0 已验证 | **Gate 0 必须补齐的穿刺盲区** |
| :--- | :--- | :--- |
| **软件版本** | 仅 `triton-ascend 3.2.2` | 独立 venv 验证 **`triton-ascend 3.2.2.post2`**（`torch_npu 2.7.1.post11`）与 **`triton-ascend 3.6.0.post2`**（`torch_npu 2.10.0.post7`），**CANN 严格保持 `9.1.0`** |
| **原子原语** | 仅无 mask 标量 `tl.atomic_add` | 补测：① **`tl.atomic_cas` 自旋模拟 fetch-add**；② **`tl.atomic_xchg` 自旋锁**；③ **带连续非恒定 mask 的 `tl.atomic_add`**（触发 `main` 中 `needsReturnValueLock` 路径）；④ **Ascend 950 `unstructured_in_simt` 模式**（`__builtin_indirect_atomic`） |
| **循环与死锁** | `while` 循环内调用 `atomic_add`（结果错但未死锁） | **IR 先行静态防死锁门禁**：凡动态不等迭代次数的 `while` 循环原子探针，必须先静态导出 `.ttadapter` / `.llir` 检查；若下沉为有序 `hivm.hir.sync_block_lock`（token-ring），**直接判 NO-GO 且严禁上真机实测**（宿主机 kill 可能无法释放卡死 AICore，且 `AGENTS.md` 严禁 reset 卡）；仅确认无序硬件原子下沉后，才在看门狗超时保护下严测 **`atomic_cas` / `atomic_xchg`** 零死锁 |
| **CV Mix 核组语义** | 1 AIC + 2 AIV 下 `atomic_add` 256 漏领 231 | 测试 **单 AIV 领号 → 片上/GM 槽位广播给同核组 AIC + 另一 AIV** 模式能否规避 1:2 核组重复领号与号序错位 |
| **双 Die 与 Chunk 摊销** | 仅单全局游标 `chunk=1/2/4` | 测试 **双 Die 双游标（`Cursor[0]` 给 `0–13`、`Cursor[1]` 给 `14–27`）** × `chunk ∈ {1, 2, 4, 8}` 的竞争时延 |
| **端到端性能门槛** | 校验全败无有效时延 | 若某原语通过正确性，必须在 **`L=1K/4K` `window_sink` & `text_image` 原型**上与 **双 Die C2 设备规划器**同卡对拼 `PipeUtilization`、`Occupancy` 和 `mte2` |

### 2.2 Gate 0 穿刺实验清单（6 步顺序执行）

- **P0.1 — 3.2.2 现有栈基线补齐**（零装包成本，1 小时内完成）：
  - 在 `probe_atomics_a5.py` 增加 `atomic_cas` 自旋 fetch-add、`atomic_xchg` 锁、以及 `atomic_add` 带连续 mask 三个探针；
  - 抓取 `.ttadapter` / `.llir` 确认 `3.2.2` 下 `atomic_cas` 是否如源码所示退化为非原子 `memref.copy + linalg.generic`，补齐 3.2.2 完整证据链。
- **P0.2 — 独立隔离 venv 搭建 `triton-ascend 3.6.0.post2`**（CANN `9.1.0` 不动，严格与现有 `npu_env/torch_npu_post11` 隔离）：
  - 建 `/home/b84361761/npu_load_balance/venvs/triton-3.6.0.post2`（无 `--system-site-packages`），安装 `torch==2.10.0 + torch_npu==2.10.0.post7 + triton-ascend==3.6.0.post2`，严守 `AGENTS.md` 不改动系统 CANN `9.1.0` 与现有 `torch_npu_post11` 环境；
  - 跑冒烟测试确认 `3.6.0.post2` 与固定 CANN `9.1.0` 运行时兼容（若不兼容直接记录并判该版本不可用）。
- **P0.3 — `3.6.0.post2` 标量原子 & `while` 循环穿刺（28 核 Vector + CV Mix）**：
  - **IR 先行防死锁门禁**：先仅执行编译阶段导出 `.ttadapter` / `.llir` 检查，确认未退化为非原子 `memref.copy + linalg.generic`，也未下沉为跨核顺序 `hivm.hir.sync_block_lock`（token-ring，一旦发现直接 NO-GO、不上卡执行，规避 AICore 挂死风险）；仅在确认下沉为无锁硬件原子（`hivm.hir.atomic_cas` / `__builtin_indirect_atomic`）后，才跑完 `atomic_add`（无 mask / 带连续 mask）、`atomic_cas` 自旋 fetch-add、`atomic_xchg` 自旋锁、以及 `compile_mode="unstructured_in_simt"` 变体；
  - 验证 500 轮 × 256/1024 任务 **0 重领、0 漏领、0 死锁、矩阵乘结果逐位一致**。
- **P0.4 — CV Mix（1 AIC : 2 AIV）核组领号一致性穿刺**：
  - 验证在真实 `tl.dot` + Softmax/Vector 混合核中，28 个核组动态领号时 AIC 与两个 AIV 是否严格执行同一 `tid`（通过给每个 `tid` 注入唯一特征值校验 `C[tid]` 逐元素正确）。
- **P0.5 — 双 Die 游标队列微基准（延迟与竞争天花板）**：
  - 仅在 P0.3 & P0.4 全部通过时执行：测单游标 vs **双 Die 双游标** × `chunk ∈ {1, 2, 4, 8}` 在 28 核高并发下的每次领号延迟（µs）与自旋重试次数分布。
- **P0.6 — 真实 Attention 对比原型（双 Die 动态窃取 vs 双 Die 静态/C2）**：
  - 仅在 P0.5 延迟 `< 2 µs` 时执行：在 `L=1K/4K` `window_sink` 与 `text_image` 上对比动态窃取核 vs 升级版 C2 设备规划核的纯核耗时、L2/MTE2 压力、`Occupancy CV` 与梯度确定性。

### 2.3 Gate 0 终审 GO / NO-GO 决策矩阵

| 穿刺结果 | 终审判定 | 对后续编译器 Plan 的直接影响 |
| :--- | :---: | :--- |
| **场景 A**：`3.6.0.post2` 下 `atomic_add` / `atomic_cas` 在 `while` 循环内仍竞态、死锁、不支持 CV Mix 或 CANN 9.1 不兼容 | **彻底 NO-GO（硬件/编译器不可行）** | 正式归档《A5 动态任务窃取不可行性技术报告》（含 `.ttadapter` 证据），向 `triton-ascend` 提交 **M3.3 需求单**；编译器主线 100% 锁定 **Phase 1 设备端确定性规划（C2）+ 静态快路径** |
| **场景 B**：功能全通，但单次领号 `> 2 µs` 或在真实 Attention 原型上因破坏 `inter_cache_num` 软流水 / 反向非确定性导致端到端不如 C2 | **经济性 NO-GO（功能可行但性价比落败）** | 同样以 C2 作为默认编译器调度器；仅保留原子探针作为未来硬件（如 A5 后续代际带硬件 CLC）回归用例 |
| **场景 C**：功能全通 + 28 核 CV Mix 稳定 + 双 Die 领号 `< 2 µs` + 在不规则动态稀疏 Mask 上显著胜出 C2 | **条件 GO（仅用于 Fwd 与不要求逐位确定性的超稀疏动态 Mask）** | 在 Phase 1 M2.2 中新增 **双 Die 动态窃取模板分支**，与设备端 C2（保反向确定性）并存 |

---

## 三、Phase 1：`torch_npu._inductor` 编译器落地（核心交付主线）

基于仓库 `npu_env/torch_npu_post11/results/` 已捕获的 `torch_npu._inductor` FlexAttention 源码（`source_flex_attention.py`、`source_flex_attention_tasklist.py`、`source_flexattention_template.py`），拆为 **4 个可独立验收的编译器子里程碑**：

### M2.1 — `mask_out` 生命周期提升与 UB 安全降级策略（根治 `mask_in` 爆 UB）
- **改造位置**：`torch_npu/_inductor/kernel/flex_attention.py`（对应已捕获源码中的 `_build_runtime_compact_sparse_mask_offsets`、`_build_runtime_compact_sparse_mask_mapping`、`patch_flex_attention`）
- **核心改动**：
  1. **默认 `mask_out` 外提**：只要 `score_mod` 为恒等（`_is_score_mod_identity_graph == True`），强制由独立纯 AIV 核预计算 `PARTIAL_MASK_PACKED`（仅存 `partial` 块，`16 KiB/块`），主核彻底免除 `mask_in` 2D 广播 UB 溢出；
  2. **跨层与前反向复用缓存**：将 `compact_mask`、`partial_mask_packed` 及映射表挂载到 `BlockMask` 对象并按 `_version` 失效（类似 M1.1 缓存机制），消除 `B12_RESEARCH_ANALYSIS.md` 实测每次前/反向重复执行 `~51 µs` 的 `mask_compact` 冗余核；
  3. **复杂 `score_mod` 兜底降档**：当必须 inline 非平凡 `score_mod` 时，编译器基于 IR 活跃张量估算 UB 峰值，若 `128×128` 超 248 KiB 则自动退回 `64×64`（确保编译 100% 成功）。
- **验收标准**：`L=1K/4K/16K/52K` 全 6 类 Mask `128×128` 零 UB 溢出；`text_image ready` 辅助核耗时下降 `>= 50%`。

### M2.2 — 设备端双 Die 通用规划器（升级版 C2，替换 Host CPU `tasklist`）
- **改造位置**：`torch_npu/_inductor/kernel/flex_attention_tasklist.py`（对应已捕获源码中的 `compute_dkdv_sparse_weights`、`build_dkdv_task_list`、`bin_pack_dkdv_hkv_continuous`）
- **核心改动**：
  1. **零 D2H 设备端规划核**：彻底删除 `weights.detach().to("cpu")`，改为在 Inductor 图中发射 1 个轻量 AIV 规划核（输入 `q_num_blks / full_q_num_blks / kv_num_blks / full_kv_num_blks`，输出定长 `Items / Offsets / Hot` Tensor）；
  2. **$O(NB)$ 分段桶排序 / Die 内前缀和 Stream-K 切分**：将 `a5_lb_experiments/device_plan.py` 升级为固定 32/64 权重桶计数（采用对数/分段分桶映射，避免 `L=52K` 时 `w ∈ [64, 407]` 全部堆积到最高桶），并保留 **Die 内前缀和 Stream-K 均分切分**作为首选通用兜底方案（每 Die 至多 13 条切缝、无阈值特判即可将任意扭曲负载压至 `max/mean → 1.00x`），全程仅占 `< 16 KiB` UB、规划核耗时压在 `5–20 µs`；
  3. **内置双 Die (`0–13` / `14–27`) L2 亲和分区**：当 `H_kv >= 2` 且为偶数时，规划核将 `hkv ∈ [0, H_kv/2)` 严格分配到 Die 0（14 核）、后半分配到 Die 1（14 核）；当 **`H_kv == 1`（MQA）或 `H_kv` 为奇数**时，对单/余头按 `kv_blk` 前后半切分落入 Die 0 / Die 1，在各 Die 内独立做降序蛇形/LPT 或 Stream-K 切分，把 M1.2 Round-2 的 `mte2` 与核频红利泛化到**任意 Mask 与任意 `H_kv`**；
  4. **选择性热点 Split-Q + A5 写回安全约束**：放开现行 `batch_size == 1` 和 `tail_cores == 0` 限制；仅对热点列（`w > 1.25 * mean` 且 `w >= 4`，或 Stream-K 跨核切缝）切分并输出定长 `REDUCE_N=32` 归约。**写回安全铁律**：严禁在单 `dkdv` kernel 尾部对 FP32 partial workspace 与 BF16 `DK/DV` 使用运行时 `if is_hot:` 分支切换（M1.2 已实锤会触发 BiShengIR CV `sync_block_set` 错位与 CSE 原地 bufferization 竞态），必须对统一 FP32 输出用**无分支指针选择（`tl.where`，零 `scf.if`）**或**编译期 `tl.constexpr` 直线写回路径**；
  5. **全定长 Tensor 契约**：所有规划输出与局部归约槽采用固定上限容量，天然兼容 ACL Graph 与 `torch.compile(fullgraph=True)`。
- **验收标准**：`K=1` 新鲜 Mask 下彻底消灭 Round-Robin 反超倒挂；规划核耗时 `<= 20 µs`（`1K–52K`）；任意热点 Mask（`window_sink / text_image / video_stair`）28 核 `max/mean <= 1.25`。

### M2.3 — Inductor FlexAttention 模板升级与短序列 Cost Model
- **改造位置**：`torch_npu/_inductor/kernel/flexattention_template.py` 及 `flex_attention.py` 选型逻辑
- **核心改动**：
  1. **`dK/dV` 全面切为片上 FP32 累加 + 单循环 + `multibuffer=True`**（取代原 HBM Read-Modify-Write 与多段循环）；
  2. **Fwd 循环策略守卫**：短/中等活跃块数（如每行 `<= 32` 块或局部窗口）强制生成**连续单循环**保 `inter_cache_num=2` 软流水；仅在 `full` 块占比 `>= 85%` 且每行平均块数 `> 32` 时才切 2 段（`full` + `partial`），绝不生成 3–4 段循环；
  3. **短序列 Tile 分档启发式 + 修正 Autotune Key**：
     - 当 `NK_128 × H_kv <= 32`（`dK/dV` 核不够分）自动优先选 **`128×64`（`multibuffer=True, no-l0c, intra=1`）**，免掉 Split-Q 额外规约核；
     - 当 `NK_128 × H_kv > 32` 锁定 **`128×128`（`multibuffer=True, no-l0c, intra=1`）**；
     - 禁止 `64×64` 组合 `L0C="no-limit" + inter_cache_num=2`；
     - 为所有 Attention 模板的 Autotune Key 增加 `SEQ_BUCKET`（如 `<=512 / <=1024 / <=4096 / >4096`），杜绝跨长度误复用配置。
- **验收标准**：`L=512/1024/4096/16384/52000` 全长度相比原 Inductor `post11` 提速显著，并在 Causal 上逼近手工 M1.2 Round-2 黄金基线（误差 `< 5%`）。

### M2.4 — 结构化 Mask 模式识别快路径（零规划核特化）
- **改造位置**：`torch_npu/_inductor/kernel/flex_attention.py`（`mask_mod` FX Graph 模式匹配）
- **核心改动**：
  - 在编译期分析 `mask_mod` FX 子图：
    - 识别纯 **Causal (`q_idx >= kv_idx`)** → 自动走 **48 KiB 带状表 + $O(1)$ 双 Die 降序蛇形**（零 `mask_compact`、零设备规划核）；
    - 识别 **SWA ± Sink（`q_idx >= kv_idx & ((q_idx - kv_idx <= W) | (kv_idx < G))`）** → 自动走 **压缩常量模板（32 槽 LRU）+ 单循环 Fwd + $O(1)$ 双 Die 蛇形**（`G > 0` 结合解析 Split-Q 或 S1 窄列快路径）；
    - 其余任意复杂/动态 Mask → 无缝回落至 **M2.1 `mask_out` + M2.2 双 Die 设备端 C2 规划器**。
- **验收标准**：用户写标准 `torch.nn.attention.flex_attention` 接口即可自动命中快路径，Causal 性能追平手工 M1.2 Round-2（`4K dkdv >= 86% MFU`，`52K` 反超 M1.1 `>= 10%`）。

---

## 四、Phase 2：`triton-ascend` / BiShengIR 底层编译器演进需求（M3.1–M3.5）

把手工原型阶段踩出的底层编译器根因沉淀为 5 项精准 RFC / 补丁（每项均附本仓库实机最小复现脚本与 `.ttadapter` IR 证据）：

| 编号 | 模块 | 编译器痛点（已复现） | 目标改造方案 |
| :--- | :--- | :--- | :--- |
| **M3.1** | BiShengIR / HIVM 内存与流水 Pass | 多个顺序 `for` 循环累加同一 `acc / dq / dk / dv` 时，HIVM 重复分配 Fixpipe UB 缓冲导致 248 KiB 溢爆，并在循环边界排空 `inter_cache_num=2` CV 软流水（实测 M1.3 `W=1024` 亏 `+28%~+52%`） | 实现**跨顺序循环的 L0C/Fixpipe 累加器生命周期合并**与 **相邻循环间 CV 软流水衔接**，使 `full` + `partial` 拆分不再付出断流和 UB 翻倍代价 |
| **M3.2** | `TritonToLinalg` / UB 优化 Pass | `mask_in` 中 2D `int32` 广播（如 `(q_offs[:,None] >= k_offs[None,:]) & (doc_q[:,None] == doc_k[None,:])`）在 `128×128` 下物化多张 64 KiB UB 缓冲触发 512 KiB UB 溢出 | 在 UB 分配前对 1D 广播比较表达式做 **子块分条求值（Strip-Mining）+ bool 紧缩融合**，将掩码求值峰值 UB 压至 `<= 32 KiB` |
| **M3.3** | `LoadStoreConverter.cpp` + `HIVMToLLVM` + `SplitMixKernel` + `AutoBlockify` | 标量 `atomic_add`/`atomic_cas` 退化为软件 `sync_block_lock` 28 核串行或死锁；CV-Mix `SplitMixKernel` 缺 AIV→AIC 控制标量传递；`DelayedCrossCoreGSS` 在 `scf.while + dynamic_cv_pipeline` 下把后置 `WAIT.INTRA.BLOCKI` 错插进 AIC `^bb0` 致 AB-BA 死锁（Layer 1–3 已全量实证） | 在 A5 (`dav-c310`) 纯 SIMD `PIPE_S` 直接发射 `llvm.hivm.atom.ADD.G.s32`（0 B UB 税，保住完整 `248 KiB` UB）；在 `SplitMixKernel` 补齐 Leader AIV0 → 3 KB `SSBuffer (!llvm.ptr<11>)` + Mode 4 `PIPE_S` 三核广播；修复 `DelayedCrossCoreGSS` `while` 死锁；在 `AutoBlockify` 落地 **Per-Die 双游标动态任务窃取**模式 |
| **M3.4** | `triton-ascend` Autotune / Heuristic | 缺乏长度敏感默认 key，且对 `64×64` 小块开启 `L0C="no-limit" + inter_cache_num=2` 时同步气泡暴涨（实测慢 `35%–50%`） | 在编译器自动多缓冲策略中引入**块计算量阈值保护**（小 Tile 禁用跨核 Workspace 多缓冲），防止负优化 |
| **M3.5** | BiShengIR `hivm-bind-sub-block` 与 CV `sync_block` Pass | M1.2/M1.3 已实锤两类 Pass 缺陷：① 运行时偏移的 `tl.make_block_ptr(..., boundary_check=(0,1))` 触发 `hivm-bind-sub-block revert`（482.5 KiB UB 溢爆）；② 尾写回处 `scf.if` 触发 `sync_block_set` 错位 + CSE 原地 bufferization 竞态，以及双通道融合 kernel `flag >= 8` 异常 | 补齐动态偏移块指针的 sub-block 切分支持；在 CV 分离 Pass 中修正跨 `scf.if` 边界的 `sync_block_set/wait` 作用域与 CSE 别名检查 |

---

## 五、Phase 3：端到端静态图（ACL Graph）与全矩阵统一验收

1. **ACL Graph 闭环**：将 `[M2.2 设备端规划核 → M2.3 主核 → 条件 Reduce 核]` 整段静态图捕获，验证在 `window_sink → window → text_image` 动态切换 Mask 权重原地更新时零重编、地址稳定，把 `L=1024` 的 Host 空档从 `70%+` 压至 `< 20%`。
2. **统一 5 维验收矩阵**（覆盖 `L ∈ {512, 1024, 4096, 16384, 52000}` × `6` 类 Mask：`causal`, `window`, `window_sink`, `text_image`, `video_stair`, `block_sparse` × `K=1 fresh` & `K=16 reuse`）：
   - **正确性与确定性**：CPU FP32 参考 `violations = 0`（`atol=rtol=0.005`），重复运行 BF16 逐位一致；
   - **端到端墙钟**：关闭 Profiler 同步整步墙钟，对比 `mojo_opset` 原生与 `torch_npu 2.7.1.post11` 基线；
   - **设备算力效率**：`PipeUtilization` 单核耗时、`aic_mac / aic_fixpipe / aic_mte2 / aiv_vec` 与有效 MFU；
   - **28 核均衡度**：`msprof Occupancy` 实测 `max/mean`、`CV`、`active/28`；
   - **核频与功耗审计**：严格 `1650 MHz` 门禁（长序列同时汇报 `cyc1650` 与真实功耗墙下持续核频 `impMHz`）。

---

## 六、执行排期与推进顺序

```text
[Gate 0 IR 终审已完成 (NO-GO 场景 A)]
    ├── [P1 (其他 Agent): 安全探针实机确认 + 远端 IR/b64 证据归档]
    └── [P2 (已完成): A5 底层洞察/M3.1–M3.5 RFC + HQ_LEADERSHIP_PROPOSAL.md]
            │
            ▼ (总部领导评审拍板：锁定软件基线 + 跨团队分工)
    ┌── [P0 延后启动 — Phase 1: torch_npu._inductor (M2.1 → M2.2 → M2.3 → M2.4)] ──▶ [Phase 3: ACL Graph 全矩阵验收]
    └── [Phase 2: triton-ascend / AscendNPU-IR RFC (M3.1–M3.5, 底座团队并行)]
```

**当前进度（2026-12-14）**：
- **Gate 0 + Layer 1–3 底层 IR 穿刺全闭环（原 P1 已完成）**：已在健康 A5 卡完成 `3.2.2`/`3.6.0.post2` 安全探针复验与 Layer 1–3 穿刺，证实纯 SIMD `PIPE_S` 标量原子（`llvm.hivm.atom.ADD.G.s32`）+ 3 KB `SSBuffer` Mode 4 可零 UB 税跑通满血 `128×128` Attention Fwd（详见 [`GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md`](./GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md)）。
- **P2 已交付**：[`P2_COMPILER_INSIGHTS_AND_RFCS.md`](./P2_COMPILER_INSIGHTS_AND_RFCS.md) 与 [`HQ_LEADERSHIP_PROPOSAL.md`](./HQ_LEADERSHIP_PROPOSAL.md) 已同步全仓，供汇报与底层团队对接。
- **当前立即可推主线**：单开分支 **`fix-compiler-atomic-claim`** 推进编译器层修复标量原子取号（`AutoBlockify` Per-Die 双游标动态窃取 + `SplitMixKernel` `SSBuffer` 广播 + `DelayedCrossCoreGSS` `while` 死锁修复）；Inductor Phase 1（M2.1–M2.4）按评审节奏协同推进。
