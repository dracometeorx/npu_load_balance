# Ascend A5 任意 Mask Attention 核间负载均衡与编译器落地长期提案（提报总部决策版）

> **汇报对象**：总部技术规划与编译器架构评审团队  
> **硬件目标**：**Ascend A5（`Ascend950PR_9579` / `950DT`，`dav-3510` 架构）**，28 Cube / 56 Vector（1:2 分离）、128 MiB 双 Die L2（`0–13` / `14–27`）、248 KiB 可用 UB、378 TFLOPS BF16  
> **当前节奏**：已完成实机摸底（`flex_study`、`a5_lb_experiments`、`a5_static_lb` M1.1–M1.3）与 **Gate 0 双版本 IR 终审**；**已主动暂停对 `torch_npu._inductor` 的大规模侵入式改动（原 P0 暂缓）**，待总部对软件基线与跨团队分工拍板后启动落地。  
> **支撑证据库**：底层编译器洞察见 [`P2_COMPILER_INSIGHTS_AND_RFCS.md`](./P2_COMPILER_INSIGHTS_AND_RFCS.md)；Gate 0 硬件与 IR 铁证见 [`GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md`](./GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md)；技术路线详规见 [`COMPILER_LB_MASTER_PLAN.md`](./COMPILER_LB_MASTER_PLAN.md)。

---

## 一、1 页摘要（Executive Summary）

### 我们解决了什么战略疑惑？
随着大模型训练与长上下文推理广泛引入 **FlexAttention 任意动态 Mask**（Causal、SWA+Sink、Document Packing、Text+Image、3D Video），如何把“单类算子的手工调优经验”沉淀到编译器中，使任意 Mask 在 Ascend A5 上稳定跑出高 MFU，存在两条路线争论：**① 类 GPU 硬件原子动态任务窃取** vs **② 设备端零 D2H 确定性调度 + 模板升级**。

### 四条实机钉死的结论
1. **现状编译器路径存在“结构性断档”，已逐行定位至 BiShengIR IR 级根因**：`torch_npu 2.7.1.post11` Inductor 路径比满血 A5 算子慢 **6.85× – 25.84×**（`L=4K–16K`），Host CPU 装箱在新鲜 Mask（`K=1`）下因 `0.4–0.6 ms` D2H 同步反超输给 Round-Robin **`5%–22%`**；显式 split/reduce 与 `mask_in` 在 `128×128` 下稳定编译失败（UB **`312.75–512.5 KiB > 248 KiB`**、L0C **`384.0 KiB > 256 KiB`**）——诊断 dump 已证明主凶并非算法不能算，而是 **BiShengIR 三重放大效应**（`i64` 标量比较将 2D 张量拓宽至 128 KiB、`[hivm-bind-sub-block]` 失败回退令 AIV 压力翻倍、多顺序循环 L0C/Fixpipe 槽位未合并），**可通过 5 项靶向编译器 RFC（M3.1–M3.5）系统性根治**。
2. **动态任务窃取在当前 Triton 栈明确 `NO-GO`，但非 A5 硬件死结**：经 `triton-ascend 3.2.2` 与 `3.6.0.post2`（固定 CANN `9.1.0`）双版本 IR 穿刺，标量原子仍回退至有序 `sync_block_lock`（28 核串行或循环内死锁）且 CV-Mix 失步（且 `3.2.2` DLTI `ARCH` 元数据仍标着旧 `dav-c310`）。但**纠偏证明**：A5（`dav-3510`）硬件已配齐 **`3 KiB SSBuffer` + Mode 4 `PIPE_S` + `PIPE_S` 标量硬件原子**，问题 100% 属 `triton-ascend / AscendNPU-IR` 软件对接缺口（社区 Issue #1010 / MR #5280 / MR #5297 / PR #1865 已在修）。
3. **跨架构本质决定：A5 必须走「双范式编译器」，不能盲抄 NVIDIA GPU**：A5 仅有 **28 个 Cube 核组**、**1:2 分离式 CV** 与 **TDP 受限的双 Die L2**——① 对于**启动前 `BlockMask` 已知全部块权重的 Attention**，28 核全局调度表极小（`5.6–15.5 µs` 即可算完），**`torch_npu._inductor` 设备端双 Die 确定性规划（M2.1–M2.4）** 在零 GM 原子竞争、双 Die 亲和与热点 Stream-K 切分上结构性优于 GPU 式动态窃取；② 对于**运行前未知负载的场景（MoE 动态路由 / 核内早停 / 异构降频）**，再由 **`triton-ascend / AscendNPU-IR`（M3.1–M3.5）** 接通 `PIPE_S` 原子 + `SSBuffer` 动态调度。
4. **实机天花板与 Day-1 复现包已完备**：基于同套物理规律的手工/原型实机已做到 **`4K dkdv 86.76% MFU`（`CV=0.005`）**、双 Die L2 亲和在 `52K` 功耗墙下白捡 **`+72~+136 MHz` 持续核频（3 核提速 `11.8%`）**、设备端规划器耗时仅 **`5.6–15.5 µs`**（`fresh-schedule` 整步缩时 **`29%–63.7%`**）且 **ACL Graph 6/6 回放地址稳定**；5 项编译器 RFC 的 **Day-1 最小复现脚本与诊断产物**已全部整理至 [`P2_COMPILER_INSIGHTS_AND_RFCS.md` §四](./P2_COMPILER_INSIGHTS_AND_RFCS.md#四给底座编译器团队的-day-1-复现与验证矩阵)。

---

## 二、全链路实机证据链（为什么必须立项编译器双轨改造）

| 评估维度 | 现有编译器基线（`post8/post11` Inductor / 原生） | 已验证 A5 原型/手写标尺（实机健康卡 `@1650 MHz`） | 证据来源 |
| :--- | :--- | :--- | :--- |
| **端到端延迟（`L=4K / 16K, K=1`）** | Inductor `21.3–53.8 ms`（4K）/ `299.8–865.2 ms`（16K） | Mojo A5 基线 **`6.85× – 25.84×`** 更快；且 Host 装箱比 RR 慢 `5%–22%` | [`STUDY.md`](../../flex_study/STUDY.md#L56-L103) |
| **`128×128` UB 安全性** | `mask_in` 爆 **`448.6–512.5 KiB`**；`post11` split 爆 **`312.75 KiB`**（`> 248 KiB`） | `mask_out` 外提 + 单循环重构后 **100% 零 UB 溢出**，M1.2/M1.3 全通过 | [`old_failures.json`](../../torch_npu_post11/results/ub-retest/old_failures.json)、[`B12_ANALYSIS_HANDOFF.md`](../../flex_study/B12_ANALYSIS_HANDOFF.md#L10) |
| **设备端零 D2H 调度** | `Tasklist` 首次 D2H 提交 `236.7–863.0 µs`；Fwd/dQ 无均衡 | 设备端规划核 **`5.6–15.5 µs`**，提交 `33.6–47.4 µs`，`fresh-schedule` 提速 **`29%–63.7%`**，ACL Graph 6/6 回放通过 | [`a5_lb_experiments/REPORT.md`](../../a5_lb_experiments/REPORT.md#L45-L120) |
| **双 Die (`0–13`/`14–27`) L2 亲和** | 全局 RR / 乱序 LPT 跨 Die 搬运 | `4K dkdv` **`86.76% MFU`（`CV=0.005`）**；`16K/52K mte2 -3~10 pp`，功耗墙下核频 **`+72~+136 MHz`**，3 核快 **`-11.8%`** | [`m12_gqa_r2_report.md`](./m12_gqa_r2_report.md#L60-L87) |
| **循环结构与 CV 软流水** | 多段顺序循环导致 `SWA fwd` 固定亏 **`+28%~+59%`** | 收敛单循环后 `52K W2048 G16` Fwd MFU **`43.89% → 57.27%`（`+13.38 pp`）** | [`m13_swa_r2_report.md`](./m13_swa_r2_report.md#L34-L84) |
| **动态窃取硬件/编译器检查** | `3.2.2` Vector 重领 27/27、CV Mix 漏领 231/256；`3.6.0.post2` 仍回退 `sync_block_lock` / CV 失步 | A5 硬件已有 `SSBuffer` + Mode 4 `PIPE_S` + `PIPE_S` 标量原子；缺口在 `triton-ascend` / `AscendNPU-IR` | [`GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md`](./GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md) |

---

## 三、总体架构规划（双层解耦，各自解决各自的问题）

```mermaid
flowchart TD
    API["PyTorch 标准 flex_attention(Q,K,V, score_mod, block_mask)"] --> FX["Dynamo FX 子图捕获"]
    FX --> FastPath{"M2.4 编译期模式匹配<br/>Causal / SWA±Sink?"}
    FastPath -- 是 --> Static["静态快路径 (零 D2H / 零规划核)<br/>O(1) 双 Die 蛇形 + 压缩/带状模板"]
    FastPath -- 否 (任意 Mask) --> MaskOut["M2.1 mask_out 外提 & 按 _version 复用缓存<br/>(非平凡 score_mod UB 安全降档 64×64)"]
    MaskOut --> DevPlan["M2.2 零 D2H 设备端双 Die 通用规划器<br/>分段桶排 / Die 内前缀和 Stream-K + 选择性 Split-Q"]
    Static --> Tpl["M2.3 满血 A5 Inductor 模板 + ACL Graph<br/>片上 FP32 累加 · 128×64/128×128 分档 · 无分支写回"]
    DevPlan --> Tpl
    Tpl -. "长期底座演进 (Phase 2 RFC: M3.1–M3.5)<br/>并服务 MoE / 动态队列等全生态算子" .-> Base["triton-ascend + AscendNPU-IR<br/>跨循环 UB/CV 衔接 · 2D Strip-Mining · A5 PIPE_S 原子 & SSBuffer"]
```

### 为什么 Attention 主线选中「设备端确定性规划」，而非等动态窃取修好？

| 对比维度 | 修通后的 A5 动态窃取（`SSBuffer` + `PIPE_S` 原子） | 设备端零 D2H 双 Die 确定性规划（M2.2 + M2.4） |
| :--- | :--- | :--- |
| **双 Die L2 亲和** | 需改双游标才不破坏亲和 | **原生按 `H_kv`/块分区锁半区**（已实测核频 `+72..+136 MHz`） |
| **单瓦片极端热点** | 单个热点瓦片仍会拖垮末尾长尾，必须额外切片 | **原生支持 Die 内 Stream-K 前缀和 / Split-Q**，稳压至 `max/mean → 1.00x` |
| **GM 原子 & 屏障开销** | `PIPE_S` 原子绕过 DCache 直打 GM + `DSB_ALL` | **零 GM 原子竞争**，主核全程直读 L2 静态规划表 |
| **ACL Graph / 确定性** | 跨核竞争序非确定；CV 领号状态机复杂 | **全定长 Tensor 契约**，天然可捕获进 ACL Graph，BF16 逐位确定 |
| **最适合的业务归属** | **MoE 动态路由、早停、异构降频**（运行前未知权重） | **所有 Attention（运行前 `BlockMask` 100% 已知负载）** |

---

## 四、分阶段路线图与团队分工建议

| 阶段 | 责任域 | 核心交付 | 关键退出标准（Exit Criteria） |
| :--- | :--- | :--- | :--- |
| **Phase 0（当前收尾）** | 研究/验证组 | **P1**（3.6.0.post2 安全探针补跑 + 远端 IR 归档）& **P2**（本提案 + M3.1–M3.5 RFC 包） | 总部评审通过，锁定下阶段基线与接口责任人 |
| **Phase 1（M2.1–M2.4）** | `torch_npu._inductor` 团队 + 算法联调 | ① `mask_out` 外提与缓存复用（M2.1）；<br>② 零 D2H 双 Die 设备规划器（M2.2）；<br>③ 片上累加/单循环/短序列分档模板（M2.3）；<br>④ Causal/SWA±Sink 快路径（M2.4） | `L=512..52K` 全 6 类 Mask 零 UB 溢出、零 D2H；任意热点 `max/mean <= 1.25`；Causal 逼近手工 M1.2 R2（误差 `< 5%`） |
| **Phase 2（M3.1–M3.5）** | `triton-ascend` / `AscendNPU-IR` 底座团队 | 5 项共性 Pass RFC 逐项合入上游：跨循环 Fixpipe/CV（M3.1）、2D 广播 Strip-Mining（M3.2）、A5 `PIPE_S` 原子 + `SSBuffer`（M3.3）、Autotune/小块保护（M3.4）、`bind-sub-block` & `scf.if sync`（M3.5） | `score_mod` 复杂场景 `128×128` 不爆 UB；MoE/动态 Queue 28 核 CV Mix 零重零漏高并发通过 |
| **Phase 3（闭环验收）** | 联合验收 | `[设备规划 → 主核 → Reduce]` 整图 ACL Graph 捕获 + 5 维全矩阵（6 Mask × `512..52K` × `K=1/16`） | `L=1K` Host 占比从 `70%+` 降至 `< 20%`；所有性能样本通过 `@1650 MHz` 健康门禁与 FP32 参考精度检验 |

---

## 五、提请总部领导拍板的 4 项决策

1. **锁定开发与验收目标软件基线**：
   - Phase 1（`torch_npu._inductor` 改造）是基于 **`torch_npu 2.7.1.post11`（`triton-ascend 3.2.2`）** 补丁交付，还是直接瞄准 **`torch_npu 2.10.0.post7`（`triton-ascend 3.6.0.post2+`）** 主干分支落地？CANN 在当前周期内是否保持 `9.1.0` 冻结？
2. **明确 Phase 1 与 Phase 2 跨团队分工与接口边界**：
   - 请明确 `torch_npu._inductor` 侧（M2.1–M2.4）与 `triton-ascend / AscendNPU-IR` 底座侧（M3.1–M3.5）的认领团队及合入目标分支，确保 M2.2 采用纯无分支写回与固定循环模板，不与 M3.1/M3.3 耦合阻塞。
3. **批复 P0 启动时机与资源配额**：
   - 在 P1（Gate 0 安全冒烟补录）与本轮总部评审完成前，保持 **原 P0（`torch_npu._inductor` 源码改造）暂缓**；评审通过后再正式拉通 Inductor 仓库代码权限与多序列 A5 独占验证卡时。
4. **确认全栈统一验收口径**：
   - 以 **独立 CPU FP32 参考（`atol=rtol=0.005`）+ BF16 逐位一致 + 无 profiler 端到端墙钟（区分 `fresh K=1` 与 `ready K=16`）+ `1650 MHz` 核频审计 + `PipeUtilization / Occupancy`** 作为总部结项验收标准，拒绝仅靠局部微基准或忽略 D2H 开销的口径。
