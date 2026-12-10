# Ascend A5 Gate 0 原子锁穿刺与 1 AIC : 2 AIV 核间同步架构核查（跨 Agent 同步文档）

> **文档定位**：跨 Agent / 跨会话权威事实同步基线（Single Source of Truth）。任何接入本项目的 Agent 请先读本文与 [`COMPILER_LB_MASTER_PLAN.md`](./COMPILER_LB_MASTER_PLAN.md)，避免重复踩坑或基于旧架构惯性做出误判。  
> **最后更新**：2026-12-10  
> **硬件与范围红线**：**仅面向 Ascend A5（`Ascend950PR` / `950DT`，架构版本 `dav-3510` / `__NPU_ARCH__=3510`），严禁引入 Atlas A2/A3（`2201`）假设或兼容负担**；远端 `ascend-950pr` 容器内 **CANN `9.1.0` 保持不动**；5 号卡永久排除（`NPU_PREFLIGHT_RETRY_AFTER='{"5": 9999999999}'`）。

---

## 一、TL;DR（跨 Agent 30 秒同步结论）

1. **Gate 0 现状裁决（即插即用）— `NO-GO`**：
   - 在 **`triton-ascend 3.2.2`** 和最新 **`triton-ascend 3.6.0.post2`**（均在 CANN `9.1.0` 上测试）的默认 SIMD / CV-Mix 管线下，**利用 Triton 原子原语实现 28 核 Attention 动态任务窃取为明确 `NO-GO`**。
   - 根因：编译器未发射无锁硬件原子，而是回退到软件 `hivm.hir.sync_block_lock`（导致 28 核串行排队或循环内死锁），且 CV-Mix 核在 `3.2.2` 直接崩溃、在 `3.6.0.post2` 出现 AIC 读未初始化 `cbuf` 失步；`--pure-simt` 虽能编出硬件 `llvm.hivm.atom.*.G.s32`，但会把 `tl.dot` 降级为标量 `fmuladd`，无法使用 Cube。
2. **A5 硬件与编译器可修复性（重要纠偏）— `可修复，非硬件死结`**：
   - **不要把旧架构 NPU220（A2/A3）CV 通信必须走 GM 的限制套在 A5 上！**
   - Ascend A5（`dav-3510`）硬件已经配齐动态窃取所需全部原语：**3 KB 片上 `SSBuffer`（`__ssbuf__`）** + **Mode 4 `PIPE_S` 单流水线核间同步** + **`PIPE_S` 标量硬件原子（`asc_atomic_add/cas/exch`）** + **SIMD/SIMT/Cube 混编**。
   - Gate 0 遇到的全部缺陷 100% 属于开源的 **`triton-ascend` + `AscendNPU-IR (BiShengIR)`** 尚未对接到位的编译器工程缺口（上游社区已在 `AscendNPU-IR` Issue #1010 / MR #5280 / MR #5297 与 `triton-ascend` PR #1865 中持续施工）。
3. **项目落地方向最终锁定（触发 Master Plan 分支 A）**：
   - **主线（Attention 负载均衡落地 `torch_npu._inductor`）**：**100% 锁定零 D2H 设备侧双 Die 确定性规划器（M2.2）+ 结构化 Mask $O(1)$ 快路径（M2.4）+ `mask_out` UB 解耦缓存（M2.1）**。即便未来把编译器修通，对“启动前 `BlockMask` 已 100% 已知负载分布”的 Attention 而言，设备侧确定性规划仍同时具备双 Die 亲和、解决单热点瓦片（Split-Q / Stream-K）与零 GM 原子竞争优势。
   - **支线（底层编译器演进 M3.3）**：将本文 IR 铁证整理为高质量 Issue / RFC 推给 `triton-ascend` / `AscendNPU-IR`，推动补齐 A5 `PIPE_S` 标量硬件原子与 `SplitMixKernel` 经 `SSBuffer` 广播控制标量，作为生态/底座长期输入，不阻塞主线交付。

---

## 二、Gate 0 双版本 IR 穿刺铁证（`3.2.2` vs `3.6.0.post2`）

### 2.1 实验资产与隔离环境位置
- **探针脚本**：
  - 本地 worktree：`npu_env/a5_lb_experiments/probe_gate0_atomics.py`
  - 远端容器：`/home/b84361761/npu_load_balance/npu_env/a5_gate0_atomics/probe_gate0_atomics.py`
- **CPU-only IR 编译与静态分析报告（远端）**：
  - `3.2.2`：`/home/b84361761/npu_load_balance/npu_env/a5_gate0_atomics/ir_compile_322.json`
  - `3.6.0.post2`：`/home/b84361761/npu_load_balance/npu_env/a5_gate0_atomics/ir_compile_360.json`
- **已建好的 `3.6.0.post2` 隔离虚拟环境（远端，不动 CANN `9.1.0` 和 `torch_npu_post11`）**：
  - 路径：`/home/b84361761/npu_load_balance/venvs/triton-3.6.0.post2`
  - 版本：`torch==2.10.0+cpu`、`torch_npu==2.10.0.post7`、`triton-ascend==3.6.0.post2`
  - 包源与安装避坑备忘：
    - 华为云镜像 PEP 503 根路径为 `https://mirrors.huaweicloud.com/ascend/repos/pypi`（不是 `/simple/`）；
    - `torch_npu==2.10.0.post7` 必须配 `torch==2.10.0+cpu`（`https://download.pytorch.org/whl/cpu`）；
    - `triton-ascend==3.6.0.post2` 依赖上游 `triton==3.6.0` 且两者都会写 `triton/_C/libtriton.so`，需执行 `--force-reinstall --no-deps triton-ascend==3.6.0.post2` 以保证 `triton._C.libtriton.ascend` 正常解析。

### 2.2 双版本编译与 IR 下沉对比表

| 探针 | `triton-ascend 3.2.2`（SIMD / CV-Mix） | `triton-ascend 3.6.0.post2`（SIMD / CV-Mix） | 28 核上机安全结论 |
| :--- | :--- | :--- | :--- |
| **`cas_vec`** (`while` + `tl.atomic_cas`) | `.ttadapter`: `memref.copy + linalg.generic {GenericAtomicRMW="cas", Software}`；`kernel.npuir.mlir` 将有序 `hivm.hir.sync_block_lock`（L47）/ `unlock`（L167）**外提到整个 `scf.while` 外部**（`lock_num=8`, `aiv`），循环内降为非原子 load/store | 仍未走 `hfusion::AtomicCasOp`，依旧是 `memref.copy + linalg.generic` + **外层有序 `sync_block_lock`（L53–L189）包裹整个 `scf.while`** | **28 核完全串行排队**（安全可做实机串行耗时确认，但无并行窃取价值） |
| **`cas_mix`** (`atomic_cas` + `tl.dot` CV 混合核) | **COMPILE_FAIL**：`bishengir-compile-a5` 在 `SyncSolverIRTranslator.cpp:436` 断言崩溃（`coreType.value() != hivm::TCoreType::CUBE_OR_VECTOR`） | 编译通过（`mix_mode="mix"`），但 **AIC/AIV 严重失步**：`mix_aiv` 持有外层 `sync_block_lock`（L383–532），而 `mix_aic` 在循环读未初始化 `cbuf` `%2[%c0]`（L295），拿不到 AIV 的 CAS 结果 | **严禁 28 核实机运行**（挂死/算错高危） |
| **`xchg_lock`** (`tl.atomic_xchg` 自旋锁) | `.ttadapter`: `hfusion.atomic_xchg`；后端将有序 `sync_block_lock/unlock`（L268–373）外提到 `scf.while` 外部（28 核串行） | **破坏原子互斥**：`hivm.hir.load`（L652）被排到 `sync_block_lock {unordered}`（L655）**之前**，且把无序锁插进了 `scf.while` 和 `scf.if`（L691）内 | **严禁作为可用方案 / NO-GO**（语义错误 + 锁入循环） |
| **`add_masked`** (`tl.atomic_add(mask=...)`) | `.ttir` 有 `tt.splat (%limit > 0)`，但 **`.ttadapter` 静默丢弃 mask** 变成无掩码 `hivm.hir.store atomic=<add>` + `sync_block_lock`（`lock_num=16`） | 触发 `needsReturnValueLock`，直接在 **`scf.while` 内部插入有序 `hivm.hir.sync_block_lock`（L53，铁定死锁）**，且 `bishengir-compile` 以 `LLVM ERROR: srcMemRefType is NULL` 崩溃 | **严禁 28 核实机运行**（死锁 IR + 编译崩溃） |
| **`cas_simt`** (`compile_mode="unstructured_in_simt"`) | 与 `cas_vec` 完全等价（外层锁串行） | 规范化为 `simd_simt_template`，与 `cas_vec` 完全等价（外层锁串行） | 同 `cas_vec` |
| **额外：`compile_mode="simt_only"`**（`3.6.0.post2`） | — | 绕过 `.ttadapter` 走 `bishengir-compile --pure-simt`，4 个探针全部编译成功，发射硬件无锁 **`llvm.hivm.atom.{CAS,EXCH,ADD}.G.s32`**（零 `sync_block_lock`），但跑在 1024 线程纯 Vector `vf_simt` 上且 **`tl.dot` 降级为标量 `llvm.intr.fmuladd`** | **不适用于 Cube Attention** |

### 2.3 实机验证状态（Pending 项）
- Gate 0 期间 `ascend-950pr` 上无健康且无进程的空卡（NPU 0/1/3 被他人进程持续占用，NPU 2/4/5/6 为 `Alarm` 或满载），严格遵守 `AGENTS.md` 未触碰任何占用/异常卡。
- **待空闲卡时可补跑的安全实机确认（仅验证，不改变 NO-GO 结论）**：
  1. `venvs/triton-3.6.0.post2` 在 CANN `9.1.0` 上的最小 NPU 冒烟测试（`torch.zeros(4, device='npu')` + vector add）；
  2. `probe_gate0_atomics.py --phase run --probes cas_vec cas_simt`（确认 28 核串行现象）。
- **严禁上 28 核实机的探针**：`cas_mix`（3.2.2/3.6.0）、`add_masked`（3.6.0）、`xchg_lock`（3.6.0）。

---

## 三、Ascend A5（`dav-3510`）硬件真实能力核查（纠偏旧架构认知）

通过核查华为官方 Ascend C `npu_arch_3510` 文档、`cann/asc-devkit` PR 以及本机 CANN `9.1.0` 头文件，确认 **Ascend A5 硬件对 1 AIC : 2 AIV 协作与标量原子做了以下专属升级**：

| 维度 | A5（`dav-3510` / 950PR & 950DT）真实硬件能力 | 一手证据来源 |
| :--- | :--- | :--- |
| **AIC↔AIV 片上标量/控制通信** | **新增 3 KB 片上 `SSBuffer`（`__ssbuf__` 地址空间，基址 `0`）**，支持 AIC:AIV `1:1` 与 `1:2` 片上核间通信，**彻底不再绕 GM/L2**。支持循环内 AIV 写动态 `volatile uint32_t/uint64_t` 控制标量到 Ring 槽位，AIC 直接读出 | [npu_arch_3510 规范](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.html)、[SSBuffer 文档](https://asc.gitcode.com/guide/operator_practice/simd_operator_impl/fusion_operator_programming/cv_fusion/ssbuffer_feature_scenarios.html)、本机 CANN `9.1.0` `/usr/local/Ascend/cann/include/pto/npu/a5/TPush.hpp:331`（`pushVec2CtrlFiFo`） |
| **AIC↔AIV 硬件同步原语** | **`CrossCoreSetFlag` 新增 A5 专属 Mode 4**（AIC 与单个 AIV0/AIV1 点对点同步，AIC `flagId` 扩至 `0–31`），**支持 `PIPE_S`**（对应 C API `asc_sync_intra_arrive(PIPE_S, id)` / `asc_sync_intra_wait(PIPE_S, id)`）。且在 `3510` 上 `CrossCoreWaitFlag` 的 `pipe` 参数按单流水线生效，**等待 `PIPE_S` 不会阻塞 `PIPE_M`/`PIPE_V`/`PIPE_FIX`** | [CrossCoreSetFlag(ISASI)](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html)、[Inter-Core Sync Key Features](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/key_features.html) |
| **非纯 SIMT 标量硬件原子** | A5 专属 SIMD 标量原子 C API（`c_api/atomic/scalar_atomic.h`）：**`asc_atomic_add/sub/or/xor/and/max/min/inc/dec/exch/cas`**（支持 `int32/uint32/float/int64/uint64`），直接跑在 **`PIPE_S`** 上；注意**绕过 DCache**，需配合 `asc_dcci_single` + `asc_sync_data_barrier(DSB_ALL)` 保一致，且与 `MTE2/MTE3` 有依赖时需显式同步 | [asc_atomic_cas](https://asc.gitcode.com/api/SIMD-API/c_api/atomic/scalar_atomic/asc_atomic_cas.html)、[asc_atomic_add](https://asc.gitcode.com/api/SIMD-API/c_api/atomic/scalar_atomic/asc_atomic_add.html)、[`cann/asc-devkit` PR #3041](https://gitcode.com/cann/asc-devkit/pull/3041) |
| **SIMD + SIMT + Cube 混编** | AIV 内 SIMD 与 SIMT 共享 UB（SIMT DCache 从 UB 划出 32–128 KB），且硬件支持 **AIV 内 SIMD+SIMT 混编 + AIC Cube 融合**（`bishengir-compile 3.6.0.post2` 已含 `--enable-simd-simt-mix-compile`） | [SIMD+SIMT 混编概览](https://asc.gitcode.com/guide/programming_guide/advanced_programming/advanced_ai_core_programming_model/simd_simt_hybrid_programming/overview.html)、`bishengir-compile --help` |
| **其他 A5 新增片上通道** | 新增 **`L0C -> UB`**（`PIPE_FIX`, 128 B/cycle）与 **`UB <-> L1`**（`PIPE_MTE1`/`MTE3`, 128 B/cycle）；UB 物理 `256 KB`（默认用户可用 `248 KB`，其余 6 KB VF stack + 2 KB API reserve） | [npu_arch_3510 规范](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.html) |

> **本机 CANN `9.1.0` 容器补充事实**：容器内 `/usr/local/Ascend/cann/include/pto/npu/a5/TPush.hpp` 已使用 `__ssbuf__` 实现 V2C 控制信号 FIFO；容器内暂未搜到较新 PR #3041 合入的 `scalar_atomic.h`，但同容器内 `bishengir-compile` 已能生成 `llvm.hivm.atom.{CAS,EXCH,ADD}.G.s32` 底层指令。

---

## 四、`triton-ascend` / `AscendNPU-IR` 精确根因与修复蓝图

开源仓库 **`Ascend/AscendNPU-IR`**（BiShengIR HIVM 中端）和 **`Ascend/triton-ascend`** 的最新记录完全解释了 Gate 0 的失败原因：

1. **为什么 `cas_mix` 在 `3.6.0.post2` 里 `mix_aic` 读了未初始化 `cbuf`？**
   - 直接对应 **`AscendNPU-IR` Issue #1010**（`[HIVM][SplitMixKernel]: 'memref.alloc' op error: read before first write`）：`hivm-split-mix-kernel` 拆核时把 `VECTOR` 写者从 AIC 函数里删掉了，但 `tensor.extract` 默认核类型为 `CUBE_OR_VECTOR` 被保留在 `scf.for`/`scf.while` 骨架中，导致 AIC 读到一个无写者的未初始化缓冲。
   - 上游社区最近正在连续修补该路径：
     - **MR #5297**：在 `SplitMixKernel` 后给无写者 root 补不可折叠零值以防 `PlanMemory` 报错（只防崩，不传真实值）；
     - **MR #5280**：开始修补 `mixed-if` 条件标量从 AIV 传到 AIC；
     - **`triton-ascend` PR #1865**：正在把 `SSBuffer`（`HIVM_TightlyCoupledBufferAttr`）迁入 BiShengIR 支持动态 CV 流水。
2. **如果要彻底修通 Triton CV-Mix 动态任务窃取，需要哪 3 项编译器改造（均开源、均在软件层可修）？**
   - **改造 1（`triton-ascend` + `AscendNPU-IR` 标量硬件原子 lowering）**：在 SIMD / CV-Mix 管线下针对 `dav-3510` 将 `tl.atomic_add`（含返回旧值）/ `tl.atomic_cas` / `tl.atomic_xchg` 直接下沉为 A5 `PIPE_S` 硬件原子指令（附 `dcci` + `DSB`），彻底绕开 `hivm.hir.sync_block_lock`。
   - **改造 2（`SplitMixKernel` 核组 Leader 领号与 `SSBuffer` 控制标量广播 Pass）**：识别 `scf.while` / `scf.if` 中由单一 Leader AIV0 产生的动态标量（如 `task_id`），自动分配 `__ssbuf__` Ring 槽位并插入 Mode 4 `asc_sync_intra_arrive/wait(PIPE_S)`，广播给同组 AIC 与 AIV1（复用 `TPush.hpp` `pushVec2CtrlFiFo` 模式）。
   - **改造 3（`CrossCoreGSS` / `DelayedCrossCoreGSS` 循环与分支同步校验）**：修复 `3.2.2` 的 `CUBE_OR_VECTOR` 断言和 `3.6.0.post2` 的 `xchg` load 越界与 `add_masked` 锁入循环问题。

---

## 五、架构把关结论：即便修通，Attention 主线仍选设备侧确定性规划（C2）

把硬件能力核查清楚后，**动态窃取（修通后理想态）vs 设备侧零 D2H 确定性规划（C2）**在 A5 Attention 上的真实对比如下：

| 维度 | 修通后的 A5 动态原子窃取（Per-Die 计数器 + `SSBuffer` 广播） | 设备侧零 D2H 确定性规划（M2.2）+ 结构化快路径（M2.4） |
| :--- | :--- | :--- |
| **双 Die L2 亲和** | 需改用 Per-Die 双计数器才可保亲和（否则跨 Die 打碎 L2） | **原生双 Die 分区**（已实测 `mte2` 降 `3–10 pp`、核频 `+72..+136 MHz`） |
| **单瓦片热点（Sink 列 / 极端偏斜列）** | **无解**：单个巨型瓦片被一核抢走后其余 27 核干等，仍必须额外做 Split-Q / Stream-K | **原生支持 Selective Split-Q / Die 内前缀和 Stream-K**，可把热点压至 `max/mean → 1.00x` |
| **GM 原子竞争 & 内存屏障** | `PIPE_S` 标量原子绕过 DCache 直打 GM + `DSB_ALL`，短 tile (`64×64`) 下仍有竞争与屏障开销 | **零 GM 原子竞争**，主核全程只读 L2 常驻静态规划表 |
| **跨 Tile 流水线** | 需用 `SSBuffer` 多槽预取队列掩盖广播延迟，同步状态机复杂 | AIC 与 2 AIV 各自直接按 `task_list` 推进，**0 额外 CV 控制流同步** |
| **工程交付周期** | 需深度改造 `triton-ascend` + `AscendNPU-IR` `SplitMixKernel` / `SyncSolver`（中大型底座工程） | 直接落在 `torch_npu._inductor`（M2.1–M2.4），不依赖改 `BiShengIR` 即可全量交付并支持 ACL Graph |
| **真正适合动态窃取的场景** | 启动前**无法预知**负载的场景（MoE 动态路由、核内动态早停、异构降频自愈） | 启动前 **`BlockMask` 已 100% 已知每个 tile 工作量**的全部 Attention（Causal / SWA / Sink / FlexAttention） |

### 行动项（给所有后续 Agent — 2026-12-10 最新排期同步）
1. **停止继续探索“在现有 `triton-ascend` 上用原子指令做 Attention 动态任务窃取”**。
2. **P0（Phase 1 `torch_npu._inductor` M2.1–M2.4）暂缓启动**：在总部领导完成长期规划评审（锁定目标软件基线与跨团队分工）前，**所有 Agent 暂不启动 Inductor 大规模源码改造**。
3. **P1（由其他 Agent 负责收尾）**：待 `ascend-950pr` 有非 5 号健康空卡时，仅补跑 `3.6.0.post2` 最小冒烟与 **`cas_vec`/`cas_simt` 安全探针**（严禁运行 `cas_mix` / `add_masked` / `xchg_lock`），并拉回 `ir_compile_{322,360}.json` 与 `b64_dkdv_probe` 归档。
4. **P2（已完成，供总部汇报与底层团队对接）**：底层编译器 M3.1–M3.5 RFC 工程包已沉淀至 **[`P2_COMPILER_INSIGHTS_AND_RFCS.md`](./P2_COMPILER_INSIGHTS_AND_RFCS.md)**，提报总部长期提案已沉淀至 **[`HQ_LEADERSHIP_PROPOSAL.md`](./HQ_LEADERSHIP_PROPOSAL.md)**，最新排期已同步至 [`COMPILER_LB_MASTER_PLAN.md`](./COMPILER_LB_MASTER_PLAN.md)。

---

## 六、参考信源索引

- [NPU Architecture Version 3510 Specification (`npu_arch_3510`)](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.html)
- [SSBuffer Inter-Core Communication (Ascend 950PR/950DT)](https://asc.gitcode.com/guide/operator_practice/simd_operator_impl/fusion_operator_programming/cv_fusion/ssbuffer_feature_scenarios.html)
- [CrossCoreSetFlag (ISASI) API Documentation](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html)
- [Inter-Core Synchronization Key Features (`3510` vs `2201`)](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/key_features.html)
- [SIMD Scalar Atomic `asc_atomic_cas`](https://asc.gitcode.com/api/SIMD-API/c_api/atomic/scalar_atomic/asc_atomic_cas.html)
- [SIMD Scalar Atomic `asc_atomic_add`](https://asc.gitcode.com/api/SIMD-API/c_api/atomic/scalar_atomic/asc_atomic_add.html)
- [`cann/asc-devkit` PR #3041: Ascend 950PR/950DT Scalar Atomic C API Migration](https://gitcode.com/cann/asc-devkit/pull/3041)
- [SIMD + SIMT Hybrid Programming Overview (Ascend 950PR/950DT)](https://asc.gitcode.com/guide/programming_guide/advanced_programming/advanced_ai_core_programming_model/simd_simt_hybrid_programming/overview.html)
- [`Ascend/triton-ascend` PR #1865: Code Migration for SSBuffer Feature](https://gitcode.com/Ascend/triton-ascend/pull/1865/diffs)
- [AscendNPU-IR HIVM Dialect Passes (`-hivm-split-mix-kernel`)](https://ascendnpu-ir.gitcode.com/en/developer_guide/passes/HIVMPasses.html)
- [`Ascend/AscendNPU-IR` Issue #1010: `SplitMixKernel` read-before-first-write on AIC](https://gitcode.com/Ascend/AscendNPU-IR/issues/1010)
- [`Ascend/AscendNPU-IR` MR #5280: Mixed CV copy forwarding and mixed-if scalar transfer](https://gitcode.com/Ascend/AscendNPU-IR/merge_requests/5280)
- [`Ascend/AscendNPU-IR` MR #5297: Backfill writer-less tensor roots after `split-mix-kernel`](https://gitcode.com/Ascend/AscendNPU-IR/merge_requests/5297)
- 本机 CANN `9.1.0` 实证：`/usr/local/Ascend/cann/include/pto/npu/a5/TPush.hpp:331`
