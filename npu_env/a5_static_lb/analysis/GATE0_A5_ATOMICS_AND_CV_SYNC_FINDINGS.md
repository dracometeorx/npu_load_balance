# Ascend A5 Gate 0 原子锁穿刺与 1 AIC : 2 AIV 核间同步架构核查（跨 Agent 同步文档）

> **文档定位**：跨 Agent / 跨会话权威事实同步基线（Single Source of Truth）。任何接入本项目的 Agent 请先读本文与 [`COMPILER_LB_MASTER_PLAN.md`](./COMPILER_LB_MASTER_PLAN.md)，避免重复踩坑或基于旧架构惯性做出误判。  
> **最后更新**：2026-12-14（完成 Layer 1–3 底层 IR 穿刺及健康卡 NPU 3 纯 SIMD `PIPE_S` 标量原子 `128×128` Attention Fwd 全链路闭环）  
> **硬件与范围红线**：**仅面向 Ascend A5（`Ascend950PR` / `950DT`，架构版本 `dav-3510` / `__NPU_ARCH__=3510`），严禁引入 Atlas A2/A3（`2201`）假设或兼容负担**；远端 `ascend-950pr` 宿主机镜像已于 2026-12-13 更新为 `CANN 9.2.0 + Triton-Ascend 3.6.0 + Torch-npu 2.10.0.post7`（禁止擅自改动 CANN）；5 号卡永久排除（`NPU_PREFLIGHT_RETRY_AFTER='{"5": 9999999999}'`）。

---

## 一、TL;DR（跨 Agent 30 秒同步结论）

1. **Gate 0 现状裁决（不改编译器直接用）— `NO-GO`**：
   - 在原生 **`triton-ascend 3.2.2` / `3.6.0(.post2)`** 下，直接用 Triton 原子原语写 Attention 动态任务窃取为明确 `NO-GO`（默认 SIMD/CV-Mix 退化为软件 `hivm.hir.sync_block_lock` 28 核串行或死锁，`--pure-simt` 漏加 `tid==0` 保护导致 1024 线程踩踏且无法调用 Cube）。
2. **底层 IR 穿刺终极实证（2026-12-14 重大突破）— `纯 SIMD CV-Mix 无锁动态窃取 100% 可行且零 UB 税`**：
   - 通过底层 HIVM/LLVM IR 改写 + `hivmc-a5` 编译注入，已连续打通 **Layer 1（硬件 `atom.ADD`/CAS/EXCH 锁）→ Layer 2（SIMD+SIMT 混编）→ Layer 3（1 AIC : 2 AIV Cube+SIMD+`SSBuffer`）→ 真实满血 `128×128, D=128` Attention Fwd**；
   - **最核心发现**：`bisheng` (`dav-c310-vec`) 原生支持在 **纯 SIMD AIV 的 Scalar 单元 (`PIPE_S`)** 直接发射 **`llvm.hivm.atom.ADD.G.s32`**，搭配 **3 KB 片上 `SSBuffer`（`!llvm.ptr<11>`）+ Mode 4 `PIPE_S` 三核握手**，**完全不启 SIMT、0 字节 UB 税、完整保住 `248 KiB` UB**（`128×128` 占 `234.81 KiB` 直接装下）。
   - 健康卡 `NPU 3 (Health=OK)` 实测 `L=4096, 128×128, H_q=32, H_kv=4, D=128`（与 M1.2 逐位一致 `0.0e+00`，100% 双 Die 亲和）：
     - `causal`：**`565.77 µs`** vs M1.2 黄金双 Die 降序蛇形 `565.34 µs`（**`0.999×`，几乎零开销**）；
     - `doc_skew`（前半长文档 + 后半 128 短文档）：**`227.58 µs`** vs M1.2 `218.31 µs`（降级 **`4.1%`**，轻 tile 下缺跨 block 流水掩盖）；
     - `flex_burst`（极端不规则 FlexAttention 稀疏热点）：**`274.09 µs`** vs M1.2 `595.51 µs`（**动态窃取反超 `2.17×`**，零 D2H、零规划核）。
3. **最终项目落地分工（两层协同）**：
   - **最优调度策略**：已知静态 Mask（Causal / SWA）走 **静态双 Die 降序蛇形编排**；任意动态不规则 Mask 走 **双 Die 分区动态任务窃取**；
   - **编译器落地位置**：`triton-ascend` **`AutoBlockify`**（扩展支持 Per-Die 双游标动态窃取）+ `AscendNPU-IR` `HIVMToLLVM`（`PIPE_S` `llvm.hivm.atom.ADD.G.s32`）+ `SplitMixKernel`（Leader AIV0 + `SSBuffer` Mode 4 广播）+ 修复 `DelayedCrossCoreGSS` `scf.while` 死锁；同时 `torch_npu._inductor` 继续承担 `mask_out` UB 解耦（M2.1）、短序列 Tile 选型（M2.3）及热点列切分（M2.2：低并发 2–4 核热点列并行探索对比 **独立规约核（强确定性）** vs **核内低并发自旋锁** vs **FP32 硬件原子加**）。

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

### 2.3 实机验证结果（已闭环：`ascend-950pr` 与隔离区健康 A5 卡交叉复验完全一致）

1. **`ascend-950pr` 实机基准**：在 0 进程、0% 利用率的空闲 `Alarm` 卡（NPU 6 / NPU 4，已永久排除 NPU 5 且未触碰任何占用卡）上运行 `npu_env/a5_lb_experiments/run_gate0_batch.py --allow-alarm`，全链路零报错跑通并归档于 `npu_env/a5_static_lb/analysis/gate0_alarm_950pr_summary.json`；
2. **隔离区健康卡复验（2026-12-12 完成）**：用户在隔离区复现 `triton-ascend 3.6.0.post2` 环境并在健康 A5 卡（`Health=OK`）上执行完整批量验证，**确认结果与 `ascend-950pr` 环境完全一致**——至此 Gate 0 双版本 IR 穿刺与真机验证正式闭环，彻底排除 `Alarm` 状态干扰。

| 环境 | 探针 | 物理卡（健康度） | 实机状态 | 活跃核数 / `lengths[0]` | `dup / miss` | 总自旋数 `spins` | `final_cursor` | 实机结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`triton-ascend 3.2.2`**<br>(`triton 3.2.0`, `torch 2.7.1+cpu`, `torch_npu 2.7.1.post8`, CANN `9.1.0`) | `smoke` | NPU 6 (`Alarm`) | `passed` (`exact=True`) | — | — | — | — | 基线环境正常 |
| | `cas_vec` | NPU 6 (`Alarm`) | `passed` | **`1 / 28`** (`lengths[0]=256`) | `0 / 0` | `0` | `256` | **实机证实 28 核完全串行**（0 号核包揽全部 256 任务，其余 27 核为 0） |
| | `cas_simt` | NPU 6 (`Alarm`) | `passed` | **`1 / 28`** (`lengths[0]=256`) | `0 / 0` | `0` | `256` | 与 `cas_vec` 一致，28 核完全串行 |
| **`triton-ascend 3.6.0.post2`**<br>(`triton 3.6.0`, `torch 2.10.0+cpu`, `torch_npu 2.10.0.post7`, CANN `9.1.0`) | `smoke` | NPU 6 (`Alarm`) | **`passed`** (`exact=True`) | — | — | — | — | **实机证实 `3.6.0.post2` 兼容固定 CANN `9.1.0` 运行时** |
| | `cas_vec` | NPU 6 (`Alarm`) | `passed` | **`1 / 28`** (`lengths[0]=256`) | `0 / 0` | `0` | `256` | **实机证实 3.6.0.post2 下仍 28 核完全串行** |
| | `cas_simt` | NPU 6 (`Alarm`) | `passed` | **`1 / 28`** (`lengths[0]=256`) | `0 / 0` | `0` | `256` | 仍 28 核完全串行 |
| | `cas_simt_only` (`simt_only`) | NPU 4 (`Alarm`) | **`incorrect`** | **`0 / 28`** (`lengths=[0]*28`) | `0 / 256` | **`1852`** (`66–68/核`) | **`256`** | 硬件无锁 CAS 确实把 `Cursor` 并发推到 256 且产生真实竞争，但 `--pure-simt` 将标量程序复制到 1024 线程并发执行，空手线程将 `Lengths[pid]` 覆盖为 0（且无法使用 Cube） |

- **严禁上 28 核实机的黑名单探针**（批量脚本已硬隔离，不会运行）：`cas_mix`（3.2.2/3.6.0）、`add_masked`（3.6.0）、`xchg_lock`（3.6.0）。
- **隔离区健康卡（`Health=OK`）一键复验与一致性比对命令**：
  ```bash
  # 1) 在隔离区健康卡上运行（默认仅选 Health=OK、0 进程空闲卡；若装有 3.6.0.post2 venv 可通过 --pythons 一并传入）
  python3 npu_env/a5_lb_experiments/run_gate0_batch.py \
      --pythons python3 \
      --out-dir results/gate0_healthy

  # 2) 与 ascend-950pr Alarm 卡基线一键比对功能一致性
  python3 npu_env/a5_lb_experiments/run_gate0_batch.py \
      --compare npu_env/a5_static_lb/analysis/gate0_alarm_950pr_summary.json \
                results/gate0_healthy/gate0_batch_summary.json
  ```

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

## 五、底层 IR 穿刺全三层实证（Layer 1 → Layer 2 → Layer 3 → 满血 `128×128` Attention Fwd）

为绕开当前 `triton-ascend` 标量原子 bug 并实测 A5 硬件上限，我们在 `gate0-a5-atomics` 分支完成了 4 组递进式底层 IR 穿刺（均经 `hivmc-a5` 编译 `.npubin` 并通过 Triton `ir_override` 启动，全量 0 `sync_block_lock`、0 重领、0 漏领、0 死锁）：

| 穿刺阶段 | 脚本与实机 JSON 归档 | 架构模式 & 关键 IR 机制 | 实机核心指标 |
| :--- | :--- | :--- | :--- |
| **Layer 1**<br>纯硬件原子原语 | `probe_layer1_ir_atomics.py`<br>`layer1_ir_atomics_alarm_950pr_summary.json` | `--pure-simt` 补 `thread_id_x == 0` 门卫 + 去 `sync_threads` + `clock64` | 28/28 核 `N=1024 × 20` 轮全通；`atom.ADD` 单核 **`0.21 µs`**，双 Die 双游标极限争用 **`3.05 µs`**（快单游标 `1.54×`，快 `CAS`/`EXCH` 锁 **`24–31×`**）；双核低并发 `EXCH` 锁仅 `~0.8 µs` |
| **Layer 2**<br>AIV SIMD+SIMT 混编 | `probe_layer2_simd_simt_steal.py`<br>`layer2_simd_simt_ub_alarm_950pr_summary.json` | 256B/cycle RegBase SIMD + 1-warp SIMT `atom.ADD` + 片上 UB 偏移传 `tid` + `--disable-ffts` | 28/28 核 `max_err=4.77e-07`；Attention 粒度额外开销 `~1.86 µs/tile`；偏斜向量负载快 Chunk **`4.34×`** / 快 RR **`4.18×`** |
| **Layer 3 (合成)**<br>1 AIC : 2 AIV Cube+SSBuffer | `probe_layer3_cv_mix_steal.py`<br>`layer3_cv_mix_ssbuf_950pr_summary.json` | Leader AIV0 (`GET.SUBBLOCKID==0`) 抢号 → 3 KB 片上 `SSBuffer` (`!llvm.ptr<11>`) + Mode 4 `PIPE_S` 三核握手 → AIC Cube `mmad` + `L0C→UB` Fixpipe + AIV SIMD | 6/6 阶段全通，0 错配；3 核 `SSBuffer` 广播仅增 `~0.2–0.3 µs/tile`；偏斜 Cube 负载快 Chunk **`4.49×`** / 快 RR **`4.19×`** |
| **Layer 3 (真实 Attention，借壳 SIMT)** | `probe_layer3_attn_fwd_128x128.py` (`--atomic-mode simt`)<br>`layer3_attn_fwd_128x64_L4096_healthy_npu1_summary.json` | `L=4096, H_q=32, H_kv=4, D=128` BF16，双 Die Per-Die 双游标 + `SSBuffer` Mode 4 | 实测 `128×128` 占 **`234.81–244.06 KiB` > `216 KiB`**（撞 32 KiB SIMT DCache 硬墙）；降 `128×64`（`174.69 KiB`）在健康卡 `NPU 1` 跑通：`vs_zz=0.0e+00`，`causal` 慢 M1.2 `15.7%`（`1082 vs 913 µs`），`flex_burst` 快 **`2.03×`**；并实锤 `DelayedCrossCoreGSS` 在 `scf.while + dynamic_cv_pipeline` 下存在 AB-BA 死锁 Bug |
| **Layer 3 (终局：纯 SIMD `PIPE_S` 标量原子 `128×128`)** | `probe_layer3_attn_fwd_128x128.py` (`--atomic-mode scalar`, 默认)<br>`layer3_attn_fwd_128x128_scalar_L4096_healthy_npu3_summary.json` | **纯 SIMD CV-Mix (`hivm.vf_mode<SIMD>`)**：Leader AIV0 `PIPE_S` 直发 `llvm.hivm.atom.ADD.G.s32` + `SSBuffer (!llvm.ptr<11>)` + Mode 4 `PIPE_S`（**零 SIMT、0 B UB 税、完整 `248 KiB` UB**） | 健康卡 `NPU 3 (OK)` 满血 **`128×128`**（`234.81 KiB`）全 4 阶段全通，`vs_zz=0.0e+00`、`die_ok=True`：**`causal` `565.77 vs 565.34 µs`（`0.999×` 打平）**、**`doc_skew` `227.58 vs 218.31 µs`（`-4.1%`）**、**`flex_burst` `274.09 vs 595.51 µs`（反超 M1.2 `2.17×`！）** |

---

## 六、最终架构把关结论与行动项（更新于 2026-12-14）

1. **最优调度架构分工**：
   - **已知静态 Mask（Causal / SWA）**：保留 **静态双 Die 降序蛇形编排**（短序列/轻 tile 下避免 Q-tile 边界缺少跨 block 流水掩盖的 `4%–10%` 降级）；
   - **任意动态不规则 Mask（FlexAttention / MoE / 变长稀疏）**：采用 **纯 SIMD `PIPE_S` 标量硬件原子 + Per-Die 双游标 + 3 KB `SSBuffer` Mode 4 动态任务窃取**（零 D2H、零规划核、零 UB 税，满血 `128×128` 直接装下，不规则热点实测 `2.17×` 加速）。
2. **编译器落地位置**：
   - **`triton-ascend` / `AscendNPU-IR`（通用底座）**：落入 **`AutoBlockify`**（扩展支持 Per-Die 双游标动态窃取模式）+ 修复标量 `atomic_add` 直落 `llvm.hivm.atom.ADD.G.s32`（去 `sync_block_lock`）+ `SplitMixKernel` `SSBuffer` Mode 4 广播 + 修复 `DelayedCrossCoreGSS` 在 `scf.while + dynamic_cv_pipeline` 下的 AB-BA 序错死锁；
   - **`torch_npu._inductor`（Attention 专属优化）**：继续落地 `mask_out` UB 解耦缓存（M2.1）、短序列 Tile Cost Model（M2.3）、结构化 Mask 快路径（M2.4）与单瓦片热点列切分（M2.2）。
3. **热点列切分并行探索（前提：修复原子编译 bug）**：
   - 单 batch、少 KV heads 场景易出现单个巨型热点列（通常仅需拆给 `2–4` 个核，低并发、规模小）；
   - 并行探索对比 **独立规约核（强逐位确定性兜底）**、**核内低并发自旋锁（Layer 1 实测 2 核仅 `~0.8 µs`，省一次 kernel launch）** 与 **FP32 硬件原子加** 的实机性能。

---

## 七、参考信源索引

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

- 配套 P2 交付文档：[`P2_COMPILER_INSIGHTS_AND_RFCS.md`](./P2_COMPILER_INSIGHTS_AND_RFCS.md)、[`HQ_LEADERSHIP_PROPOSAL.md`](./HQ_LEADERSHIP_PROPOSAL.md)
