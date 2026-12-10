# Ascend A5（`dav-3510`）底层编译器深度洞察与 M3.1–M3.5 RFC 工程包

> **文档定位**：P2 阶段核心技术交付物——将本项目在 `flex_study`、`a5_lb_experiments`、`a5_static_lb` 与 `Gate 0` 中沉淀的真实 A5 硬件规律与编译 IR 铁证，提炼为 **5 项面向 `triton-ascend` / `AscendNPU-IR (BiShengIR)` 底座团队的可落地 RFC**。  
> **硬件与范围红线**：**仅面向 Ascend A5（`Ascend950PR_9579` / `950DT`，架构版本 `dav-3510` / `__NPU_ARCH__=3510`）**；严禁套用 Atlas A2/A3（`2201`）的旧约束；实机基线固定 **CANN `9.1.0`**。  
> **交叉文档**：跨 Agent 事实基线见 [`GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md`](./GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md)；长期总规划见 [`COMPILER_LB_MASTER_PLAN.md`](./COMPILER_LB_MASTER_PLAN.md)；总部决策提案见 [`HQ_LEADERSHIP_PROPOSAL.md`](./HQ_LEADERSHIP_PROPOSAL.md)。

---

## 一、A5（`dav-3510`）硬件真相基线（打破旧架构惯性）

在讨论任何编译器改造前，必须先用 CANN `9.1.0` 容器实证与华为 `npu_arch_3510` 官方规范，清理从 Atlas A2/A3（`2201`）延续下来的错误架构假设：

| 硬件维度 | A2/A3（`2201`）旧认知 | **Ascend A5（`dav-3510`）真实硬件能力** | 一手证据与架构意义 |
| :--- | :--- | :--- | :--- |
| **AIC ↔ AIV 核组通信** | 核间控制与数据必须绕 GM/L2 | **新增 3 KiB 片上 `SSBuffer`（`__ssbuf__`，基址 `0`）**，原生支持 `1 AIC : 1 AIV` 与 `1 AIC : 2 AIV` 片上标量/控制 Ring FIFO | 容器 `/usr/local/Ascend/cann/include/pto/npu/a5/TPush.hpp:331`（`pushVec2CtrlFiFo`）；不再为传动态标量绕 GM |
| **AIC ↔ AIV 同步粒度** | 核间同步易阻塞计算流水 | **`CrossCoreSetFlag` Mode 4** 支持 AIC 与单个 AIV0/AIV1 点对点同步（`flagId 0–31`），支持 **`PIPE_S` 单流水线**（等待 `PIPE_S` 不阻塞 `PIPE_M/V/FIX`） | 核组内部传递动态任务号可做到不打断 Cube/Vector 主计算流水 |
| **非纯 SIMT 标量原子** | 缺硬件支持或依赖软件锁 | 新增 SIMD 标量硬件原子 C API（`asc_atomic_add/cas/exch` 等，跑在 **`PIPE_S`** 上）；注意**绕过 DCache**，需配 `asc_dcci_single` + `asc_sync_data_barrier(DSB_ALL)` | 配合 `--enable-simd-simt-mix-compile`，A5 具备“无软件锁动态队列”的完整硬件原语 |
| **片上缓冲与数据通路** | `L0C/UB` 通道受限 | UB 物理 `256 KiB`（用户可用 **`248 KiB`**），新增 **`L0C -> UB`**（`PIPE_FIX`, `128 B/cycle`）与 **`UB <-> L1`**（`PIPE_MTE1/MTE3`, `128 B/cycle`） | UB 仍是 `128×128` 融合算子最紧的资源红线，跨循环/冗余张量物化极易踩爆 |
| **双 Die L2 拓扑** | 单池均匀假设 | **128 MiB 双 Die 共享 L2**（物理核 **`0–13` / `14–27`** 半区亲和）；TDP 功耗墙下带宽/跨 Die 流量直接影响实际持续核频 | M1.2 R2 实测仅凭 `H_kv` 半区亲和就把 `aic_mte2` 压低 `3–10 pp`、长序列核频抬高 `+72 ~ +136 MHz` |

**总判断**：我们在 Gate 0 中遇到的原子降级、CV 失步、死锁、`312–512 KiB` UB 溢出、多循环 CV 断流，**100% 属于 `triton-ascend` / `AscendNPU-IR (BiShengIR)` 的编译器工程缺口，而非 A5 硬件缺陷**。

---

## 二、5 项底层编译器 RFC 详单（M3.1 – M3.5）

### RFC-M3.1：跨顺序循环的 Fixpipe/L0C 生命周期合并与 CV 软流水衔接

- **目标模块**：`AscendNPU-IR` / BiShengIR HIVM 内存规划（`PlanMemory`）与 CV 流水调度 Pass
- **实机量化损失与仓库证据**：
  - **Fwd 多段循环断流**：[`m12_m13_round1_analysis.md`](./m12_m13_round1_analysis.md) & [`m13_swa_r2_report.md`](./m13_swa_r2_report.md) 实证，将仅 9–10 块的 SWA 窗口拆成 3 段（`G=0`：`p_left + full + p_right`）或 4 段（`G=16`：`gw + p_left + full + p_right`）顺序 `for` 循环累加同一 `acc` 后，`fwd` 在 `4K/16K/52K` 上分别固定退步 **`+28.3%`（`G=0`）** 和 **`+51.8% ~ +52.9%`（`G=16`）**。合并回无分支单循环（恢复 `inter_cache_num=2, intra_cache_num=3`）后，`L52000_W2048_G16` 的 `fwd MFU` 立刻从 **`43.89%` 跃升至 `57.27%`（`+13.38 pp`，省 `1,214 µs`）**。
  - **Bwd 多段循环 UB 翻倍**：在 M1.2/M1.3 开发中（`2fc67c6` 提交记录），`dkdv` / `dq` 只要存在 2 个及以上顺序 `for` 循环累加同一组输出，BiShengIR 就为每个循环独立分配 Fixpipe UB staging buffer，叠加 `128×128` 底盘直接突破 `248 KiB` 上限；强制收敛成单循环后 UB 才回到安全线内并重新解锁 `multibuffer=True`。
- **编译器根因**：
  1. HIVM 内存复用未能跨相邻 `scf.for` 合并绑定到同一输出累加器（`L0C -> UB` Fixpipe staging）的临时缓冲区生命周期；
  2. `inter_cache_num=2` 跨循环边界缺少预取衔接（prologue/epilogue 合并），导致每个子循环结尾必须完全排空 Cube–Vector 流水线再重启。
- **改造建议**：
  1. 在 `PlanMemory` 中对同一累加变量（同一 `memref` 或 SSA iter_arg 目标）的互斥顺序循环合并 Fixpipe staging buffer 槽位；
  2. 在单循环/少迭代 `scf.for` 之间引入 **Loop-Boundary Pipeline Chaining**（或当内层分支纯逻辑可控时，提供编译器级轻量循环合并 Hint），让 `full` + `partial` 分段免于付出流水排空代价。
- **生态外溢价值**：所有变长/分段矩阵算子（FlashAttention Prefix+Local、MoE GroupGEMM 分段、PagedAttention Context+Tail）均直接受益，不再被迫为了绕开编译器而手写带掩码的单大循环。

---

### RFC-M3.2：`TritonToLinalg` / HIVM 2D 广播与掩码表达式分条求值（Strip-Mining）

- **目标模块**：`triton-ascend` `TritonToLinalg` + BiShengIR UB 优化 Pass
- **实机量化损失与仓库证据**：
  - [`npu_env/torch_npu_post11/results/ub-retest/old_failures.json`](../../torch_npu_post11/results/ub-retest/old_failures.json)（`post8` + `triton-ascend 3.2.2`）：开启 `128×128` 反向 `mask_in` 时，`b128x128_text_image` 编译失败，UB 需求 **`512.5 KiB > 248.0 KiB`**；`b128x128_window` 需求 **`448.5625 KiB > 248.0 KiB`**。
  - [`npu_env/torch_npu_post11/results/ub-retest/summary.json`](../../torch_npu_post11/results/ub-retest/summary.json)（`torch_npu 2.7.1.post11` + `triton-ascend 3.2.2`）：`mask_out_off` 下，`b128_text_image` 与 `b128_window` 在 `backward_0` 报 `cc` (L0C) 溢出 **`384.0 KiB > 256.0 KiB`**；`f128_window` 在 `forward_0` 报 UB 溢出 **`358.0625 KiB > 248.0 KiB`**。
  - [`npu_env/flex_study/B12_ANALYSIS_HANDOFF.md`](../../flex_study/B12_ANALYSIS_HANDOFF.md#L10)：`post11` 显式 split/reduce 两条路径编译失败，UB 需求 **`312.75 KiB > 248.0 KiB`**，使官方 Inductor 负载均衡 split 路径在短序列彻底不可用。
- **编译器根因**：
  - `mask_mod`（如 `(q_offs[:, None] >= k_offs[None, :]) & (doc_q[:, None] == doc_k[None, :])`）由多个 `1D -> 2D` 广播的 `int32`/`float32` 张量与逻辑运算组成；在 `128×128` 下每张未紧缩的 `int32` 2D 中间张量就占 `64 KiB` UB，编译器在 `linalg.generic` 物化多张 2D 缓冲后再执行比较，瞬时叠爆 `248 KiB` UB。
- **改造建议**：
  1. 在 UB bufferization 前识别由 `1D` 向量广播构造的逐元素比较/位运算表达式树，自动执行 **Sub-Tile Strip-Mining（分条求值）+ 立即 Bool 紧缩融合**，将整个 `mask_mod` 子图峰值 UB 从 `128–256 KiB` 压至 `<= 16–32 KiB`；
  2. 为 `score_mod` 与复杂表达式引入基于精确 UB 活跃度估算的 **Tile 自适应回退提示**（防止静默编译崩溃）。
- **生态外溢价值**：直接拯救 `torch.compile(flex_attention)` 在任意动态 `score_mod`（如 ALiBi / Softcap / 相对位置偏置，无法纯靠 `mask_out` 外提绕过）下的 `128×128` 性能，同时惠及各类广播融合 Reduction / Softmax Kernel。

---

### RFC-M3.3：A5 `PIPE_S` 标量硬件原子 Lowering 与 `SplitMixKernel` `SSBuffer` 核组广播

- **目标模块**：`Ascend/triton-ascend`（`LoadStoreConverter.cpp` / `AtomicRMWConverter` / `SSBuffer`）+ `Ascend/AscendNPU-IR`（`SplitMixKernel` / `SyncSolver`）
- **实机与 IR 量化铁证**（跨 `3.2.2` 与 `3.6.0.post2`）：
  - **Stage 0 实机（`3.2.2`）**（[`npu_env/a5_lb_experiments/REPORT.md`](../../a5_lb_experiments/REPORT.md#L5-L15)）：28 核并发 `tl.atomic_add` 领 `256` 任务，Vector 核实测 **重领 27、漏领 27**；CV Mix 核 **重领 23、漏领 231（仅 2 个恰领一次）**；`.ttadapter` 在原子 store 前先做 `memref.copy` 到局部缓冲再返回旧拷贝。
  - **Gate 0 双版本 IR 穿刺（`3.2.2` vs `3.6.0.post2`）**（[`GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md`](./GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md#L41-L50) & [`probe_gate0_atomics.py`](../../a5_lb_experiments/probe_gate0_atomics.py)）：
    - `cas_vec` / `cas_simt`：两版本均未走硬件 CAS，而是 `memref.copy + linalg.generic` + 把有序 `hivm.hir.sync_block_lock` 外提到整个 `scf.while` 外，变成 **28 核串行执行**；
    - `cas_mix`（含 `tl.dot`）：`3.2.2` 在 `SyncSolverIRTranslator.cpp:436` 崩溃；`3.6.0.post2` 下 `mix_aiv` 持锁而 `mix_aic` 在循环内读未初始化 `cbuf` `%2[%c0]`（对应 **`AscendNPU-IR` Issue #1010**）；
    - `xchg_lock` (`3.6.0.post2`)：`hivm.hir.load` 被重排到 `sync_block_lock {unordered}` 之前且锁入 `scf.while/if`，**互斥语义损坏**；
    - `add_masked` (`3.6.0.post2`)：触发 `needsReturnValueLock` 把有序 `sync_block_lock` 直接插进 `scf.while`（**铁定死锁 IR**）且 `bishengir-compile` 以 `LLVM ERROR: srcMemRefType is NULL` 崩溃；
    - `--pure-simt` (`3.6.0.post2`)：虽发出 `llvm.hivm.atom.{CAS,EXCH,ADD}.G.s32`，但 `tl.dot` 退化为标量 `llvm.intr.fmuladd`，丢失 Cube 算力。
- **上游社区锚点**：`Ascend/AscendNPU-IR` Issue #1010、MR #5280（`mixed-if` 标量传递）、MR #5297（无写者 root 兜底）；`Ascend/triton-ascend` PR #1865（`SSBuffer` 迁移）；`cann/asc-devkit` PR #3041（`scalar_atomic.h`）。
- **改造建议**：
  1. 在 `dav-3510` 的 SIMD / CV-Mix 管线下，将标量 `tl.atomic_add`（带返回旧值）/ `atomic_cas` / `atomic_xchg` 直接下沉为 **A5 `PIPE_S` 硬件原子（配 `dcci + DSB`）**，绕开 `sync_block_lock`；
  2. 在 `hivm-split-mix-kernel` 中，对 `scf.while` / `scf.if` 内由 Leader AIV0 产生的控制标量（如动态 `task_id`、是否继续循环信号），自动分配 **`__ssbuf__` Ring 槽位 + Mode 4 `PIPE_S` 核间同步**广播给同核组 AIC 与 AIV1（复用 `TPush.hpp` `pushVec2CtrlFiFo` 机制）；
  3. 修复 `CrossCoreGSS` / `DelayedCrossCoreGSS` 的 `CUBE_OR_VECTOR` 断言、`xchg` load 越界及 `add_masked` 循环内锁插入。
- **边界声明**：Attention（`BlockMask` 静态已知负载）主线仍选 **设备端双 Die 确定性规划（M2.2）**；M3.3 的真正价值是打通 **MoE 动态路由、多专家负载均衡、核内早停与异构降频自愈** 的 A5 原生基础设施。

---

### RFC-M3.4：`triton-ascend` 序列长度感知 Autotune Key 规范与小块多缓冲气泡抑制

- **目标模块**：`triton-ascend` Autotune / Heuristic 与自动多缓冲策略
- **实机量化损失与仓库证据**：
  - **跨长度 Key 错配惨案**（[`m13_swa_r2_report.md`](./m13_swa_r2_report.md#L52)）：`swa_m11`（源自 `mojo_opset` 原生 `swa.py`）的 `_swa_bwd_dq_kernel` autotune `key=["HEAD_DIM"]`。在组合测试中，先运行的 `L1024_W170`（12Q/4KV）选中 `BLOCK_N=64`，随后长序列 `L4096_W1024`（16Q/8KV，同 `HEAD_DIM=128`）直接误用缓存结果，导致 `dq` 从 **`171.4–185.7 µs` 退化到 `215.5–220.9 µs`（+20% 性能损失）**；按序列分桶加键的 `swa_m13_s1` 则稳定命中 `128×128` 跑出 `175.0–185.8 µs`。
  - **小块强开全多缓冲负优化**（[`bench_b64_dkdv.py`](../bench_b64_dkdv.py) & [`COMPILER_LB_MASTER_PLAN.md`](./COMPILER_LB_MASTER_PLAN.md#L16-L19)）：短序列 `b64_dkdv_probe` 实测：`128×64`（`multibuffer=True, no-l0c, intra=1`）在核不够分的短序列（`L512` `-29.2%`、`L1024` `-4.0%`）最优；而 `64×64` 强开全多缓冲（`L0C="no-limit" + inter_cache_num=2 + intra_cache_num=3`）虽不爆 UB，却因小块核内/跨核同步气泡爆炸，实测比适度配置慢 **`35%–50%`**。
- **改造建议**：
  1. 在 `triton-ascend` / `torch_npu._inductor` 模板自动生成中，将 `SEQ_BUCKET`（或粗粒度计算量档位 `num_blocks_per_core`）列为标准默认 Autotune Key 检查项；
  2. 在 BiShengIR 自动多缓冲启发式（`AutoMultiBuffer` / `TileMix`）中引入 **单 Tile MAC 计算量下限保护**：当 `M * N` 较小（如 `64×64`）或迭代深度较浅时，禁止自动提升 `inter_cache_num>=2` 与 `set_workspace_multibuffer` 导致同步气泡淹没计算。

---

### RFC-M3.5：BiShengIR `hivm-bind-sub-block` 动态偏移指针与 `scf.if` 尾写回 `sync_block` 修复

- **目标模块**：BiShengIR `hivm-bind-sub-block` Pass 与 CV 分离同步/CSE Pass
- **实机量化损失与仓库证据**：
  - **Defect A — 动态偏移 `tl.make_block_ptr` 引发 sub-block 切分回退（482.5 KiB 溢爆）**（`design_m12_m13.md` & `2fc67c6` 排查记录）：对 `(384, 128)` 静态表仅带运行时列/行偏移时使用 `tl.make_block_ptr(..., boundary_check=(0,1))`，`hivm-bind-sub-block` 无法切分直接 revert，导致 `288–482.5 KiB` UB 溢出；改写为直接 2D 指针算术 `tl.load(ptr + (r0 + arange[:, None]) * BN + arange[None, :])` 后 UB 立刻回落且全卡编译通过。
  - **Defect B — `scf.if` 尾写回 `sync_block_set` 错位 + CSE 原地 bufferization 竞态**（`2fc67c6` 提交实锤）：在 `_swa_m12_causal_dkdv_kernel` 末尾用运行时 `if out_mode == 1:` 切换写 `partial_dv` vs `dv` 时，BiShengIR 在 `scf.if` 前发射 `sync_block_set`，配合 CSE 将循环累加 `addf` 原地 bufferize 到同一 `%alloc` 槽位，导致 Split-Q 下 `dv` 非确定性竞态（`repeat_equal: false`）；改为编译期 `tl.constexpr` 直线写回或统一目标内存才彻底消除。*(另注：`swa_m13_sink.py` 双通道融合 `dkdv` 分配 `sync_block flag = 1..12` 时，Channel A `dk` 在 `flag=8` 处出现 ~5% 压力测试偶发 NaN，单通道不复现，同样建议纳入 CV 同步 flag > 7 硬件/编译器校验回归。)*
- **改造建议**：
  1. 扩展 `hivm-bind-sub-block` 对 runtime-offset 2D `tt.make_tensor_ptr` 的边界切分支持，不再整核 revert；
  2. 在 CV 分离同步插入与 CSE bufferization Pass 中，严格校验跨 `scf.if` 分支的 `sync_block_set/wait` 支配边界及原地别名安全，并增加双通道 `flag >= 8` 压力回归用例。

---

## 三、P2 编译器改进优先级与协同评估矩阵

| RFC | 所属层次 | 受益范围（超越 Attention） | 根治当前阻塞程度 | 建议推进顺位 |
| :--- | :--- | :--- | :---: | :---: |
| **M3.1**（跨循环 Fixpipe/CV 衔接） | BiShengIR HIVM | 极广（所有分段 GEMM / Prefix+Window / MoE） | 高（直接消除 `+28%~59%` 断流与 Bwd UB 翻倍） | **第 1 顺位** |
| **M3.2**（2D 广播 Strip-Mining） | TritonToLinalg / BiShengIR | 广（所有动态 `score_mod` / `mask_in` / 融合算子） | 极高（消除 `312–512 KiB` 编译失败） | **第 1 顺位** |
| **M3.5**（`bind-sub-block` & `scf.if sync`） | BiShengIR HIVM | 广（所有静态表寻址与条件写回混合核） | 极高（消除静默数值竞态与 `482 KiB` 溢爆） | **第 2 顺位** |
| **M3.3**（A5 `PIPE_S` 原子 + `SSBuffer` 广播） | Triton-Ascend + AscendNPU-IR | **战略级（解锁 MoE / 动态队列 / 非规则算子）** | Attention 不依赖（M2.2 替代），通用生态必需 | **第 2 顺位（已合社区方向）** |
| **M3.4**（Autotune Key & 小块保护） | Triton-Ascend Runtime/Heuristic | 广（全算子变长调度） | 中高（防 `+20%` 与 `-35%~50%` 负优化） | **第 3 顺位** |
