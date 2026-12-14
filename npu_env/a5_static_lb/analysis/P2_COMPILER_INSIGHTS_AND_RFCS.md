# Ascend A5（`dav-3510`）底层编译器深度洞察与 M3.1–M3.5 RFC 工程包

> **文档定位**：P2 阶段深挖技术交付物——把本项目在 `flex_study`、`a5_lb_experiments`、`a5_static_lb`、`ub-retest` 与 `Gate 0` 中沉淀的真实 A5 硬件规律、**逐行 BiShengIR / `.ttadapter` 诊断铁证**与 **`torch_npu._inductor` 源码分析**，提炼为 **5 项面向 `triton-ascend` / `AscendNPU-IR (BiShengIR)` 底座团队的可直接立案 RFC 与 Day-1 复现矩阵**。  
> **硬件与范围红线**：**仅面向 Ascend A5（`Ascend950PR_9579` / `950DT`，架构版本 `dav-3510` / `__NPU_ARCH__=3510`）**；严禁套用 Atlas A2/A3（`2201`）的旧约束；实机基线固定 **CANN `9.1.0`**。  
> **交叉文档**：跨 Agent 事实基线见 [`GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md`](./GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md)；长期总规划见 [`COMPILER_LB_MASTER_PLAN.md`](./COMPILER_LB_MASTER_PLAN.md)；总部决策提案见 [`HQ_LEADERSHIP_PROPOSAL.md`](./HQ_LEADERSHIP_PROPOSAL.md)。

---

## 一、A5（`dav-3510`）硬件真相基线 & 编译器 Target 元数据异常

### 1.1 A5 真实硬件能力表（清理 A2/A3 旧认知）

| 硬件维度 | A2/A3（`2201`）旧认知 | **Ascend A5（`dav-3510`）真实硬件能力** | 一手证据与架构意义 |
| :--- | :--- | :--- | :--- |
| **AIC ↔ AIV 核组通信** | 核间控制与数据必须绕 GM/L2 | **新增 3 KiB 片上 `SSBuffer`（`__ssbuf__`，基址 `0`）**，原生支持 `1 AIC : 1 AIV` 与 `1 AIC : 2 AIV` 片上标量/控制 Ring FIFO | 容器 `/usr/local/Ascend/cann/include/pto/npu/a5/TPush.hpp:331`（`pushVec2CtrlFiFo`）；不再为传动态标量绕 GM |
| **AIC ↔ AIV 同步粒度** | 核间同步易阻塞计算流水 | **`CrossCoreSetFlag` Mode 4** 支持 AIC 与单个 AIV0/AIV1 点对点同步（`flagId 0–31`），支持 **`PIPE_S` 单流水线**（等待 `PIPE_S` 不阻塞 `PIPE_M/V/FIX`） | 核组内部传递动态任务号可做到不打断 Cube/Vector 主计算流水 |
| **非纯 SIMT 标量原子** | 缺硬件支持或依赖软件锁 | 新增 SIMD 标量硬件原子 C API（`asc_atomic_add/cas/exch` 等，跑在 **`PIPE_S`** 上）；注意**绕过 DCache**，需配 `asc_dcci_single` + `asc_sync_data_barrier(DSB_ALL)` | 配合 `--enable-simd-simt-mix-compile`，A5 具备“无软件锁动态队列”的完整硬件原语 |
| **片上缓冲与数据通路** | `L0C/UB` 通道受限 | UB 物理 `256 KiB`（用户可用 **`248 KiB`**），L0C **`256 KiB`**，L1 **`512 KiB`**（`524,288` B，注：见下节 `L1_SIZE` DLTI 差异），新增 **`L0C -> UB`**（`PIPE_FIX`, `128 B/cycle`）与 **`UB <-> L1`**（`PIPE_MTE1/MTE3`, `128 B/cycle`） | UB 与 L0C 是 `128×128` 融合算子最紧的硬件红线，任何冗余中间张量物化都极易溢爆 |
| **双 Die L2 拓扑** | 单池均匀假设 | **128 MiB 双 Die 共享 L2**（物理核 **`0–13` / `14–27`** 半区亲和）；TDP 功耗墙下带宽/跨 Die 流量直接影响实际持续核频 | M1.2 R2 实测仅凭 `H_kv` 半区亲和就把 `aic_mte2` 压低 `3–10 pp`、长序列核频抬高 `+72 ~ +136 MHz` |

### 1.2 从 BiShengIR 诊断 Dump 捕获的 `dlti.target_system_spec` 异常线索

在 [`f128_window_maskout_off.log`（第 511 行）](../../torch_npu_post11/results/ub-retest/diagnostics/f128_window_maskout_off.log#L511) 中，BiShengIR (`triton-ascend 3.2.2`) 打印的真实 DLTI 设备描述为：

```mlir
module attributes {
  dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<
    #dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>,
    #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>,
    #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>,
    #dlti.dl_entry<"UB_SIZE", 2031616 : i32>,        // = 248 KiB
    #dlti.dl_entry<"L1_SIZE", 4194304 : i32>,        // = 512 KiB
    #dlti.dl_entry<"L0A_SIZE", 524288 : i32>,
    #dlti.dl_entry<"L0B_SIZE", 524288 : i32>,
    #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>,       // = 256 KiB
    #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>,
    #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>,
    #dlti.dl_entry<"ARCH", "dav-c310">>>,
  hacc.target = #hacc.target<"Ascend950PR_9579">, ...
}
```

> **架构提示**：外层 `hacc.target` 标注为 `Ascend950PR_9579`，但 `dlti.target_system_spec` 内部 `ARCH` 仍写着 `"dav-c310"`；而华为官方最新 `Ascend950PR` 文档架构代号已规范为 `dav-3510`。底座团队核查 `triton-ascend 3.2.2` vs `3.6.0.post2` 时应重点审计 target descriptor 是否存在新旧架构代号混用、导致某些 `3510` 专属 Pass（如 `SSBuffer` / `PIPE_S` 同步 / `sub-block` 规则）未正确激活。

---

## 二、Ascend A5 vs NVIDIA Hopper/Blackwell：为什么必须建「双范式编译器」

结合 [`05_npu_a5_synthesis_and_roadmap.md`](../../../research/complex_mask_load_balancing/05_npu_a5_synthesis_and_roadmap.md) 的跨架构研究与本项目实测，A5 相对于百核 GPU 有 **4 个决定性物理差异**：

1. **核心数少 5×，波次与长尾放大 5×**：A5 只有 **28 个 Cube 核组**（vs H100 132 SM / B200 148 SM），这意味着：① `32 % 28 = 4` 的波次量化和 `KV0` 单点长尾比 GPU 更致命；② 反过来，**28 个核意味着整个调度表只有 28 行 CSR 偏移**，设备端确定性规划极其轻量（实测仅 `5.6–15.5 µs`）。
2. **1:2 分离式 CV 架构要求 `sub-block` 正常切分**：正常情况下 1 个 Cube + 2 个 Vector 协作时，每个 Vector 核只扛半块（`64×128`），UB 压力减半。一旦 `[hivm-bind-sub-block]` 失败回退（`revert`），UB 占用瞬间翻倍，直接把原本合乎预算的算子推下 `248 KiB` 悬崖。
3. **双 Die 共享 L2 + TDP 功耗墙对跨 Die 流量极度敏感**：H100 无需手动区分布局即可跑高频率；而 A5 在 `L=52K` 功耗墙下，如果像默认全局调度那样跨 `0–13 / 14–27` 半区打散 `H_kv`，不仅 `aic_mte2` 飙升，还会拖低持续核频 `72–136 MHz`。
4. **物理分层的独立片上存储（UB `248 KiB` / L0C `256 KiB` 不可互换）**：CUDA 上多占点寄存器或 SMEM 往往只是降占用率（occupancy）仍可运行；而 A5 上多物化 1 张 `128×128×fp32/i64` 缓冲就会直接在编译期报 `ub overflow` 或 `cc overflow` **硬失败（`NoValidChoicesError`）**。

**双范式协同结论**：
- **范式 A（`torch_npu._inductor` 设备端双 Die 确定性规划）** → 服务 **Attention / 静态可预知稀疏图**（0 原子竞争、0 `DSB_ALL`、原生锁双 Die、天然支撑热点 Stream-K 切分与 ACL Graph）。
- **范式 B（`triton-ascend / AscendNPU-IR` `PIPE_S` 标量原子 + `SSBuffer` 动态调度）** → 服务 **MoE 动态路由 / 早停 / 变长不可预知算子**（即使将来 M3.3 修通，也不应拿它去硬替 Attention 的范式 A）。

---

## 三、5 项底层编译器 RFC 详单（附逐行 IR 铁证与修复蓝图）

### RFC-M3.1：跨顺序循环的 Fixpipe / L0C 生命周期合并与 CV 软流水衔接

- **目标模块**：`AscendNPU-IR` / BiShengIR HIVM `PlanMemory`、`PlanL0C` 与 CV 流水调度 Pass
- **实机与诊断 IR 铁证**：
  1. **Fwd 多段循环 CV 断流**：[`m12_m13_round1_analysis.md`](./m12_m13_round1_analysis.md) 与 [`m13_swa_r2_report.md`](./m13_swa_r2_report.md) 实证，把仅 9–10 块的 SWA 窗口拆成 3 段（`G=0`）或 4 段（`G=16`）顺序 `scf.for` 循环后，`fwd` 分别稳定退步 **`+28.3%`** 与 **`+51.8% ~ +52.9%`**；收拢回单循环恢复 `inter_cache_num=2, intra_cache_num=3` 后，`L52000_W2048_G16` 的 `fwd MFU` 立刻从 **`43.89%` 跳升至 `57.27%`（`+13.38 pp`，单核省 `1,214 µs`）**。
  2. **Bwd 多路累加触发 L0C (`cc`) `384.0 KiB > 256.0 KiB` 溢爆**：在 [`b128_text_image_maskout_off.log`](../../torch_npu_post11/results/ub-retest/diagnostics/b128_text_image_maskout_off.log#L867-L1211)（`L48753`）中，`flex_attention_backward` 在 `128×128` 下同时挂载 **32 个 `hivm.tightly_coupled_buffer<0..31>`**：
     - 反向主循环内多个 **`memref<2x128x128xf32, #hivm.address_space<ub>>`**（每份双缓冲占 **`128 KiB`**）与 **`memref<2x8x8x16x16xbf16, #hivm.address_space<cbuf>>`** 并存；
     - 多个 **`hivm.hir.mmadL1 {hivm.remain_in_l0c}`**（如 L1167、L1986）将多份中间结果锁在 `L0C` 中未及时合并生命周期，最终在 L48753 报错：
       `error: cc overflow, requires 3145728 bits while 2097152 bits available!`（**`384.0 KiB > 256.0 KiB`**）。
  3. **M1.2/M1.3 Bwd 实测验证**（`2fc67c6`）：`dkdv` / `dq` 只要存在 2 段以上顺序循环累加同一组输出，HIVM 即重复分配 Fixpipe UB staging buffer 直接溢爆 `248 KiB`；收拢为 1 个循环后 UB 立刻回落并解锁 `multibuffer=True`（使 `4K dkdv` 冲上 `86.76% MFU`）。
- **编译器根因**：`PlanMemory` / `PlanL0C` 未能识别跨互斥顺序循环或共用同一个 SSA `iter_arg` 输出矩阵的缓冲区生命周期等价性，同时也缺少跨连续 `scf.for` 边界的 `inter_cache_num` prologue/epilogue 流水衔接。
- **工程改造建议**：
  1. 在 `hivm-plan-memory` 中对“写入同一个最终累加输出且执行期不重叠的顺序 `scf.for`”合并 Fixpipe UB staging 与 L0C `remain_in_l0c` 缓冲槽位；
  2. 为相邻 `scf.for` 提供循环边界 CV 流水衔接（Prefetch Chaining），或支持轻量 `if/loop` 融合，消除 `full + partial` 分段时 2 次流水排空损耗。

---

### RFC-M3.2：`TritonToLinalg` / HIVM「三重放大 UB 溢爆」根治（`358–512.5 KiB > 248 KiB`）

- **目标模块**：`triton-ascend` `TritonToLinalg` + BiShengIR UB 优化与类型提升 Pass
- **实机量化清单**：
  - `old_failures.json` (`post8`): `b128x128_text_image` UB **`512.5 KiB`**；`b128x128_window` UB **`448.5625 KiB`**；
  - `summary.json` (`post11`): `f128_window` `forward_0` UB **`358.0625 KiB` (`2,933,248 bits > 2,031,616 bits`)**；
  - `B12_ANALYSIS_HANDOFF.md`: `post11` `L=1024` 显式 split/reduce UB **`312.75 KiB > 248.0 KiB`**。
- **逐行 BiShengIR 铁证解剖（为什么 `f128_window` 简单的滑动窗口会在 UB 里暴涨到 `358 KiB`？）**：
  在 [`f128_window_maskout_off.log` 第 656–680 行](../../torch_npu_post11/results/ub-retest/diagnostics/f128_window_maskout_off.log#L656-L680) 中，一个简简单单的 `(q >= k) & (q - k <= window_size)` 在 BiShengIR 里触发了 **三重内存放大陷阱**：

```mlir
// 1) 1D->2D 显式广播物化 (128x128xi32 = 64 KiB)
%85 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
        ins(%arg22 : tensor<1x128xi32>) outs(%37 : tensor<128x128xi32>) broadcast_dims = [0]
%88 = hivm.hir.vsub ins(%expanded_8, %arg22 : tensor<128x1xi32>, tensor<1x128xi32>)
        outs(%37 : tensor<128x128xi32>) broadcast = [0, 1] -> tensor<128x128xi32>

// 2) 【致命陷阱 1】标量参数 window_size 是 i64，编译器竟把整张 128x128 差值矩阵拓宽为 i64 (= 128 KiB UB!)
%90 = hivm.hir.vcast {enable_overflow = true, ...}
        ins(%88 : tensor<128x128xi32>) outs(%89 : tensor<128x128xi64>) -> tensor<128x128xi64>
%91 = memref.load %reinterpret_cast_9[%c0] : memref<1xi64, strided<[1]>>
%92 = hivm.hir.vcmp ins(%90, %91 : tensor<128x128xi64>, i64) outs(%86 : tensor<128x128xi1>) compare_mode = <le>

// 3) 【致命陷阱 2】掩码选择之后又用 2D vbrc 广播一个整型常量 0x7fffffff (+64 KiB UB!)
%97 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
        ins(%c2147483647_i32 : i32) outs(%37 : tensor<128x128xi32>) -> tensor<128x128xi32>
%98 = hivm.hir.vand ins(%96, %97 : tensor<128x128xi32>, tensor<128x128xi32>) outs(%37 : tensor<128x128xi32>)
```

  更致命的是第 497 行：**`[hivm-bind-sub-block] revert triton_flex_attention_mix_aiv: bubble-up or verification failed`**（贯穿全部 10 组候选配置）！这导致原本该分摊到 2 个 AIV 核上的 `64×128` 直接失效、整张 **`128×128`** 压在单个 AIV 上，使上述所有 `i64`（128 KiB）和 `f32`/`i32`（64 KiB）UB 缓冲直接 **×2 翻倍**，叠出 `358.0625 KiB` 溢出！

- **3 步精准编译器改造方案**：
  1. **Scalar-Narrowing Before 2D Broadcast（标量比对降位宽）**：当 `2D i32` 张量与标量 `i64` 做 `cmp`（如 `q - k <= W_i64`）时，将 `i64` 标量截断/钳位并下沉为 `i32` 标量比较，严禁把整个 `128×128` 2D 张量 `vcast` 成 `128 KiB` 的 `i64`；
  2. **1D-Broadcast Expression Strip-Mining（分条求值 + Bool 紧缩）**：将由 `1D` 向量构造的 `mask_mod` / `score_mod` 比较表达式按小条（如 `16×128` 或 `32×128`）求值并紧缩为 `i1` / 位图，把峰值 UB 从 `128–256 KiB` 压至 `<= 16–32 KiB`；
  3. **Scalar-Vector Intrinsic Folding**：`vand(x, cst_i32)` 直接使用标量-向量指令形式，消灭冗余的 2D `vbrc %c2147483647_i32`（立省 64 KiB UB）。

---

### RFC-M3.3：A5 `PIPE_S` 标量硬件原子 Lowering 与 `SplitMixKernel` `SSBuffer` 核组广播

- **目标模块**：`Ascend/triton-ascend`（`LoadStoreConverter.cpp` / `AtomicRMWConverter` / `AtomicCASConverter` / `SSBuffer`）+ `Ascend/AscendNPU-IR`（`hivm-split-mix-kernel` / `SyncSolver`）
- **逐行 `.ttadapter` 铁证（为什么 Stage 0 Vector 28 核 `256` 任务会重 27、漏 27？）**：
  在 [`claim_tasks.ttadapter`（第 11–16 行）](../../a5_lb_experiments/results/run-20261125T150452Z-UZvrS9/triton-cache/w-Rb66jIcL-hql24-e53NdT1lhHfBlwTuDNu8HCD0aU/claim_tasks.ttadapter#L11-L16) 中，`triton-ascend 3.2.2` 对 `tl.atomic_add(Cursor, 1)` 生成的 IR 如下：

```mlir
%alloc = memref.alloc() : memref<1xi32>
memref.copy %reinterpret_cast, %alloc : memref<1xi32, strided<[1]>> to memref<1xi32>   // ① 先非原子拷贝 GM 旧值
%2 = bufferization.to_tensor %alloc restrict writable : memref<1xi32>
hivm.hir.store ins(%1 : tensor<1xi32>) outs(%reinterpret_cast : ...) atomic = <add>   // ② 再执行无返回的原子加
%extracted = tensor.extract %2[%c0] : tensor<1xi32>                                   // ③ 返回的是①的陈旧拷贝！
```

  叠加 **Gate 0 双版本（`3.2.2` vs `3.6.0.post2`）5 探针完整对比**（详情见 [`GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md`](./GATE0_A5_ATOMICS_AND_CV_SYNC_FINDINGS.md#L41-L50)）：
  - `cas_vec` / `cas_simt`：两版本全被回退为 `memref.copy + linalg.generic`，并用有序 `hivm.hir.sync_block_lock` 包住整个 `scf.while` → **28 核完全串行排队**；
  - `cas_mix`：`3.2.2` `SyncSolverIRTranslator.cpp:436` 崩溃；`3.6.0.post2` 下 `mix_aic` 在循环内读未初始化 `cbuf` `%2[%c0]`，与 `mix_aiv` 失步（精确命中 **`AscendNPU-IR` Issue #1010**）；
  - `xchg_lock` (`3.6.0.post2`)：`hivm.hir.load` 排到 `sync_block_lock {unordered}` 之前且锁入 `scf.while/if`，互斥语义失效；
  - `add_masked` (`3.6.0.post2`)：触发 `needsReturnValueLock` 把有序锁直接插进 `scf.while`（死锁 IR）且 `bishengir-compile` 报 `srcMemRefType is NULL` 崩溃；
  - `--pure-simt` (`3.6.0.post2`)：发出 `llvm.hivm.atom.*.G.s32` 但将 `tl.dot` 降级为标量 `fmuladd`。

- **Before → After 编译器改造蓝图**：
  - **改造 A（`triton-ascend` `AtomicRMW/CASConverter` on `dav-3510`）**：
    - 当目标为 `3510` 且为标量/1-element 原子返回旧值场景时，直接下沉为 **A5 `PIPE_S` 硬件标量原子（`asc_atomic_add/cas/exch` + `dcci` + `DSB_ALL`）**（对照 `cann/asc-devkit` PR #3041），彻底不再拆成“先 `memref.copy` 再 `hivm.hir.store atomic`”或插入 `hivm.hir.sync_block_lock`。
  - **改造 B（`AscendNPU-IR` `hivm-split-mix-kernel` 核组控制广播，对齐 PR #1865 & MR #5280/5297）**：
    - Before（现状）：`SplitMixKernel` 删除 Vector 写者后留下一块无写者 `cbuf` 给 `mix_aic` 读取（Issue #1010）；
    - After（目标）：识别 `scf.while` / `scf.if` 内由单 Leader `AIV0` 产出的标量控制值（`tid`、`keep_going`），自动分配 **`__ssbuf__`（3 KiB）Ring 槽位** 并插入 **Mode 4 `PIPE_S` 核间到达/等待（`asc_sync_intra_arrive/wait`）** 广播给同核组 `AIC` 与 `AIV1`（与 CANN `TPush.hpp:331` 同构），**零 GM 往返、零 `PIPE_M/V` 阻塞**。
  - **改造 C（`CrossCoreGSS` 校验）**：严禁向 `scf.while` 内部插入有序 `sync_block_lock`（编译期直接报错或走硬件原子路径）。

---

### RFC-M3.4：Shape-Aware 模板配置生成、编译旋钮契约与「双 Die 网格亲和原语」

- **目标模块**：`torch_npu._inductor` 配置生成器 + `triton-ascend` Autotune / Launch Mapping
- **源码与实机证据**：
  1. **Shape-Blind 配置生成器与固定 Autotune 盲区**：
     - 捕获到的 [`source_flex_attention_config_generator.py:70`](../../torch_npu_post11/results/ub-retest/source_flex_attention_config_generator.py#L70) docstring 明写着：`"""Generate block tiling candidates without shape or dtype dependencies."""`；
     - [`source_flexattention_template.py:12-49`](../../torch_npu_post11/results/source_flexattention_template.py#L12-L49) 硬编码 `_FWD_COMPILE_OPTIONS` 开启 `"set_workspace_multibuffer": 4, "multibuffer": True, "intra_cache_num": 3, "inter_cache_num": 2`，一旦与任意 `score_mod`/`mask_mod` 叠加立即撑爆 UB；而反向仍残留每块 `tl.atomic_add`（L1304–1522）；
     - [`m13_swa_r2_report.md` §3.2](m13_swa_r2_report.md#L52) 实测：`swa_m11` 因 `key=["HEAD_DIM"]` 缺少序列长度分桶，在 `L1024_W170` 缓存 `BLOCK_N=64` 后直接毒化 `L4096_W1024` 令 `dq` 慢 **`+20%`**（`171–185 → 215.5–220.9 µs`）；
     - [`bench_b64_dkdv.py`](../bench_b64_dkdv.py) 实测：`64×64` 小块强开全多缓冲（`L0C="no-limit" + inter=2, intra=3`）因同步气泡暴涨比基准慢 **`35%–50%`**；而 `NK_128 × H_kv <= 32` 时 **`128×64`（`multibuffer=True, no-l0c, intra=1`）** 在 `L=512` 快 `29.2%`、`L=1024` 快 `4.0%`。
- **改造建议**：
  1. **引入 `SEQ_BUCKET` 与 `NK_128 * H_kv` 占用度分档**进模板/编译器默认 Heuristic；
  2. **小 Tile 多缓冲保护门禁**：在 BiShengIR 自动多缓冲策略中按单 Tile 计算量（`M*N`）与迭代深度设下限阈值，小块禁止自动提升 `inter_cache_num >= 2` 与 `set_workspace_multibuffer`；
  3. **将「双 Die（`0–13` / `14–27`）Group-Affinity Grid Swizzle」下沉为编译器/运行时标准Launch 选项**（如 `group_affinity="dual_die"`），由编译器/NPU Runtime 自动按 `kv_head` / `group` 映射到左右半区，不再强迫每个手写算子写一套蛇形映射公式。

---

### RFC-M3.5：BiShengIR `hivm-bind-sub-block` Bubble-Up 修复与 `scf.if` 尾写回 `sync_block`/CSE 竞态消除

- **目标模块**：BiShengIR `hivm-bind-sub-block`、`CVSeparation` 同步插入 Pass 与 `CSE/Bufferize`
- **实机与诊断 IR 证据**：
  1. **`hivm-bind-sub-block` 频繁 `revert` 导致 UB 隐式翻倍**：
     - 现象 1：[`f128_window_maskout_off.log:497`](../../torch_npu_post11/results/ub-retest/diagnostics/f128_window_maskout_off.log#L497) 全 10 个候选均触发 `[hivm-bind-sub-block] revert triton_flex_attention_mix_aiv: bubble-up or verification failed`，直接放任单 AIV 扛全量 2D UB 缓冲导致 `358 KiB` 溢爆；
     - 现象 2（M1.2/M1.3，`2fc67c6`）：对 `(384, 128)` 静态表仅使用运行时偏移 `tl.make_block_ptr(..., boundary_check=(0,1))` 时，同样触发 `hivm-bind-sub-block revert`（`482.5 KiB` UB 溢爆），改成直接 2D 指针算术立即恢复。
  2. **`scf.if` 尾写回 `sync_block_set` 错位 + CSE 原地 bufferization 数值竞态**：
     - 在 `_swa_m12_causal_dkdv_kernel` 循环后用运行时 `if out_mode == 1:` 切换写 `partial_dv` vs `dv` 时，BiShengIR 在 `scf.if` 之前插入 `sync_block_set`，配合 CSE 将累加结果原地 bufferize 进同一 `%alloc` 槽位，导致 Split-Q `dv` 非确定性损坏（改为 `tl.constexpr` 直线写回或 `tl.where` 无分支指针后彻底消失）。
     - 另注：双通道融合 `_swa_m13_dkdv_kernel` 分配到 `sync_block flag = 1..12` 时，Channel A `dk` 在 `flag=8` 出现 ~5% 压力测试偶发 NaN，单通道不复现（[`m13_swa_r2_report.md` §二](m13_swa_r2_report.md#L28)）。
- **改造建议**：
  1. 完善 `hivm-bind-sub-block` 对 runtime-offset 2D `make_tensor_ptr` 及复杂 broadcast 树的 bubble-up 切分规则；在无法切分时发出明确诊断并允许降维调度而不是静默翻倍爆 UB；
  2. 在 CV 分离同步插入与 CSE bufferization 中校验跨 `scf.if` 控制流的 `sync_block_set/wait` 支配域与别名独立性，并将 `flag >= 8` 双通道融合内核纳入持续回归测试。

---

## 四、给底座编译器团队的 Day-1 复现与验证矩阵

下表把 **5 项 RFC 全部锚定到本仓已有脚本/日志与可机读验收不变量**，底座团队拿到即可在第 1 天复现并写进 CI 回归：

| RFC 编号 | 本仓直接复现入口 / 诊断产物 | 关键失败标志（Before） | 改造后 Pass/实机验收标准（After） |
| :--- | :--- | :--- | :--- |
| **M3.1** | [`b128_text_image_maskout_off.log`](../../torch_npu_post11/results/ub-retest/diagnostics/b128_text_image_maskout_off.log#L48753)<br>+ [`swa_m13_sink.py`](../swa_m13_sink.py)（对比 R1 多段 vs R2 单段） | `cc overflow: 3145728 > 2097152 bits`（`384 KiB`）；多段循环 Fwd 慢 `+28%~+59%` | 2 段顺序循环（`full + partial`）共享 Fixpipe UB/L0C 槽位，`cc <= 256 KiB, ub <= 248 KiB`，Fwd MFU 与单循环差 `< 3%` |
| **M3.2** | [`f128_window_maskout_off.log`](../../torch_npu_post11/results/ub-retest/diagnostics/f128_window_maskout_off.log#L656-L680)<br>+ [`old_failures.json`](../../torch_npu_post11/results/ub-retest/old_failures.json) | `vcast i32->i64 (128 KiB)` + `vbrc c2147483647 (64 KiB)` + `ub overflow 358–512.5 KiB` | `128×128` 2D 广播比较无全张量 `i64` 拓宽，mask 子图峰值 UB `<= 32 KiB`，`mask_out_off` 编译通过 |
| **M3.3** | [`probe_gate0_atomics.py`](../../a5_lb_experiments/probe_gate0_atomics.py)（`--phase ir --compile-only` + `--phase run`）<br>+ [`claim_tasks.ttadapter`](../../a5_lb_experiments/results/run-20261125T150452Z-UZvrS9/triton-cache/w-Rb66jIcL-hql24-e53NdT1lhHfBlwTuDNu8HCD0aU/claim_tasks.ttadapter) | `.ttadapter` 含 `memref.copy` 或 `sync_block_lock`；`cas_mix` 读未初始化 `cbuf`；28 核 `claims != Counter(range(256))` | 零 `sync_block_lock`，下沉 `PIPE_S` 硬件原子 + `SSBuffer` Mode 4 广播；`cas_vec/cas_mix/xchg_lock/add_masked` 28 核 500 轮 0 重 0 漏 `dot_exact=True` |
| **M3.4** | [`bench_b64_dkdv.py`](../bench_b64_dkdv.py) + `bench_m13.py` 跨长度串行回放 | `64×64` 全多缓冲慢 `35%–50%`；`key=["HEAD_DIM"]` 错用缓存令 4K `dq` 慢 `+20%` | 默认带长度/占用分档 Heuristic；小块禁用 workspace/L0C 跨核多缓冲；支持 `dual_die` group affinity swizzle |
| **M3.5** | [`f128_window_maskout_off.log:497`](../../torch_npu_post11/results/ub-retest/diagnostics/f128_window_maskout_off.log#L497) + `swa_m12_causal.py`（`out_mode` 分支变体） | `[hivm-bind-sub-block] revert`；`scf.if` 尾写回 `repeat_equal=False`；双通道 `flag=8` NaN | `make_block_ptr` 动态偏移无 revert；`scf.if` 尾写回与 `flag >= 8` 融合内核连续 20 轮 0 误差、100% 逐位确定 |
