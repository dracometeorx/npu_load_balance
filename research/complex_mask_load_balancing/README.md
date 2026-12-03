# 复杂 Mask 下 Attention 内核负载均衡调研报告（NVIDIA 工业界与学术界）

> **调研范围**：聚焦于复杂/稀疏/动态 Attention Mask（如 Causal、Varlen/Document Packing、Sliding Window + Attention Sink、Multimodal Text/Image、Video Spatio-Temporal、Block-Sparse 等）场景下，**单芯片多计算单元（GPU SM / NPU AICore）核间负载均衡**的 NVIDIA 工业界方案与学术界前沿论文（覆盖至 2026 年最新成果），并结合跨卡 Context Parallelism（CP）中可迁移至片内核间调度的算法，最终映射至本项目 **Ascend 950PR (A5) NPU** 的实测瓶颈与优化路线。

---

## 目录导航

| 文档 | 核心内容 | 适合解决什么问题 |
|---|---|---|
| [01_problem_taxonomy.md](./01_problem_taxonomy.md) | **问题本质与五维分类体系** | 厘清复杂 Mask 导致核间失衡的 6 大根源、前/反向不对称性，以及“均衡性—局部性—调度开销”三难权衡 |
| [02_nvidia_industrial_stack.md](./02_nvidia_industrial_stack.md) | **NVIDIA 工业界方案深度拆解** | 精读 FlashAttention-2/3/4、Hopper Persistent Scheduler、Blackwell CLC、CUTLASS FMHA、cuDNN、FlexAttention+FA4、Stream-K 及 GPU 自旋锁与确定性权衡 |
| [03_academic_kernel_schedulers.md](./03_academic_kernel_schedulers.md) | **学术界核内（Inter-SM）调度论文精读** | 精读 LeanAttention、FlashInfer、FlashMLA、POD-Attention、FlashMask/FlashMask-3、Tessera、AttentionEngine、NSA/MSA |
| [04_distributed_and_transferable_algorithms.md](./04_distributed_and_transferable_algorithms.md) | **跨卡复杂 Mask 调度与可迁移算法** | 提炼 Striped/ZigZag、DistFlashAttn、WLB-LLM、MagiAttention Dispatch Solver、FlashMask-3 HCC-IPO、FVAttn 中可下沉到多核的算法 |
| [05_npu_a5_synthesis_and_roadmap.md](./05_npu_a5_synthesis_and_roadmap.md) | **Ascend A5 NPU 架构映射与落地路线图** | 将调研成果逐一对应到本项目 `STUDY.md` 与 `B12_RESEARCH_ANALYSIS.md` 的实测痛点，给出分阶段工程方案 |
| [references.md](./references.md) | **完整参考文献索引** | 汇总全部 20+ 篇核心论文、技术博客、arXiv 编号与开源代码入口 |

---

## 核心执行摘要（Executive Summary）

### 1. 行业演进主线：从“静态均匀网格”到“软硬协同的细粒度解耦调度”

过去三年（2023–2026），NVIDIA 与学术界围绕复杂 Mask 下的 Attention 核间负载均衡，经历了清晰的三代演进：

```mermaid
flowchart LR
    G1["第一代: 静态几何重排 (FA2 逆序遍历 / Striped / ZigZag)"] --> G2["第二代: 软件持久化与细粒度切分 (FA3 Dynamic Persistent / Stream-K / LeanAttention / FlashInfer)"]
    G2 --> G3["第三代: 硬件动态调度与逻辑-物理完全解耦 (Blackwell CLC / FA4 L2-Aware LPT / Tessera / FlashMask-3)"]
```

### 2. 五大关键共识（Key Findings）

1. **只做“整任务装箱（Whole-Task Packing）”存在不可逾越的下界**：
   - 当 Mask 存在**列热点**（如 Attention Sink / Prefix LM / Multimodal Image 块在反向 `dK/dV` 中被所有后续 Q 块访问）或 **GQA 导致 `H_kv` 极小**时，单个 KV 块的任务权重可远超其余块的均值（本项目实测 `window_sink` 中 `KV0` 权重从 `3` 跃升至 `8`，导致不拆分的 Mojo tasklist 仍存在 `max/mean = 1.91` 的硬下界）。
   - 工业界与学术界的一致解法是 **Work-Centric 拆分（Split-KV / Split-Q / Stream-K）**：如 **LeanAttention**（利用 Online Softmax 结合律）、**FlashInfer**（无原子确定性切分 + 归约）、**FlashMLA**（动态 Split-KV 规划），在必要时将超重任务沿归约维拆给多核，再做受控归约。
2. **调度时机决定端到端生死：Host 规划必须可摊销，否则必须下沉到 Device 或硬件**：
   - 学术界（**FlashInfer**、**FlashMLA**）与本项目实测（`STUDY.md` 中 Host D2H+CPU 装箱耗时 `0.4–0.6 ms`，在 `K=1` 新鲜 Mask 下反而比 Round-Robin 慢 `5–22%`）共同证明：**带设备到主机同步（D2H）的 CPU 规划器只适合 Mask 跨层复用的场景**。
   - 对于每步/每层变化的动态 Mask，现代方案走向三条路径：① **硬件动态窃取**（NVIDIA Blackwell **CLC**，零软件原子开销）；② **设备端无同步动态队列**（FA3 `DynamicPersistentTileScheduler` 原子计数器工作窃取）；③ **设备端确定性前缀和 + 闭式映射**（Prefix-Sum + `divmod`，彻底消除 D2H 与运行期竞争）。
3. **纯粹追求计算均衡会破坏 L2/片上存储局部性**：
   - **FlashAttention-4 (2026)** 明确指出，全局 LPT（Longest-Processing-Time-First）排序虽然能压低 Makespan，但会随机跳跃不同 Batch/Head 导致 L2 Cache 抖动（Thrashing）。因此 FA4 提出了 **L2-Constrained LPT**——按 KV 工作集大小把 Head 划分为 L2 友好分区，仅在分区内按降序重任务优先遍历。
   - 类似思想在分布式端表现为 **FlashMask-3 (2026)** 的 **HCC-IPO**（在允许 $\epsilon$ 负载容差内做两两交换，大幅压缩通信/访存开销）。
4. **复杂动态块稀疏的根本矛盾在于“逻辑 Mask 粒度”与“物理 Tile 粒度”强耦合**：
   - 本项目实测发现，在 `128×128` 物理 Tile 下给 `window` 加 4 个 sink token，有效计算位置仅增 `+1.3%–2.1%`，非空块面积却暴涨 `+23.8%`，有效密度 `E/E_tile` 骤降至 `0.385`。
   - **Tessera (2026, arXiv:2609.25869)** 提出将**逻辑块与物理执行 Tile 彻底解耦**（对稀疏/异构逻辑块按硬件特性进行 Retain / Combine / Subdivide），而 **FlashMask (2024/2026)** 利用 $O(N)$ **列式区间边界表示**直接在微内核层面跳过无效区间、消除 `full/partial` 双循环切换损耗。
5. **规划与执行解耦是消除宿主机 Launch 瓶颈（兼容静态图 / CUDA Graph / ACL Graph）的前提**：
   - **FlashInfer (MLSys 2025)** 将“动态工作计划生成（Plan）”与“固定形状内核执行（Run）”彻底分离，使动态变长与复杂稀疏 Attention 能够无缝跑在静态 CUDAGraph 内——这对我们项目中短序列 `ready` 阶段宿主机开销占比高达 `60%–85%` 的问题具有直接指导意义。

---

## 全景技术对比总表（NVIDIA 工业界 & 学术界代表方案）

| 代表系统 / 论文 | 来源 / 年份 | 调度层级 | 调度时机 | 调度粒度 | 掩码表示 | 负载均衡核心机制 | 局部性 / 确定性处理 | 对 Ascend A5 的借鉴度 |
|---|---|---|---|---|---|---|---|---|
| **FlashAttention-2** | Dao / ICLR'24 | Inter-SM | 编译/静态 | Whole Q-tile (Fwd) / KV-tile (Bwd) | 解析 Causal | 序列并行 + 逆序块遍历 + Bwd dQ `atomicAdd` | 天然连续访问；dQ 原子非确定性 | ★★★ |
| **FlashAttention-3** | Shah et al. / NeurIPS'24 | Inter-SM | Kernel 内动态 | Whole Tile | Causal / Varlen | Persistent Kernel + 原子工作窃取队列 + Warp 专化 | 异步 TMA 隐藏序幕/尾声 | ★★★★ |
| **FlashAttention-4** | Zadouri et al. / 2026 | Inter-SM | 静态重排 + 动态 | Whole Tile (+ 2-CTA MMA) | Causal / Varlen / Flex BlockMask | **L2-Aware LPT** + 虚拟批重排 + Blackwell **CLC** | L2 分区约束 + `dq_write_order` 确定性 | ★★★★★ |
| **Blackwell CLC / CUTLASS FMHA** | NVIDIA / 2025–26 | Inter-SM | 硬件动态 | Cluster / CTA Tile | 通用 / Block-Sparse | 硬件 `try_cancel` 异步工作窃取，零全局原子锁 | 硬件级消除 CTA Drift | ★★★（缺硬件对应，但可参考逻辑） |
| **FlexAttention + FA4** | PyTorch / 2024–26 | Inter-SM | 预处理 + 动态 | Sparse Block Tile | BSR `BlockMask` (`full`/`partial`) | 空块跳过 + 全块免 Mask + CLC / 确定性反向调度 | 静态图编译内联 `mask_mod` | ★★★★★ |
| **Stream-K** | NVIDIA / ASPLOS'23 | Inter-SM | 静态闭式 | Sub-Tile (沿 K 维切分) | 稠密 GEMM | 按总工作量均分到 SM，跨 Tile 连续流式归约 | 仅跨边界 Tile 需归约 | ★★★★★ |
| **LeanAttention** | Microsoft / 2024 | Inter-SM | 静态闭式 | Sub-Tile (Split-KV, LeanTiles) | Decode / 长上下文 | Online Softmax 结合律 + Stream-K 均分 KV | 100% 满载消除波次量化 | ★★★★★ |
| **FlashInfer** | UW / MLSys'25 | Inter-SM | Plan(Host/Dev) + Run | Variable Chunk (Split-KV) | 统一 BSR (Paged/Prefix/Tree) | **无原子确定性 Stream-K 优先队列规划**（$\alpha l_q + \beta l_v$） | Plan/Run 分离兼容 CUDAGraph | ★★★★★ |
| **FlashMLA** | DeepSeek / 2025 | Inter-SM | Host 轻量规划 | Variable Split-KV | Paged KV Varlen | `get_mla_metadata` 动态计算每条序列 `num_splits` | 规划与执行解耦 | ★★★★ |
| **POD-Attention** | Microsoft / ASPLOS'25 | Inter-SM | 融合内核调度 | 混合 Prefill + Decode Tile | Causal + Varlen | 同核混合调度 + 受限 Split-KV 防算力/访存争抢 | 算力/带宽互补饱和 | ★★★ |
| **FlashMask / FlashMask-3** | Baidu / 2024 & 2026 | Inter-SM & Inter-GPU | 预计算 + 静态/迭代 | 列式区间 + Chunk | $O(N)$ 列区间（LTS/LTE/UTS/UTE） | 内核跳过空洞 + 跨卡 **HCC-IPO** 联合优化 | 零通信 `clip-shift-max` 局部化 | ★★★★★ |
| **Tessera** | Liu et al. / 2026 | Inter-SM | 离线查表 + 运行时映射 | **解耦物理 Tile** | 动态 Block-Sparse | Physical Mapping (Retain/Combine/Subdivide) + Task Org | 消除逻辑块与物理 Tile 错配 | ★★★★★ |
| **MagiAttention** | SandAI / 2025 | Inter-GPU (+ FFA 内核) | 运行时求解器 | `AttnSlice` / Chunk | 任意异构 Mask 集合 | **Dispatch Solver（最小堆贪心均衡）** + GroupCast/Reduce | 零冗余通信 + 多阶段掩盖 | ★★★★ |
| **FVAttn** | 2026 | Inter-GPU / Inter-Head | 运行时动态 | Head 级迁移 | Top-p 自适应稀疏 | P2P 热头迁移 + Slack-Aware 稀疏增强 | 调度开销与计算流水重叠 | ★★★ |
| **NSA / MSA** | DeepSeek'25 / MiniMax'26 | Inter-SM & 算法协同 | 算法内生 + 闭式 | GQA 组共享块 | 块稀疏索引分支 | 同组 Q 头共享 KV 选择；Prefix-Sum + `divmod` 均衡映射 | 天然消除 GQA 块碎片化 | ★★★★ |

---

## 面向本项目的“最关键三大启示”

1. **短期最立竿见影（解决 `dK/dV` 长尾 + 消除新鲜 Mask Host 同步）**：将 Mojo A5 现有的 Host-side 整任务贪心装箱演进为 **Device-side 轻量规划（Prefix-Sum + 选择性 Split-Q 仅拆分热点 KV 块如 `KV0`）**，或采用 **Persistent 原子工作窃取队列**，彻底去掉 `0.4–0.6 ms` 的 D2H 同步并打破 `KV0` 不可拆分的 `1.91×` 长尾下界。
2. **中期提升有效 MFU（解决 `E/E_tile` 密度折损与全/半块双循环损耗）**：借鉴 **Tessera** 的逻辑-物理块解耦与 **FlashMask** 的区间表示，对 `window_sink` 这类极稀疏热点列（仅 4 列有效却占满 128 列 Tile）实施细粒度逻辑拆分或独立 Sink 通道，同时统一 `full/partial` 循环结构并引入 **FA4 式 L2 约束排序**。
3. **端到端落地（解决短序列 60–85% 宿主机空档）**：借鉴 **FlashInfer** 的 Plan/Run 解耦思想，把动态 Mask 规划表作为固定形状 Tensor 输入静态捕获的执行图（ACL Graph / `torch.compile`），避免在 Python Eager 路径上逐算子发射而淹没主核微秒级优化收益。
