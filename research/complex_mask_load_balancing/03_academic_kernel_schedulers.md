# 03. 学术界核内（Single-Device / Inter-SM）复杂 Mask 负载均衡论文精读

相较于 NVIDIA 工业界强依赖 Hopper/Blackwell 专用硬件特性（如 TMA、2-CTA MMA、CLC），学术界在 2023–2026 年提出了一系列**算法驱动、软硬解耦、更易向异构加速器（如 NPU）迁移**的核内负载均衡方法。本章按两条核心技术路线进行深度精读：

1. **路线 A：细粒度任务拆分与工作中心调度（Work-Centric / Split-KV / Stream-K 派）**
2. **路线 B：稀疏掩码压缩与逻辑-物理执行解耦（Mask-Execution Decoupling 派）**

---

## 路线 A：细粒度任务拆分与工作中心调度

### 1. Flash-Decoding（Stanford, 2023）与 FlashDecoding++（`arXiv:2311.01282`）

* **背景痛点**：Decode 阶段（$L_q = 1$ 或极小）以及小 Batch、少 Head 场景下，仅沿 `(B, H_q, N_q)` 并行无法喂饱多核芯片。
* **核心机制（Split-KV）**：
  - 将单个长 KV 序列沿 $N_{kv}$ 维切分为 $S$ 个子块，分发给 $S$ 个并行计算单元独立执行局部 FlashAttention；
  - 每个子块写出局部输出 $O_s$ 与局部 Log-Sum-Exp 标量 $L_s = m_s + \log \ell_s$；
  - 轻量归约核利用数值稳定的 LSE 合并公式汇总最终输出：

    $$
    L_{\text{global}} = \operatorname{logsumexp}_{s=1}^S (L_s), \qquad O = \sum_{s=1}^S \exp(L_s - L_{\text{global}}) \, O_s
    $$
* **FlashDecoding++ 的补充优化**：引入基于统计统一最大值的异步 Softmax（消除块内同步等待）和 Flat GEMM 双缓冲优化。
* **局限**：传统固定 $S$ 的 Split-KV 对所有请求一刀切，面对变长批处理或稀疏度迥异的复杂 Mask 时仍会产生严重的核间负载不均和不必要的归约开销。

---

### 2. LeanAttention（Microsoft Research, 2024, `arXiv:2405.10480`）

* **论文全称**：*LeanAttention: Hardware-Aware Scalable Attention Mechanism for the Decode-Phase of Transformers*（Rya Sanovar et al.）
* **核心理论贡献**：形式化证明了 **Online Softmax 重缩放算子（Rescaling Operator）满足结合律（Associativity）**，从而可以将任意 KV 区间切分为独立计算的 **LeanTiles**，并在最后无损合并。
* **Stream-K 风格核间负载均衡**：
  - 直接将 NVIDIA Stream-K 的 Work-Centric 思想移植到 Attention：不给每条序列固定分配整数个 CTA，而是统计全 Batch 所有活跃 KV Tile 总数 $W = \sum_i n_i$，按 GPU 总可用 CTA 槽位数 $P$ 将 $W$ 均分，每个 CTA 领走连续的 $\approx W/P$ 个 KV Tile（允许一个 CTA 顺次做完一条短序列的尾部 + 下一条序列的头部，也允许一条超长序列横跨多个 CTA）。
  - 仅在某条序列跨越多个 CTA 时，通过宿主/片上协调机制将部分 `(O_part, m, l)` 归约到负责该序列最后一段（或主控 CTA）的位置。
* **实测效果**：在任意尴尬的上下文长度（无需对齐 SM 数量的倍数）下实现近乎 **100% 硬件占用率**，长上下文相比 FlashAttention-2 与固定 Split-KV 的 Flash-Decoding 提速数倍。
* **对复杂 Mask 的启发**：LeanAttention 处理的是变长序列的 1D 异构工作量；若把“每条序列的 KV 长度”替换为“**复杂 Mask 中每个 Q 块的非空 KV 块数**（Forward）或**每个 KV 块的非空 Q 块数**（Backward `dK/dV`）”，整套 Stream-K 切分与跨核边界归约逻辑可**原封不动地推广到任意复杂 Mask 的前向与反向**！

---

### 3. FlashInfer（UW / SGLang / vLLM, MLSys 2025, `arXiv:2501.01005`）

* **论文全称**：*FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*（Zihao Ye et al.）
* **核心痛点**：生产级推理中同时存在 Paged KV-Cache、变长 Prefill/Decode 混合、Radix Tree 共享前缀、文档掩码、块稀疏掩码，且必须同时满足两个苛刻工程要求：
  1. **严格确定性（Deterministic）**（不能用非确定性 `atomicAdd` 合并部分结果）；
  2. **兼容静态图（CUDAGraph Compatible）**（动态输入形状/掩码不能导致每次重录图）。

#### 创新一：统一的 Block-Sparse Row（BSR）抽象
FlashInfer 发现：Paged KV、Prefix Tree、Sliding Window、Ragged Varlen、Block-Sparse Mask 在物理访存模式上**全部可以统一表示为 BSR 稀疏矩阵**（行指针 `indptr` + 列索引 `indices`），从而用一套通用内核模板服务所有复杂内存/掩码拓扑。

#### 创新二：无原子确定性负载均衡调度算法（Paper Section 3.3.1, Algorithm 1）
这是目前学术界写得最清晰、最工程可落地的 **Split + Bin-Packing 混合调度算法**：

```python
# FlashInfer Algorithm 1 核心伪代码（确定性 Stream-K 风格调度）
# 输入: 每个请求/任务 i 的有效查询长度 l_q[i] 和有效 KV 长度 l_kv[i], 硬件并行单元数 P, Q 块大小 T_q
# 代价模型: cost(l_q, l_kv) = alpha * l_q + beta * l_kv  (线性建模访存+计算混合代价)

1. 计算单块最大 KV 切分上限 L_kv（基于总工作量 / P 与最小效率下限，避免切得过碎）
2. work_entries = []
   for 每个任务 i:
       # 将超长 KV 切分为若干不超过 L_kv 的子块（Split-KV）
       num_chunks = ceil(l_kv[i] / L_kv)
       for c in range(num_chunks):
           work_entries.append((i, c, chunk_l_q, chunk_l_kv, cost(chunk_l_q, chunk_l_kv)))
3. 将 work_entries 按 cost 降序排列 (LPT 排序)
4. 初始化大小为 P 的最小堆 Q，记录每个 CTA/核 当前累计总代价 (acc_cost, core_id)
5. for entry in work_entries:
       (acc_cost, core_id) = Q.pop_min()
       将 entry 分配给 core_id 的工作列表，并记录确定性的归约槽位编号 merge_idx
       Q.push((acc_cost + entry.cost, core_id))
6. 输出定长填充后的调度元数据数组 (work_indptr, work_indices, merge_indptr)
```

#### 创新三：Plan / Run 解耦以兼容 CUDAGraph
- **Plan 阶段**：在每步前极轻量计算上述调度表，并写入预分配好的固定形状缓冲区（通过 padding 保持张量形状不变）。
- **Run 阶段**：固定发射 $P$ 个常驻 CTA 的内核 + 确定性归约核，完全无动态控制流分支，**无缝捕获进 CUDAGraph**！
- **效果**：相比传统编译器后端降低 Inter-Token Latency **29%–69%**，长上下文降低 **28%–30%**。

> **与本项目对比**：Mojo A5 目前的 `tasklist` 做了上述第 3–5 步（LPT + 最小堆装箱），但**缺少第 2 步（按阈值切分超重块 `L_kv` / `L_q`）**以及 **Plan/Run 与静态图解耦**，这正是 `window_sink` 下 `KV0` 卡死在 `max/mean=1.91` 的根因！

---

### 4. FlashMLA（DeepSeek, 2025）

* **场景**：DeepSeek-V2/V3 的 Multi-Head Latent Attention (MLA) 变长 Paged KV 解码（Hopper SM90）。
* **核心机制**：采用与 FlashInfer 一脉相承的 **Metadata-Driven Split-KV Tile Scheduler**：
  - 在内核执行前调用极轻量的 `tile_scheduler_metadata, num_splits = get_mla_metadata(cache_seqlens, s_q * h_q // h_kv, h_kv)`；
  - `get_mla_metadata` 扫描批次内各请求的真实长度，动态决定：哪些长序列需要拆给多个 SM 并行（以及精确拆成几份 `num_splits`），哪些短序列直接打包进单个 SM 连续执行；
  - 在固定 SM 数量上做**无空洞一维任务切分**（类似 Stream-K 的闭式划分），随后由主核读取 `tile_scheduler_metadata` 执行并由单独 Combine 核做 LSE 归约。
* **亮点**：`get_mla_metadata` 在 C++/CUDA 端实现极快（微秒级），且在多层 Transformer 之间**所有层共享同一份 `tile_scheduler_metadata`**（每步只需规划一次，跨 60+ 层完全摊销）。

---

### 5. POD-Attention（Microsoft / IISc, ASPLOS 2025, `arXiv:2410.18038`）

* **核心痛点**：混合批处理（Chunked Prefill + Decode）中，Prefill 是计算密集型（Compute-Bound），Decode 是访存密集型（Memory-Bound），串行跑或简单两流并发都会造成 SM 负载失衡和硬件单元闲置。
* **核心机制**：将异构的 Prefill 与 Decode 融合进**同一个 Persistent 内核**，按 SM 级细粒度协同排程——让计算密集的 Prefill Tile 与访存密集的 Decode Tile 并发占据硬件，同时**对 Prefill 的 Split 数量设限**，防止重负载 Prefill 挤占轻负载 Decode 的 SM 槽位与归约资源。
* **对复杂 Mask 的启发**：在多模态/复杂 Mask 中，**密集全块（Compute-Bound）**与**极稀疏部分块/短块（Memory/Vector-Bound）**同样存在异构资源需求，单核内/核间交错调度两类任务可提升整体硬件吞吐。

---

## 路线 B：稀疏掩码表示压缩与逻辑-物理执行解耦

### 6. FlashMask（Baidu, 2024, `arXiv:2410.01359`）与 FlashMask-3（2026, `arXiv:2610.17901`）

* **核心痛点**：2D 稠密掩码内存占用 $O(N^2)$，无法扩展至 128K–1M 长上下文；通用布尔部分块预计算（如 `mask_out`）在复杂 Mask 下仍有高昂构图与 HBM 读写开销。
* **列式区间稀疏表示（Column-Wise Sparse Representation）**：
  - 绝大多数实际训练 Mask（Causal、Document Packing、Sliding Window、Prefix LM、Question-Answer、Global+Local、ShareGPT 等）在每一列（固定 Key 位置 $j$）上，**被掩码遮挡的 Query 行区间都是连续的**（下三角最多一段被遮挡区间 `[LTS, LTE)`，上三角最多一段 `[UTS, UTE)`）。
  - 因此可用仅 $O(N)$ 空间的 4 个一维向量 `(LTS, LTE, UTS, UTE)` 精确表达任意复杂结构化 Mask！
* **核内块跳过与负载均衡**：
  - 预处理对每个 KV 块计算这 4 个向量的 `block_max` 和 `block_min`（极快 $O(N)$ 规约，无需访问 $O(N^2)$ 网格！）；
  - 内核在遍历每个 `(Q_blk, KV_blk)` 时，仅凭 `block_max/min` 做 2 次整数比较即可判定：**全空（直接跳过零计算）**、**全满（完全跳过 Mask 比较）**、**部分（仅对边界行应用区间比较，无需读任何 2D 布尔张量）**！
  - 在 **FlashMask-3 (2026)** 中，进一步构建了基于 Hopper TMA/WGMMA 的**三角色 Warp 专化内核**，使空洞跳过零气泡，并结合跨卡 **HCC-IPO**（详见 [04_distributed_and_transferable_algorithms.md](./04_distributed_and_transferable_algorithms.md)）实现大规模稀疏训练均衡。

---

### 7. Tessera（Liu et al., 2026, `arXiv:2609.25869`）

* **论文全称**：*Decoupling Logical Masks from GPU Execution for Dynamic Block-Sparse Attention*（Shang-Hao Liu, Xiao-Yu Yu, Wen-Qi Jiang, Sept 2026）
* **为什么这篇论文对本项目极其重要？**
  - 它直击了一个长期被忽视的根本矛盾：**逻辑 Mask 的块大小（Logical Block Size，如为了精细捕捉稀疏性设为 `32×32` 或 `64×64`）与硬件矩阵乘最高效的物理 Tile 大小（Physical Tile Size，如 `128×128`）之间的剧烈冲突！**
  - 如果把物理 Tile 硬绑定到逻辑块大小：逻辑块太大 → 块内有效密度 `E/E_tile` 暴跌（大量无效填充计算，正如本项目 `window_sink` 跌至 `0.385`）；逻辑块太小 → Tensor Core / Cube 算力无法饱和、访存碎裂、核间负载均衡恶化。

#### Tessera 的三层解耦运行时架构

```mermaid
flowchart LR
    LM["动态逻辑 Mask (任意不规则块稀疏)"] --> PML["Physical Mapping Layer: Retain / Combine / Subdivide 重塑为硬件友好物理 Tile"]
    PML --> TOL["Task Organization Layer: 任务分组与核间调度 (平衡并行度 / 复用 / 流水掩盖)"]
    PGRS["Profile-Guided Regime Selection: 离线 Profiling 查找表 (零在线编译开销)"] -.选择最优策略.-> PML
    PGRS -.选择最优策略.-> TOL
    TOL --> HW["固定预编译高性能内核执行"]
```

1. **Physical Mapping Layer（物理映射层）**：根据当前 Mask 的稀疏形态与目标硬件规格，动态决定对逻辑块执行三种操作之一：
   - **Retain（保留）**：逻辑块与物理 Tile 匹配且稠密；
   - **Combine（合并/紧缩）**：将多个分散或细粒度的活跃逻辑块（如多个仅 4 列/32 列有效的稀疏片段）在索引或搬运阶段**合并打包进一个物理 Tile**，大幅拉高硬件矩阵乘有效密度！
   - **Subdivide（细分）**：将超大逻辑块拆分为更细的物理执行子块，暴露更多并行度以喂饱所有 SM / AICore，消除单核长尾。
2. **Task Organization Layer（任务组织与调度层）**：将重塑后的物理 Tile 按负载均衡、数据复用（L2/SRAM）和计算-访存重叠目标组织为 GPU Task，送入调度器执行。
3. **Profile-Guided Regime Selection（离线分析驱动策略选择）**：离线构建轻量查表，运行时按当前 Mask 密度/形状毫秒级以下查表选择最优映射与调度体制，**彻底避免在线重编译开销**。
* **实测效果**：在视频扩散模型动态块稀疏 Attention 上相对基线取得最高 **`6.79×`** 加速！

---

### 8. AttentionEngine（Microsoft / SJTU / PKU, 2025）

* **论文全称**：*AttentionEngine: A Versatile Framework for Efficient Attention Mechanisms on Diverse Hardware Platforms*
* **核心思路**：把各类自定义 Attention 与 Mask 统一抽象为 **Relevance Scoring（相关性打分 + 任意 Mask/Bias 注入）** 和 **Aggregation（聚合）** 两个原语，通过跨平台两级自动调度器解决异构硬件适配：
  1. **Tile Config Scheduling**：搜索给定 Mask 与硬件片上内存约束（类似我们的 UB/L0C 约束）下的最优分块配置；
  2. **Tile Resource Scheduling**：管理片上存储缓冲、双缓冲流水与工作分配策略。

---

### 9. 算法-系统协同：NSA（DeepSeek, `arXiv:2502.11089`）与 MSA（MiniMax, 2026）

部分前沿大模型工作从**模型算法定义层**就主动迎合硬件负载均衡：
* **Native Sparse Attention (NSA, DeepSeek, 2025)**：在 GQA 架构下，强制同一个 KV Head 组内的全部 $G = H_q / H_{kv}$ 个 Q 头**共享同一套动态选出的稀疏 KV 块索引**。
  - **为什么至关重要？** 若不同 Q 头独立选择稀疏 KV 块，不仅 KV 读取带宽暴增 $G$ 倍，还会让反向 `dK/dV` 中每个 KV 块面对 $G$ 套完全碎裂、不对齐的 Q 块集合，导致核内填充与核间失衡灾难。**组共享稀疏选择**直接使每组 Q 头共享一次 KV 搬运，天然对齐硬件大 Tile！
* **MiniMax Sparse Attention (MSA, 2026)**：采用双分支架构（Index Branch 筛选 KV 块 + Main Branch 执行精确块稀疏 Attention），并结合前文提到的 **Prefix-Sum + `divmod` 块-程序均衡映射**消除稀疏长尾。
