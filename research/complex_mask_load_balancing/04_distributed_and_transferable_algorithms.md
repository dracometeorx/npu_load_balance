# 04. 跨卡（Context Parallelism）复杂 Mask 负载均衡及向 NPU 多核的可迁移算法

虽然 Context Parallelism（CP）解决的是**多 GPU 之间**的复杂 Mask 负载均衡，但其数学本质与单芯片 NPU/GPU 内部的**多核（AICore / SM）负载均衡**高度同构：

| 抽象要素 | 跨卡 Context Parallelism（多 GPU） | 片内核间调度（NPU 多 AICore / GPU 多 SM） |
|---|---|---|
| 并行执行单元 | $P$ 张 GPU（Rank $0 \dots P-1$） | $P$ 个计算核组（如 Ascend A5 的 28 Cube 核组） |
| 最小调度单位 | Token Chunk / Block / `AttnSlice` | Attention Tile（如 `128×128` 块）或子块 |
| 计算不均衡来源 | Causal / Varlen / Multimodal / Video 复杂 Mask | 完全相同 |
| 数据移动/局部性约束 | NVLink / IB 跨卡 KV 通信带宽 | HBM → L2 → L1/UB 访存带宽与 L2 Cache 复用 |
| 归约同步代价 | Reduce-Scatter / All-Gather / Ring P2P | 片上归约核 / Workspace 读写 / 原子累加 |

因此，学术界与工业界在分布式长上下文训练中沉淀的**解析重排、求解器装箱、计算-局部性联合交换、运行时迁移**算法，往往只需调整代价模型即可直接下沉为 NPU 核间调度器！

---

## 1. 静态零成本几何均衡：Striped Attention 与 ZigZag Ring Attention

* **Striped Attention（`arXiv:2311.09431`, Brandon et al., 2023）**：
  - 针对标准 Ring Attention 按连续区间切分序列导致的 Causal 三角失衡，将 Token 按步长 $P$ **条纹交错（Strided / Interleaved）**分配给 $P$ 个单元（单元 $r$ 拥有位置 $r, r+P, r+2P, \dots$）。
  - 各单元计算量偏差被压低至 $O(1/N)$，但完全打散了相邻 Token 的内存连续性，影响 L2/块级访存效率。
* **ZigZag Ring Attention（亦称 Head-Tail Pairing / S-Curve）**：
  - 将序列切为 $2P$ 个连续块，单元 $r$ 配对领取第 $r$ 块（极轻的头部块）和第 $2P - 1 - r$ 块（极重的尾部块）。
  - 对于纯 Causal 掩码，每个单元总计算量严格相等（$w_r + w_{2P-1-r} = \text{const}$），**零运行时规划开销且保留大块连续性**。
  - **局限**：一旦脱离严格对称的纯 Causal（如 Document Packing、Multimodal Text/Image、Attention Sink），固定的头尾配对立即失效！

---

## 2. 非对称变长文档调度：DistFlashAttn 与 WLB-LLM

* **DistFlashAttn（COLM 2024, `arXiv:2310.03294`）**：
  - 放弃等长切分，提出 **Token-Level Workload-Balanced Scheduling**：按每个位置在 Causal 下的实际有效计算量（面积积分）反求非均匀切分边界，使每个执行单元覆盖相等的有效注意力面积（Area-Balanced Partitioning）。
  - **迁移到核间**：即按非空块数量前缀和做**等面积非均匀切分**（类似 Stream-K 的 1D 面积等分）。
* **WLB-LLM（2025, `arXiv:2503.17924`）**：
  - 针对真实预训练中**变长文档打包（Variable-Length Document Packing）**导致的极端负载波动（单个 128K 文档计算量是 128 个 1K 文档总和的 128 倍！），提出工作负载感知的细粒度文档切分与 4D 并行协同均衡。
  - **核心洞见**：负载估算必须以**真实二次项有效面积** $\sum_d L_d^2$（或实际非空块数）为准，绝不能以线性 Token 数 $L$ 为准。

---

## 3. 超异构掩码通用求解器：MagiAttention（SandAI, 2025）

* **背景**：自回归视频生成模型（Magi-1）与多模态长上下文训练包含高度不规则的**超异构掩码（Heterogeneous Masks）**——同一序列中同时混合全双向帧、块因果、滑动窗口、前缀全局块和跨样本隔离。
* **两大核心抽象**：
  1. **`AttnSlice` + `Flex-Flash-Attention (FFA)` 内核**：
     - 将任意复杂 2D 掩码无损分解为一组稀疏的矩形切片 `AttnSlice = (q_range, k_range, mask_type)`（`mask_type` 支持 Full、Causal、Bi-Causal、Inv-Causal 等）。
     - 内核层面基于 FA3/Blackwell 架构直接循环消费 `AttnSlice` 列表，无需物化 $O(N^2)$ 掩码矩阵，也无需评估通用 Python 回调。
  2. **Dispatch Solver（基于最小堆贪心的细粒度 Chunk 求解器）**：
     - 将序列细分为 $C = k \cdot P$ 个细粒度 Chunk（超切分因子 $k > 1$，例如 $k=4$ 或 $8$）；
     - 根据 `AttnSlice` 精确解析计算每个 Chunk 的有效计算面积（FLOPs）；
     - 将 Chunk 按计算面积降序排列，用**最小堆贪心算法（LPT Bin-Packing）**分配给 $P$ 个计算单元；
     - 搭配零冗余通信原语（`GroupCast` / `GroupReduce`），仅搬运掩码实际需要的 KV 区间。
* **向 NPU 核间调度的直接迁移价值**：
  - `AttnSlice` 比通用布尔 `partial_mask` 更紧凑，非常适合处理我们项目中的 `text_image`、`cross`、`video`、`window_sink` 等**由若干规则几何子区域拼接而成的复杂 Mask**！用 `AttnSlice` 表达后，不仅构图时间从毫秒级降至微秒级，而且每个切片的有效面积可解析闭式算出，**无需 D2H 回读稀疏计数表**！

---

## 4. 计算-局部性联合优化：FlashMask-3 HCC-IPO（Baidu, Oct 2026, `arXiv:2610.17901`）

FlashMask-3 指出：在复杂稀疏掩码下，**只最小化计算 Makespan（如纯 LPT/最小堆）会制造严重的跨节点 KV 访存/通信爆炸**；反之只优化数据局部性又会破坏计算均衡。

为此，FlashMask-3 提出了 **HCC-IPO（Hierarchical Compute-Communication Iterative Pairwise Optimal）** 三阶段调度器：

```mermaid
flowchart TD
    S1["阶段 1: 全局计算均衡 (约束每单元 Chunk 数量, 最小化计算 Makespan)"] --> S2["阶段 2: 跨层级访存/通信削减 (在计算不均度 <= epsilon 容差内迭代两两交换 Chunk, 最小化跨组 KV 流量峰值)"]
    S2 --> S3["阶段 3: 组内精细计算再平衡 (在不破坏跨组访存边界的前提下, 恢复组内严格计算均衡)"]
```

同时，借助 FlashMask 的 $O(N)$ 列式区间表示，多 Chunk 分配后的局部掩码裁剪归约为**零通信的 `clip–shift–max` 操作**。

* **向 NPU 核间调度的深刻启示**：
  - 在 NPU 芯片内部（例如 Ascend A5 的 28 个 Cube 核组共享片上 L2 Cache / 分布式存储通道），可以完全照搬 HCC-IPO 的 $\epsilon$ **松弛两两交换** 思想：
    - 第 1 步做轻量 LPT 计算均衡；
    - 第 2 步允许 `max/mean` 在极小容差（如 $\epsilon \in [2\%, 3\%]$）内微调，将访问相同 `KV` 块或相同 `kv_head` 的任务交换聚簇到同一批并发核或同一时间窗口，**换取显著的 L2 命中率提升与 HBM 带宽节流**！

---

## 5. 自适应动态稀疏的运行时迁移：FVAttn（July 2026, `arXiv:2607.16190`）

* **论文全称**：*FVAttn: Adaptive Sparse Attention with Runtime Load Balancing for Video Generation*
* **痛点**：在视频扩散模型（Wan 等）的 Top-p 自适应稀疏 Attention 中，不同 Head 选中的 KV 块数量是**数据强依赖且随去噪时间步剧烈漂移**的，静态分配必然产生长尾拖慢（Straggler）。
* **Runtime Load Balancing (RLB) 机制**：
  1. **热头动态迁移（P2P Head Migration）**：运行时监测各计算单元实际激活块数，将过载单元上的部分“重 Head”动态迁移至空闲单元；
  2. **Slack-Aware Sparse Augmentation（利用空余时间片反哺精度）**：一个极具创意的逆向思路——既然轻负载单元必然要等待最慢的重负载单元完成（存在不可避免的 Slack 时间空洞），与其空转浪费算力，不如在轻负载单元的 Slack 时间内**顺带多算一些次重要 KV 块**，在不增加任何端到端延迟的前提下白赚模型精度！
  3. **调度与计算重叠**：利用异步流将运行时负载均衡决策隐藏在上一层算子执行中。

---

## 6. 分布式算法向 NPU 核间调度的迁移对照总结

| 源论文算法 | 原始层级 | 核心思想 | 下沉到 Ascend A5 核间调度的具体形式 |
|---|---|---|---|
| **ZigZag / Striped** | Multi-GPU CP | 解析头尾配对 | 仅作纯 Causal 快速路径（零规划开销） |
| **DistFlashAttn** | Multi-GPU CP | 等面积非均匀切分 | 按非空块前缀和做 1D 面积等分（Stream-K 变体） |
| **MagiAttention `AttnSlice` + Solver** | Multi-GPU CP | 几何切片抽象 + 最小堆 | 用 `AttnSlice` 替代逐元素 `mask_mod` 网格扫描，消除构图与 D2H 开销 |
| **FlashMask-3 HCC-IPO** | Multi-Node CP | $\epsilon$ 容差计算-通信联合交换 | L2 Cache / KV Head 亲和性约束下的核间任务重排 |
| **FVAttn RLB** | Multi-GPU Ulysses | 运行时负载均衡 + 异步隐藏 | 在多迭代/多步推理中用上一步统计预判下一步稀疏度 |
