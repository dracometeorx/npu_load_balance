# 01. 复杂 Mask 下 Attention 核间负载均衡的问题本质与分类体系

在标准稠密 Self-Attention（Full Attention）中，每个 Query Tile 需要遍历完全相同数量的 Key/Value Tile，因此简单的静态网格映射（`grid = (ceil(L_q / B_m), B * H)`）即可实现近乎完美的核间负载均衡。然而，一旦引入**复杂、稀疏、数据依赖的 Attention Mask**，这一假设彻底失效。

本章系统梳理复杂 Mask 的几何形态、导致核间负载失衡的六大底层根源，以及工业界与学术界应对该问题的**五维调度分类体系**。

---

## 1. 复杂 Attention Mask 形态谱系与失衡特征

| Mask 类型 | 典型应用场景 | 稀疏结构特征 | Forward / `dQ`（行向）负载特征 | `dK/dV`（列向）负载特征 | 动态性 |
|---|---|---|---|---|---|
| **Causal（下三角）** | 自回归 LLM 训练/Prefill | 严格下三角，有效密度约 50% | 行权重线性递增（$1, 2, \dots, N_b$），头轻尾重 | 列权重线性递减（$N_b, \dots, 2, 1$），头重尾轻 | 静态几何 |
| **Varlen / Document Packing** | 长文本打包训练、连续批处理推理 | 块对角下三角，每条文档长度极不均匀（幂律分布） | 不同文档内部呈小三角，长文档尾部 Q 块极重 | 长文档首部 KV 块极重，短文档 KV 块极轻 | 每 Batch 变化 |
| **Sliding Window (SWA)** | Mistral、长上下文局部注意力 | 带状下三角，宽度 $W$ | 除开头 $W$ 个位置外，各 Q 块权重基本均匀 | 除末尾 $W$ 个位置外，各 KV 块权重基本均匀 | 静态或动态 $W$ |
| **Sliding Window + Attention Sink** | StreamingLLM、GPT-OSS、本项目 `window_sink` | 带状下三角 + 最左侧 $G$ 列（如 $G=4$）全竖条 | 各 Q 块仅多 1 个首 KV 块，行向较均衡 | **极端列热点**：`KV0` 被全部 Q 块访问，其余 KV 块仅被窗口内 Q 块访问 | 动态 $W/G$ |
| **Prefix LM / Shared System Prompt** | 多轮对话、Tree/Radix 推理（SGLang/vLLM） | 左侧前缀矩形全可见 + 右侧文档因果/树状 | 同前缀下各分支长度不一 | **严重列热点**：共享前缀 KV 块被所有分支重复访问 | 每请求变化 |
| **Multimodal Text-Image / Cross-Sample** | VLM（如本项目 `text_image`、`cross`） | 文档内因果 + 滑动窗口 + 图像 Token 块内双向全互联 | 图像区间内 Q 块权重突增，且跨文档边界不规则 | 图像块与文档首块同时形成多个不规则重列 | 每样本变化 |
| **Video Spatio-Temporal / Block-Causal** | 视频扩散模型（vDiT、Magi-1、本项目 `video`） | 帧间因果 + 帧内 2D/3D 空间双向，或动态稀疏路由 | 随帧号阶梯跃升；动态路由下各头稀疏度差异悬殊 | 首帧/锚点帧成为超级热点列 | 动态/输入依赖 |
| **Dynamic Block-Sparse (Top-k / Top-p)** | NSA、MoBA、SeerAttention、SpargeAttn、MiniMax M3、FVAttn | 按路由分数实时选出非连续 KV 块索引 | Top-k 时行权重固定但访存不连续；Top-p 时每 Q 块激活 KV 数差异高达 5–10× | **高度不可预测的列聚集（Hotspot KV）**：高权重 KV 块被大量 Q 块选中 | 每层/每步变化 |

---

## 2. 导致核间负载失衡的六大根源

将上述表象抽象到底层硬件执行模型（GPU 的 SM 阵列或 Ascend A5 的 28 Cube / 56 Vector 核组），核间失衡与效率损失由以下六种机理耦合造成：

### 根源一：行向/列向计算量极度偏斜（Row/Column Skew）
- 若按输出块静默映射（每个 Program 负责一个 Q 块或 KV 块），轻任务核瞬间完成并进入空闲，整体算子耗时被**最慢单核（Straggler）**锁定（木桶效应）：

  $$
  T_{\text{kernel}} = \max_{c \in \{1,\dots,P\}} T_c, \quad \text{Load Imbalance Ratio} = \frac{\max_c T_c}{\frac{1}{P}\sum_c T_c}
  $$

- **关键不对称性**：即使 Mask 在行向（Forward/`dQ`）看起来相对均衡（如 `window_sink` 中每个 Q 块只多看 1 个 `KV0` 块），转置到列向（`dK/dV`）后，所有 Q 块都会汇聚到 `KV0` 这一列，瞬间制造出数倍于均值的超级热点。

### 根源二：波次量化效应（Wave Quantization）
- 假设芯片有 $P$ 个计算核（如 A5 的 $P=28$，H100 的 $P=132$，B200 的 $P=148$），总逻辑任务数为 $M$：
  - 当 $M \bmod P$ 是一个较小的正余数（例如本项目 `12Q/4KV, L=1024, B_N=128` 下，`dK/dV` 总任务数 $M = 4 \times 8 = 32$，$32 = 1 \times 28 + 4$），最后 4 个任务形成一个仅占芯片 $4/28 = 14.3\%$ 算力的**尾部波次（Tail Wave）**。
  - 若恰好最重的任务（如 `KV0`）与尾波任务叠加落在同一个核上（静态轮转 `core = task_id % 28` 时核 0 同时背负任务 0 与任务 28），最慢核时间将直接翻倍。

### 根源三：不可拆分重任务的硬下界（Indivisible Heavy-Task Lower Bound）
- 在**整任务调度（Whole-Task Scheduling）**框架下，无论装箱算法多么精妙（如精确求解整数规划或 LPT 贪心），最优 Makespan $C_{\max}^{\ast}$ 永远无法低于**单个最重任务的串行耗时**：

  $$
  C_{\max}^{\ast} \ge \max\left(\frac{\sum_{i=1}^M w_i}{P},\; \max_{i=1,\dots,M} w_i\right)
  $$

- 当 $\max_i w_i > \frac{1}{P}\sum_i w_i$ 时（这在短序列、小 Batch、GQA `dK/dV`、Attention Sink 或极度倾斜的 Varlen 场景下极为常见），**任何不拆分单个任务的调度器都无能为力**。必须沿归约维（Forward 的 KV 维，或 `dK/dV` 的 Q 维）将重任务切分到多个核上并行，再做部分结果归约。

### 根源四：块内代价异构与有效密度折损（Intra-Tile Heterogeneity & Effective Density Loss）
- 负载均衡模型常以“非空块计数（Block Visits）”作为任务权重 $w_i$，但真实硬件执行时间与块计数并非严格线性：
  1. **Empty / Full / Partial 三态差异**：`full` 块无需加载或计算 Mask，而 `partial` 块需执行额外 Mask 加载/比较/填充；若同一内循环同时存在 `full` 和 `partial` 两段独立循环，还会引入循环建置与累加切换开销（本项目 `B12_RESEARCH_ANALYSIS.md` 实测 `W=256` 含 `7 full + 14 partial` 反而比 `W=204` 全 `21 partial` 慢 `20%–27%`）。
  2. **块内有效密度 `E/E_tile` 悬殊**：在 `128×128` 块粒度下，一个仅含 4 列 sink 的 `partial` 块有效元素仅占 $4/128 = 3.125\%$，却触发了完整 `128×128` 的矩阵乘（`96.9%` 为无效填充计算）。若逻辑块粒度与物理计算 Tile 粒度强绑定，单靠调度无法挽回有效 MFU。

### 根源五：前向/反向与 GQA 的并行度不对称
- **Forward**：并行轴为 `(B, H_q, N_q)`，归约轴为 `N_kv`。输出写回 `O` 无写冲突；若沿 `N_kv` 拆分（Split-KV），只需借助 Online Softmax 的结合律合并 `(O_part, m, l)`（即 LSE 归约），开销极低。
- **Backward `dQ`**：并行轴为 `(B, H_q, N_q)`，与 Forward 对称。
- **Backward `dK/dV`**：并行轴收缩为 `(B, H_kv, N_kv)`！在 GQA（如 `Hq/Hkv = 3, 4, 8`）下，`H_kv` 远小于 `H_q`，总并行任务数锐减；同时每个 KV 块需聚合其对应 $G = H_q / H_{kv}$ 个 Q 头的全部梯度。
  - 若像 **FlashAttention-2** 那样用单一反向核以 KV 块为外循环并在内循环用 `atomicAdd` 累加 `dQ`，则避免了 `dK/dV` 单独启动，却引发严重的 `dQ` 原子写竞争与非确定性。
  - 若像 **Mojo A5 / Post11** 那样拆分为独立 `dQ` 与 `dK/dV` 两个核，则 `dK/dV` 核极易因 `H_kv` 小与列热点（Sink/Prefix）成为整个训练步的最大瓶颈（实测占反向主核耗时 `58%–70%`）。若对 `dK/dV` 沿 Q 维拆分（Split-Q），又必须为中间 `dK_part / dV_part` 分配 Workspace 并付出额外的归约核开销与片上 UB/L0C 容量压力。

### 根源六：负载均衡 vs 局部性 vs 调度开销的“三难权衡（Scheduling Trilemma）”

```mermaid
graph TD
    A["极致的核间负载均衡 (细粒度切分 + 动态/全局重排)"] --- B["高 L2 / 片上缓存局部性 (连续 KV 访问 + 同 Head 聚簇)"]
    B --- C["极低的调度与构图开销 (零 D2H 同步 + 静态图兼容)"]
    C --- A
```

- **追求极致均衡 ↔ 牺牲局部性**：全局 LPT 或随机 Work-Stealing 会让相邻核同时访问不同 Batch/Head 的 KV，击穿 L2 缓存，导致 HBM 带宽成为新瓶颈（**FlashAttention-4** 的核心洞察）。
- **追求极致均衡 ↔ 暴涨调度开销**：在 CPU 上收集稀疏统计并跑启发式装箱算法（D2H + CPU Sort/Heap + H2D）在动态新鲜 Mask（`K=1`）下耗时可达 `0.4–0.6 ms`，甚至超过优化后的 Attention 主核本身（本项目实测仅 `0.1–0.2 ms`）。
- **追求细粒度拆分 ↔ 增大归约与片上内存开销**：将任务拆得太细会导致大量部分输出写回 HBM 并触发二次 Reduction Kernel，在 UB/SRAM 受限的 NPU 上还可能触发编译器容量溢出。

- 

---

## 3. 复杂 Mask 负载均衡的五维分类体系

​	为了系统对照后续章节中的 NVIDIA 与学术界方案，我们建立如下五维分类框架：

### 维度 1：调度决策时机（When）
1. **编译期 / 闭式静态映射（Compile-Time / Closed-Form Static）**：如 Causal 逆序索引 `N - 1 - bid`、Striped/ZigZag 交错、Stream-K 闭式坐标反解。**零运行时开销**，但仅适用于解析已知的规律 Mask。
2. **宿主机预处理规划（Host-Side Planning）**：如 FlashMLA `get_mla_metadata`、FlashInfer CPU Plan、Mojo A5 `tasklist`、MagiAttention Dispatch Solver。能运行复杂算法（LPT、最小堆、ILP/交换优化），但**依赖元数据在 Host 可见**；若需从 Device 回读稀疏计数（D2H），则在非复用场景下延迟致命。
3. **设备端预处理规划（Device-Side Planning）**：用轻量 GPU/NPU 算子完成前缀和（Prefix-Sum）、任务表生成或闭式 `divmod` 索引构建。**零 D2H 同步，兼容静态图（CUDA Graph / ACL Graph）**，代价是额外 1–2 个微秒级辅助核与少量 Workspace。
4. **内核内软件动态窃取（In-Kernel Software Work-Stealing）**：如 FA3 `DynamicPersistentTileScheduler`，固定启动 $P$ 个常驻核（Persistent Workers），通过全局原子计数器（`atomicAdd`）动态领取下一个 Tile。**无需预知精确任务耗时，天然适应异构代价**，代价是原子争抢与执行顺序非确定性。
5. **硬件原生动态调度（Hardware-Assisted Dynamic Scheduling）**：如 NVIDIA Blackwell **Cluster Launch Control (CLC)**，由硬件调度单元直接响应 CTA 的异步领任务查询，彻底消除软件原子争抢与静态常驻核的 CTA Drift。

### 维度 2：调度基本粒度（Granularity）
- **粗粒度整任务（Whole-Tile / Whole-Head）**：每个 Q 块或 KV 块作为一个不可分割的原子任务分配给单核（无归约开销，受限于单任务下界）。
- **细粒度子任务拆分（Sub-Tile / Split-KV / Split-Q / Stream-K）**：允许单个重任务横跨多核，通过 Online Softmax 结合律或 Workspace 梯度归约合并结果（打破单任务下界，消除波次量化）。
- **逻辑-物理重映射粒度（Decoupled Physical Tile）**：如 **Tessera**，先对逻辑 Mask 块进行合并（Combine）或细分（Subdivide），再映射到硬件最优物理 Tile。

### 维度 3：负载均衡算法核心（Algorithm）
- **位置/几何启发式**：逆序遍历（Reverse Order）、头尾配对（Head-Tail / ZigZag）、条纹交错（Striped）。
- **经典多机调度（Makespan Minimization）**：**LPT（Longest-Processing-Time-First）** + 最小堆贪心装箱（Graham 界：不超过 $\frac{4}{3} - \frac{1}{3P}$ 倍最优解）。
- **工作量前缀和均分（Prefix-Sum / Stream-K Partitioning）**：把所有有效基本工作单元（如 `(q_blk, kv_blk)` 对）展平为一维数组，按总工作量 $W / P$ 切分给 $P$ 个核，通过二分查找或闭式 `divmod` 定位起止点。
- **多目标联合优化**：L2 容量约束 LPT（FA4）、 $\epsilon$ 容差下的计算-通信两两交换（FlashMask-3 HCC-IPO）、运行时热头迁移 + Slack 增强（FVAttn）。

### 维度 4：Mask 表示与跳过机制（Mask Representation）
- **稠密/布尔打包（Packed Partial Boolean）**：通用任意 Mask（如 Mojo A5 / Post11 `mask_out`），访存与预计算开销随部分块数量增长。
- **块稀疏行/列格式（BSR / `BlockMask`）**：FlexAttention、FlashInfer 使用 `num_blocks + indices` 区分 `empty / full / partial`。
- **列式区间边界（Column-Wise Intervals）**：FlashMask 使用 $O(N)$ 的 4 个边界向量（LTS/LTE/UTS/UTE），压缩内存并直接指导内核跳过空洞。
- **异构切片集合（`AttnSlice`）**：MagiAttention 将任意复杂 Mask 拆解为若干带掩码类型的矩形切片集合。

“Mask 表示与跳过机制”之所以被单独列为负载均衡的第四个维度，是因为**你怎么存 Mask，直接决定了四件事**：① 构图花多久（`fresh` 延迟）；② 内核会不会爆 UB/L0C；③ 能不能跳过空块与全块；④ 调度器能不能零代价拿到每个块的真实负载权重。

如果把最原始的 2D 稠密矩阵算作基线，工业界与学术界演进出了 **4 种主流 Mask 表示法**（外加一个 2026 年的解耦升级版）。我们直接结合本项目里的 `window_sink`、`text_image` 和 `MiniMax M3` 块稀疏来逐一拆解：

---

### 1. 基线：2D 稠密 Mask（$O(N^2)$）
- **存什么**：直接存一张 `[L, L]` 的布尔或浮点加性矩阵（0 / $-\infty$）。
- **问题**：$L=16\text{K}$ 单头就占 256 MB，$L=128\text{K}$ 直接 16 GB 爆显存；且内核必须把空块也全部搬进片上算一遍，无法跳块。

---

### 2. BSR 块稀疏索引（`BlockMask`）+ 两种 `partial` 块处理分支
这是 **PyTorch FlexAttention**、**FlashInfer**、以及**本项目 Mojo A5 / Torch-NPU Post11** 采用的核心骨架。

- **数据结构（块级稀疏索引，类似 CSR/BSR 稀疏矩阵）**：
  把 $L \times L$ 按计算 Tile（如 `128×128`）切成块网格，把所有块分成三类：
  - **Empty（全 0）**：不存，内核**直接跳过**（零计算、零访存）；
  - **Full（全 1）**：只记坐标 `full_kv_num_blocks` + `full_kv_indices`，内核**跳过 Mask 逻辑**直接算矩阵乘和 Softmax；
  - **Partial（半 0 半 1）**：记坐标 `kv_num_blocks` + `kv_indices`（反向 `dK/dV` 对称地存转置列索引 `q_num_blocks` + `q_indices`）。

- **关键分叉：`partial` 块内部的 128×128 元素怎么算？**
  1. **分支 A：`mask_in`（内联计算 — 原生 FlexAttention / Post8 Inductor）**
     - **做法**：不存任何 2D 布尔块；把用户的 Python `mask_mod` 编译进内核内循环，走到 `partial` 块时在片上现场算 `128×128` 掩码。
     - **优点**：几乎没有额外的 Mask HBM 访存。
     - **致命伤（本项目实测）**：复杂规则（如 `text_image`）在内循环里生成大量 `int64` 广播临时张量，直接在 A5 上突破 **248 KiB UB 上限**（实测需 512.5 KiB 编译失败）。
  2. **分支 B：`mask_out` / Packed Partial Boolean（预计算布尔打包 — 本项目 Mojo A5 / Post11）**
     - **做法**：预处理阶段把所有 `partial` 块的真实 `128×128` 布尔值预先算好，紧缩打包存进 `partial_mask[num_partial, 128, 128]`（空块和全块都不存）；主核只管 `load` 这块 16 KiB 布尔 Tile 做 `where`。
     - **优点**：**表达力最强（支持任意奇形怪状的 Mask）**，且把复杂表达式移出主核，彻底救活了 A5 的 `128×128` UB 预算。
     - **代价**：① `fresh` 构图阶段仍需扫完整张 $N \times N$ 网格（本项目实测耗时 `1.2–5.5 ms`）；② 调度器想知道每个块的权重（`num_blocks`），如果调度在 CPU 跑就得触发 **D2H 同步回读**；③ 分开维护 `full` 和 `partial` 两张表容易引发前面聊到的**双循环流水断流**。

---

### 3. 列式区间边界（Column-Wise Intervals — FlashMask / FlashMask-3, $O(N)$）
这是专门为了消灭 $O(N^2)$ 构图扫描和 2D 布尔张量访存而设计的巧妙压缩表示。

- **核心观察**：真实训练里 95% 的结构化 Mask（Causal、Sliding Window、Document Packing、Prefix LM、Global+Local），**固定任意一列 Key $j$，在纵向上被遮挡（为 0）的 Query 行几乎总是连续的一段区间**：
  - 下三角区域（$i \ge j$）：最多一段被遮挡区间 `[LTS[j], LTE[j])`（比如滑动窗口之外、或下一篇文档）；
  - 上三角区域（$i < j$）：最多一段被遮挡区间 `[UTS[j], UTE[j])`（比如 Prefix 或双向图像块之外）。
- **数据结构**：只需要 **4 个长度为 $L$ 的一维整数数组 `(LTS, LTE, UTS, UTE)`**，内存严格 $O(N)$（$L=128\text{K}$ 仅几百 KB）。
- **怎么跳块与计算**：
  - 预处理只需对每个长度 128 的 KV 块求这 4 个 1D 向量的块内 `max/min`（**纯 $O(N)$ 耗时，微秒级，完全不扫 $N^2$ 网格**）；
  - 内核走到 `(q_blk, kv_blk)` 时，仅凭 `block_max/min` 做 2 条整数比较，就能瞬间判出 **全空（直接跳过）/ 全满（免 Mask）/ 部分**；
  - 即使遇到部分块，也只需把长度为 128 的 `LTS/LTE` 1D 向量搬进片上跟行号做一次极轻的整数比较，**不用搬 16 KiB 的 2D 布尔块，也不会触发复杂 `mask_mod` 的 UB 溢出**！
- **对负载均衡的价值**：每一列/每一块的有效计算量直接就是区间长度差，可以极低成本算出精确负载。
- **局限**：无法表达**单列出现多个不连续空洞**的 Mask（例如动态随机 Top-k 块稀疏，或者同一列里穿插了多个分散的可见块）。

---

### 4. 异构几何切片集合（`AttnSlice` — MagiAttention）
面向多模态（`text_image`）、视频（`video` / Magi-1）、多文档拼接等**由有限个规则几何图形拼成的复杂 Mask**。

- **数据结构**：根本不建 $N \times N$ 网格，直接把整张 Mask 描述为一个很短的**切片列表**：
  ```text
  AttnSlice = (q_range=[q_s, q_e), k_range=[k_s, k_e), mask_type ∈ {Full, Causal, BiCausal, InvCausal})
  ```
- **直观例子**：
  - 本项目的 `window_sink`：只需拆成“左侧 `[0, L) × [0, 4)` 的 Full 窄竖条” + “对角带状切片”，**几个整数就表达完了**；
  - 本项目的 `text_image`（2 篇文档 + 2 段图像）：只需不到 10 个 `AttnSlice` 就能 100% 无损描述！
- **怎么跳块与计算**：内核压根不扫描空白区域，直接按切片列表执行（每个切片自带 `Full` 或 `Causal` 解析规则）——**零空块扫描、零布尔张量、零通用回调**。
- **对负载均衡的价值**：每个切片的有效计算面积可以直接用初等几何公式（矩形/三角形面积）在几微秒内精确解析算出，天然喂给最小堆求解器（Dispatch Solver），**完全不需要 D2H 回读稀疏计数表**！
- **局限**：非常适合几何结构化 Mask，但遇到完全不规则的动态 Top-k/Top-p 块稀疏时，切片数退化，仍需回到 BSR。

---

### 5. 进阶演进：逻辑-物理分离表示（Tessera, 2026）
上面几种方法（尤其是 BSR / Packed Boolean）有一个共同痛点：**Mask 的块大小被迫等于硬件矩阵乘 Tile 大小（`128×128`）**。
- 例如本项目 `window_sink` 里，只有 `k = 0..3` 共 4 列是 Sink，但为了凑满 `128×128` 物理 Tile，系统不得不为每个 Q 块算一整块 `128×128`（有效密度只有 $4/128 = 3.125\%$）。
- **Tessera 的做法**：逻辑 Mask 用细粒度（如 `16/32/64`）记录真实稀疏结构，执行前通过一层 **Physical Mapping Layer** 把多个极稀疏逻辑小块 **Combine（紧缩合并）** 进一个物理 Tile，或把重块 **Subdivide（细分）** 给多核，从根本上把“逻辑 Mask 表示”和“物理计算 Tile”解耦。

---

### 一张总表对比：选哪种表示？

| Mask 表示                                            | 内存复杂度               | `fresh` 构图耗时                | 表达能力                         | 主核 UB / HBM 压力          | 负载均衡权重获取                      | 对应本项目最适用场景                          |
| ---------------------------------------------------- | ------------------------ | ------------------------------- | -------------------------------- | --------------------------- | ------------------------------------- | --------------------------------------------- |
| **2D 稠密**                                          | $O(N^2)$                 | 低（直接生成）                  | 任意                             | 极高（无法跳空块）          | 无效（全稠密）                        | 仅极短序列参考                                |
| **BSR + `mask_in`**（Flex 原生）                     | 仅索引                   | 中~高（需扫 $N^2$）             | 任意 `mask_mod`                  | **UB 极易溢出**（复杂规则） | 读 `num_blocks`                       | 简单规则（纯 Causal/Window）                  |
| **BSR + Packed Boolean**（Mojo / Post11 `mask_out`） | 索引 + 部分块布尔        | 高（`1.2–5.5 ms`，扫 $N^2$）    | **任意 Mask（含 Top-k 块稀疏）** | UB 友好，多读 16 KiB/块     | 读 `num_blocks`（需设备端规划免 D2H） | **通用兜底路径**、动态块稀疏（MiniMax M3）    |
| **列式区间**（FlashMask）                            | **$O(N)$**               | **极低（微秒级，只扫 $O(N)$）** | 单列连续空洞的结构化 Mask        | **UB & HBM 均极低**         | 区间长度直接算                        | Causal / Window / Prefix / Doc Packing        |
| **几何切片**（MagiAttention `AttnSlice`）            | **$O(\text{\#slices})$** | **极低（微秒级，纯元数据）**    | 几何拼接型复杂 Mask              | **UB & HBM 均极低**         | 几何面积解析直算                      | `window_sink`、`text_image`、`video`、`cross` |

**落地到我们项目最实用的启发**：
不要指望一种表示打天下——最理想的架构是**两级表示**：
1. 对结构化复杂 Mask（`causal / window / window_sink / text_image / video`）走 **`AttnSlice` 或 FlashMask 区间快速路径**，把现在高达 `1.2–5.5 ms` 的 `fresh` 构图开销和 `full/partial` 双循环损耗直接打掉；
2. 对真正不可预测的动态块稀疏（如 MiniMax M3 / Top-k）保留 **BSR + Packed Boolean（并结合设备端规划 + Tessera 式的窄块/解耦优化）** 作为通用兜底。

### 维度 5：确定性与静态图兼容性（Determinism & Graph Capture）

- 训练场景往往要求反向梯度（尤其是 `dQ` / `dK` / `dV`）**逐位确定（Bitwise Deterministic）**，推理场景要求兼容 **CUDAGraph / ACL Graph** 以消除宿主机 Launch 开销。这直接约束了能否使用 `atomicAdd` 动态归约或无序动态工作窃取。
