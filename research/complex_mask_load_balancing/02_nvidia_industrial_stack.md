# 02. NVIDIA 工业界方案深度拆解（硬件原语 + 内核库 + 编译器）

NVIDIA 生态（FlashAttention 系列、CUTLASS、cuDNN、PyTorch FlexAttention + CuTeDSL 以及 Stream-K）代表了工业界处理复杂 Mask 与异构负载的最高工程水准。本章按时间与架构演进（Ampere → Hopper → Blackwell），逐一拆解其核间负载均衡的核心机制与代码级设计。

---

## 1. FlashAttention-2（Ampere/Ada, ICLR 2024, `arXiv:2307.08691`）

### 核心负载问题与解法
FlashAttention-1 仅在 `(Batch, Head)` 维度并行，当长序列搭配小 Batch/少 Head 时 SM 严重闲置；且 Causal Mask 导致前段 Q 块极轻、后段 Q 块极重。

FlashAttention-2 奠定了现代 Attention 核间并行的三项基础：
1. **引入序列维度并行**：将 Grid 扩展为 `(ceil(N_q / B_r), B * H_q)`，使长序列也能打满 GPU 全部 SM。
2. **Causal 逆序块遍历（Reverse Block Order / Program ID Remapping）**：
   - 若按 `bid = 0, 1, ..., NUM_M_BLOCKS - 1` 发射，最轻的块先上车，最重的块留在最后一波（Tail Wave），导致最后几十微秒只有极少数 SM 在跑满长度循环。
   - **逆序重映射**：

     $$
     \text{m\_block} = \text{NUM\_M\_BLOCKS} - 1 - \text{bid\_x}
     $$

     强制让计算量最大的底部 Q 块第一时间发射，把最轻的顶部 Q 块留作尾部填缝（本质是 Causal 场景下的零成本静态 LPT）。
   - 该技巧至今仍被 NVIDIA cuTile、Triton 和 CUTLASS FMHA 作为标准基础优化采用。
3. **反向传播（Backward）并行架构权衡**：
   - FA2 反向采用**单核融合策略**：外循环按 KV 块并行（各 CTA 独享 `dK/dV` 寄存器累加器，最后一次写出，无冲突），内循环遍历 Q 块并对全局 `dQ` 使用 **`atomicAdd`**（或分段缓冲区归约）。
   - **局限**：在复杂 Mask 下，静态 Grid 无法跨波次平滑异构块耗时；且反向 `dQ` 原子加在热点区域产生严重争抢与非确定性。

---

## 2. FlashAttention-3（Hopper SM90, NeurIPS 2024, `arXiv:2407.08608`）

在 NVIDIA Hopper (H100) 上，异步拷贝（TMA）和异步矩阵乘（WGMMA）的引入使得内核序幕（Prologue）和尾声（Epilogue）占比在短序列与稀疏块下高达 10%–15%。FA3 因此全面转向 **Persistent Kernel（持久化内核）+ 多种 Tile Scheduler**。

### 核心调度器族（FA3 源码架构）
FA3 抽象了统一的 `TileScheduler` 接口，根据 Mask 和形状特征在编译期/运行期切换不同调度器：

| 调度器类型 | 适用场景 | 工作原理 | 优缺点 |
|---|---|---|---|
| `SingleTileScheduler` | 均匀稠密短任务 | 1 CTA = 1 Tile，交由硬件 CTA 调度器自然分派 | 实现简单；无法跨 Tile 掩盖 Prologue/Epilogue |
| `StaticPersistentTileScheduler` | 均匀稠密 / 规整负载 | 固定启动 $P = N_{\text{SM}}$ 个常驻 CTA，每个 CTA 按固定步长 `tile_id += gridDim` 轮询取块 | 零同步开销、跨 Tile 隐藏尾声；**面对 Causal/Varlen/复杂 Mask 时严重失衡** |
| `DynamicPersistentTileScheduler` | **Causal / 局部稀疏 / 异构代价** | 固定启动 $P$ 个常驻 CTA，通过全局内存中的**原子计数器**（`atomicAdd(tile_count_semaphore, 1)`）动态领取下一个 `work_tile_id` | **核心突破**：跑完轻/空掩码块的 SM 立刻窃取下一个重块，自动抹平异构块耗时与波次尾效应；代价是少量原子竞争与跨 SM 非确定执行序 |
| `VarlenDynamicPersistentTileScheduler` | **变长序列（Varlen / Packing）+ Causal** | 结合打包序列累积长度 `cu_seqlens`，通过动态原子队列跨 Batch 边界派发有效 Tile，自动跳过无效 Padding | 彻底解决不同文档长度悬殊导致的整批失衡 |
| `SingleTileLPTBwdScheduler` | 反向传播 Causal / Varlen | 在反向核中引入基于 LPT 顺序的 Tile 映射，优先调度最重列块 | 压低反向长尾，同时避免动态队列带来的反向写序混乱 |

### Warp Specialization 与调度解耦
在 Hopper 上，FA3 将一个 CTA 内的 Warp Group 分为 **Producer（仅负责 TMA 搬运 + 向 TileScheduler 请求下一个 Tile）** 与 **Consumer（仅负责 WGMMA + Softmax）**。当一个 Tile 因 Mask 提前结束时，Producer 可以立刻异步领取下一个 Tile 的 Q/K/V，将调度延迟完全隐藏在当前 Tile 的 Epilogue 中。

> **关键教训（来自 FA3 论文）**：FA3 论文坦诚指出，其早期 FP8 版本未接入动态 Persistent Scheduler，结果在**短序列 + Causal Mask** 上反被 NVIDIA cuDNN 击败——这直接证明了即使单块算力翻倍，核间负载均衡仍是短/中序列复杂 Mask 的胜负手。

---

## 3. FlashAttention-4（Blackwell SM100, 2026, `arXiv:2603.05451`）

2026 年 3 月发布的 **FlashAttention-4**（Zadouri, Hoehnerbach, Shah, Liu, Thakkar, Tri Dao）针对 Blackwell (B200/GB200) 的非对称硬件扩展（Tensor Core 算力翻倍但共享内存带宽和指数 SFU 单元原地踏步），在核间负载均衡领域提出了最具理论与工程深度的两项突破：**L2-Constrained LPT 调度器** 与 **Blackwell CLC 集成**。

### 突破一：L2-Aware LPT（L2 缓存感知的最长处理时间优先调度）

在经典的并行机调度理论（Graham 1969）中，将任务按耗时降序排列再动态派发给最早空闲机器（**LPT**）可保证最坏 Makespan 不超过最优解的 $\frac{4}{3} - \frac{1}{3P}$。

但 **FA4 发现朴素全局 LPT 在 GPU 上会适得其反**：
- 在 Varlen + Causal 场景下，如果把全 Batch、全 Head 中最重的 Tile 挑出来优先跑，同一时刻活跃的 $P$ 个 SM 会分散访问几十个不同 Batch 和 Head 的 KV 张量，彻底撑爆 GPU L2 Cache，导致 HBM 访存带宽打满、整体变慢！

**FA4 的 L2-Constrained LPT 算法**：
1. **估算单头 KV 工作集（Working Set）**：根据序列长度和头维度估算单个 KV Head 的数据量，结合 GPU L2 容量确定一个 **L2-Sized Head Section**（每组包含的连续 Head 数量 $S_{\text{head}}$），确保并发执行的 SM 共享的 KV 数据总和驻留在 L2 内。
2. **维序 Swizzle（Batch 外置 + Section 分块 + 组内逆序 LPT）**：
   - 将 **Batch 作为最外层维度**（对于 Varlen，先在轻量预处理中按序列有效计算量做 **虚拟批索引重排 `virtual_batch -> actual_batch`**，把最长文档排在最前）；
   - 在每个 Batch 内按 L2 友好大小切分 Head Section；
   - 在每个 Head Section 内，按 **M-block 降序（重任务优先）** 遍历 Q 块。
3. **效果**：在保持 LPT 低尾效应的同时，使同一时刻处于飞行状态的 SM 高度复用相同的 KV 块，**大幅提升 L2 命中率**（论文在 Hopper 和 Blackwell 上均验证了该调度器的通用收益）。

```mermaid
flowchart TD
    V["Varlen 轻量预处理: 按有效工作量降序建立 Virtual Batch -> Actual Batch 映射"] --> S["按 L2 容量估算切分 Head Section (确保并发活跃 KV 工作集 <= L2 容量)"]
    S --> L["Section 内部按 M-Block 降序遍历 (重 Causal 块先发, 轻块尾部填缝)"]
    L --> D["动态派发 (Hopper 原子队列 / Blackwell CLC)"]
```

### 突破二：反向传播的 2-CTA MMA 与确定性调度
- 在 Blackwell 上，FA4 利用 **2-CTA MMA 模式**（两个相邻 CTA 协同完成单个大矩阵乘，通过分布式共享内存交换数据）和片上 **Tensor Memory (TMEM)**，大幅降低反向传播的共享内存流量与 `dQ` 原子加冲突。
- 针对复杂块稀疏（FlexAttention 后端），FA4 支持显式计算 `compute_dq_write_order=True`，通过确定性调度顺序消除并发写 `dQ` 时的浮点累加非确定性。

---

## 4. NVIDIA Blackwell Cluster Launch Control (CLC) 与 CUTLASS FMHA

Blackwell (SM100) 在硬件架构层面彻底重写了 GPU 的动态负载均衡方式，核心即 **Cluster Launch Control (CLC)**，已在 CUTLASS 3.x/4.x（如 `examples/77_blackwell_fmha`）和 CuTeDSL 中全面落地。

### 为什么软件 Persistent Scheduler 仍有缺陷？
1. **全局原子锁瓶颈**：当短序列或高稀疏块导致每个 Tile 执行仅数微秒时，上百个 SM 高频争抢同一个全局内存 `atomicAdd` 地址会造成 L2 原子序列化开销。
2. **CTA Drift（多租户/异步负载漂移）**：传统静态 Persistent Kernel 在 Launch 时锁死 $P$ 个常驻块；若 GPU 上有其它并发 Stream/通信核（如 NCCL）占用了部分 SM，静态映射的 Persistent Kernel 会出现严重空洞与漂移。

### Blackwell CLC 的硬件工作流
CLC 的精妙之处在于**“启动完整逻辑网格，但由运行中的常驻 Cluster 异步窃取尚未启动的网格坐标”**：
1. 宿主机按逻辑 Tile 网格维度正常启动 Kernel（如同非持久化核一样），硬件网格调度器持有所有待发射的 Cluster ID。
2. 已在 SM 上运行的 Worker Cluster 完成一个 Tile（例如一个高度稀疏的 Mask 块）前，通过专用 PTX 硬件指令 `clusterlaunchcontrol.try_cancel`（在 CuTeDSL 中封装为 `PipelineClcFetchAsync` 的 `issue_clc_query()`）向硬件调度器发异步请求：“**如果队列里还有没启动的 Cluster，请取消它并把它的网格坐标 (`ClcID`) 直接交给我！**”
3. 硬件异步返回 `clc_response()`：
   - 若成功：当前 SM 无需退场/重做 Prologue，立刻在本地复用寄存器与 TMA 状态处理新领到的 Tile；
   - 若失败（待处理网格已空）：当前 Worker 退出。

**CLC 对复杂 Mask 负载均衡的意义**：
- **零软件全局原子开销**：工作队列完全由片上硬件调度器维护；
- **零 Host/Device 预规划延迟**：无论 Mask 多么动态、块内耗时多么不可预测（如部分块含复杂 `score_mod` 或不规则稀疏），先算完的 SM 立刻硬件窃取下一块；
- **兼具 Persistent 的低序幕开销与非 Persistent 的弹性负载均衡**。

---

## 5. PyTorch FlexAttention + FlashAttention-4 / CuTeDSL（2024–2026）与 cuDNN

### FlexAttention 的 BlockMask 机制（`arXiv:2412.05496`）
FlexAttention 将任意用户定义的 Python 规则 `mask_mod(b, h, q_idx, kv_idx)` 与块级稀疏执行解耦：
- **块稀疏行（BSR）元数据**：预处理 `create_block_mask` 将 $N \times N$ 逻辑空间按 `(BLOCK_M, BLOCK_N)` 划分为三类块，生成压缩索引：
  - `kv_num_blocks[b, h, q_blk]` 与 `kv_indices[b, h, q_blk, :]`（部分块列表）；
  - `full_kv_num_blocks` 与 `full_kv_indices`（全有效块列表，内核中完全跳过 `mask_mod` 评估）；
  - 反向传播对称提供转置列索引 `q_num_blocks` 与 `q_indices`（以及 `full_q_*`）。
- **2026 年演进（FlexAttention + FA4 Backend）**：
  - PyTorch 2.11+ 通过 Inductor 将 `mask_mod` / `score_mod` 直接编译进 **CuTeDSL**，原生调用 **FlashAttention-4** 异步流水线（相较 Triton 后端提速 `1.2×–3.2×`）。
  - 在 Blackwell 上直接复用 **CLC 动态调度器** 解决不同 `q_blk` 的 `kv_num_blocks` 差异悬殊导致的核间失衡。

### 基于 Prefix-Sum + Closed-Form `divmod` 的块稀疏均衡映射（MiniMax M3 / TLX Block Attention）
在没有硬件 CLC（或需要严格确定性、零原子竞争）的块稀疏场景（如 PyTorch 生态的 TLX / MiniMax M3 CuTeDSL Block-Sparse 内核）中，一种极为优雅的**静态/设备端确定性负载均衡技巧**被广泛采用：
1. 计算每个 Q 块（或每个头）的非空 KV 块数量的前缀和 `prefix_sum`（可在设备端用极快并行 Scan 完成）。
2. 将所有活跃 `(q_blk, kv_blk)` 计算块展平，按总工作量均分为固定区间，或通过预计算偏移量 + 闭式 `divmod` 算术把连续工作区间直接映射到各个 SM Program 实例。
3. **优点**：彻底消除尾部波次不均，无需 Host 回读，适合动态块稀疏推理与训练。

### NVIDIA cuDNN FMHA
cuDNN 9.x 的 SDPA/FMHA 引擎内置了基于启发式与微基准自动选择的 Tile Scheduler 矩阵：
- 自动识别 Causal / Right-Aligned / Left-Aligned / Sliding Window / Varlen / Padding Mask；
- 结合 **Block Order Remapping**、**Persistent Work Queues**（Hopper）与 **CLC**（Blackwell），并在极短查询/长 KV 场景下自动切换 **Split-KV（Flash-Decoding）** 路径以打满 SM。

---

## 6. Stream-K（NVIDIA Research, ASPLOS 2023, `arXiv:2301.03598`）

虽然 Stream-K 最初为稠密 GEMM 提出，但它是后续几乎所有**细粒度 Attention 负载均衡论文（LeanAttention、FlashInfer、FlashMLA、POD-Attention）的共同思想母体**。

### 核心思想：从“Output-Centric”转向“Work-Centric”
- **传统 Data-Parallel / Output-Centric**：每个输出 Tile 独占一个 CTA。若输出 Tile 数为 32、SM 数为 28，则产生 4 块尾波（24 个 SM 闲置，利用率暴跌至 $\frac{32}{56} = 57\%$）。
- **Split-K**：把所有输出 Tile 都沿归约维 $K$ 切成 $S$ 份（例如 $S=2$ 变成 64 块），虽然填满了一部分空隙，但**给全部 32 个 Tile 都强加了归约开销**，且 $64 \bmod 28 = 8$ 仍未完全对齐！
- **Stream-K（Work-Centric）**：
  - 将全部输出 Tile 的所有内循环迭代步（MAC-iterations）视为一个连续一维工作流，总步数 $W = M_{\text{tiles}} \times K_{\text{iters}}$；
  - 将 $W$ **精确均分**给 $P$ 个 SM，每个 SM 严格执行 $\lfloor W/P \rfloor$ 或 $\lceil W/P \rceil$ 步；
  - 大多数输出 Tile 仍完全落在单个 SM 内（**零归约开销**），**只有极少数恰好跨越两个 SM 边界的输出 Tile** 才需要通过轻量原子/临时缓冲区合并部分累加结果！

> **对复杂 Mask Attention 的深刻启示**：在复杂 Mask 下，每个输出 Tile 的内循环步数 $k_i$ 本就不相等（不再是常数 $K_{\text{iters}}$）。把 Stream-K 推广到**变长工作流** $W = \sum_{i=1}^M k_i$，按 $W/P$ 对前缀和 $S_i = \sum_{j \le i} k_j$ 做均匀切分，就能**同时解决三大顽疾**：① 单个超重块（如 `KV0` 权重 8）自动被切给多个核并行；② 轻块自动合并给同一个核消除波次量化；③ 绝大多数普通块完全不跨核边界、零归约开销！

---

## 7. 深入补充：NVIDIA GPU 上的自旋锁（Spinlock / Semaphore）与确定性计算权衡

在阅读 FlashAttention、CUTLASS Stream-K 和动态调度器源码时，经常会同时看到两类容易混淆的同步原语：**`atomicAdd`** 与 **全局内存自旋锁 / 信号量（Spinlock / Ticket Semaphore）**。本节系统拆解其底层机制、确定性权衡、三大死锁陷阱，以及对 Ascend NPU 的工程警示。

### 7.1 先区分两类 `atomicAdd`：并非所有原子操作都会破坏确定性

| `atomicAdd` 类型 | 典型位置 | 是否破坏数值确定性？ | 原因 |
|---|---|---|---|
| **调度器整数 `atomicAdd`** | FA3 `DynamicPersistentTileScheduler` 领取 `tile_id` | **否**（对无写冲突核） | 只要每个 Tile 写入互不重叠的输出内存（如 Forward、独立 `dQ` / `dK-dV` 核），领号顺序只影响时间，不改变任何浮点累加顺序与最终 bit |
| **反向梯度浮点 `atomicAdd`** | FA2 / FA3 / FA4 单核反向累加 `dQ` | **是** | IEEE-754 浮点加法不满足结合律 $(a+b)+c \neq a+(b+c)$；并发 CTA 到达顺序不固定，导致尾数 ULP 漂移 |

> **工业界现状**：大规模预训练默认以 **`deterministic=False`** 追求极致吞吐；逐位确定性（Bitwise Determinism）为按需开启的 Opt-in 模式，但在 **2025–2026 年的在线强化学习（RLHF / GRPO）、Loss Spike 排障与审计级推理** 中正变得越来越重要。

### 7.2 为什么 NVIDIA GPU 上必须用“自旋锁 / 信号量忙等”？

GPU **没有操作系统级的线程阻塞与睡眠唤醒机制（无 CPU `mutex` 挂起）**。当不同 SM 上的并发 CTA 存在跨块顺序依赖，而又超出了片上 SMEM / Cluster 屏障覆盖范围时，软件层面唯一手段就是**基于全局内存（L2）的忙等自旋锁 / 票号信号量**：

1. **FlashAttention-2/3/4 确定性反向（`dq_semaphore`）**：
   - 在 `deterministic=True` 下关闭 `dQ` 并发浮点 `atomicAdd`，改为按固定序号 `0, 1, 2, ...` 在 `dq_semaphore` 上排队：后到的 CTA 自旋等待 `val == my_turn`，进入临界区串行累加 `dQ`，写完后递增信号量放行下一个 CTA。
2. **CUTLASS Stream-K 跨 CTA 归约（Fixup / Barrier）**：
   - 跨越 SM 边界的输出 Tile 由多个 CTA 分别计算部分和写入 Workspace，主控 CTA 在全局 `barrier` 标志上自旋，待前驱 CTA 全部 `release` 后再合并最终结果。
3. **跨 CTA 软件互斥临界区**：基于 `atomicCAS` 的互斥自旋锁。

### 7.3 工业级 GPU 自旋锁的 4 条底层铁律

在 GPU 上绝对不能写成普通的 `while (*lock != expected);`（轻则打爆 L2，重则死循环）。CUTLASS (`SystemBarrier`) 与 FlashAttention (`dq_semaphore`) 的标准实现必须满足以下 4 条硬件规则：

1. **必须绕过 SM 私有 L1 缓存（L1 核间不保证一致性）**：
   - 各 SM 的 L1 Cache 是私有的，**全局一致点（Point of Coherence）在 L2**。普通 `load` 会把旧值缓存死在 L1 里，永远读不到其他 SM 释放锁的新值。
   - 必须使用 PTX **`ld.global.acquire.gpu`**（或旧架构 `ld.cg`）强制穿透 L1 直读 L2。
2. **严格的 Acquire–Release 内存序**：
   - 生产者写完 `dQ` 或 `Workspace` 后，必须使用 **`red.release.gpu.global.add` / `st.release.gpu`**（或 `__threadfence()` + 原子写）更新信号量，保证数据写入先于信号量对全卡可见；
   - 消费者用 **`ld.acquire.gpu`** 读到目标值后，才能安全读取数据。
3. **仅单 Leader 线程自旋 + 块内同步（严禁全 CTA 轮询）**：
   - 若整个 CTA 的 128/256 个线程一起 `while` 轮询同一地址，会瞬间制造百倍 L2 流量风暴；
   - 标准写法是仅由 **`threadIdx.x == 0`** 单线程自旋，其余线程在片上 `__syncthreads()` / `bar.sync` 处静止等待，拿到锁后再广播唤醒全 CTA：

```cuda
// CUTLASS / FlashAttention 风格跨 CTA 票号信号量自旋标准范式（示意）
__device__ __forceinline__ void semaphore_wait_eq(int* sem_ptr, int expected) {
    if (threadIdx.x == 0) {
        int val;
        unsigned int sleep_ns = 32;
        do {
            // 1. 穿透私有 L1，带 acquire 语义直读 L2
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(val) : "l"(sem_ptr));
            if (val != expected) {
                // 2. Volta+ (SM70+) 硬件退避，主动让出 Warp 发射槽与 L2 带宽
                __nanosleep(sleep_ns);
                sleep_ns = min(sleep_ns * 2, 1024u);
            }
        } while (val != expected);
    }
    // 3. 其余线程仅在片上屏障等待，避免百倍 L2 读放大
    __syncthreads();
}

__device__ __forceinline__ void semaphore_release_add(int* sem_ptr, int inc) {
    __syncthreads(); // 确保本 CTA 所有线程对 dQ / Workspace 的写入全部完成
    if (threadIdx.x == 0) {
        // 带 release 语义的全局原子加，确保数据可见后再放行下一个 CTA
        asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(sem_ptr), "r"(inc));
    }
}
```

4. **使用硬件退避指令 `__nanosleep(ns)`（Volta SM70+ `nanosleep.u32`）**：
   - 紧密空转会疯狂发射 L2 读请求、霸占 SM Warp Scheduler 发射槽，甚至饿死同 SM 上的其他 Warp；`__nanosleep` 允许自旋 Warp 主动让出几十纳秒执行窗口。

### 7.4 GPU 自旋锁的 3 大死锁与性能陷阱

1. **Grid 占满死锁（Occupancy / 非抢占式调度死锁 —— 最致命）**：
   - GPU 对 CTA 采用**非抢占式调度**：一个 CTA 上了 SM，只要不退出，就不会让位给队列中尚未启动的 CTA。
   - 若芯片最多同时驻留 132 个 CTA，而 Launch 了 500 个 CTA；一旦正在 SM 上运行的 132 个 CTA 全都在自旋等待还在队列中排队的 CTA #200 释放信号量，就会发生**永久死锁（GPU Hang）**！
   - **规避铁律**：要么限制 **`gridDim <= 最大常驻 CTA 数`**（持久化核），要么严格保证**锁依赖构成无环 DAG，且生产者发射顺序绝不晚于消费者**。
2. **Warp 内分支发散死锁（Lockstep vs Independent Thread Scheduling）**：
   - **Volta 之前（SIMT Lockstep）**：同 Warp 内若 Thread 0 拿到 `atomicCAS` 锁而 Thread 1 在 `while` 自旋，硬件强制等 Thread 1 跳出循环才继续执行 Thread 0 的解锁路径，**100% 瞬间死锁**。
   - **Volta+（ITS 独立线程调度）**：每线程虽有独立 PC，但硬件不保证公平调度，在复杂分支或 Warp Specialization 下仍可能活锁/饥饿。工程铁律是**严禁同 Warp 内多线程争同一把自旋锁**。
3. **流水线气泡与吞吐暴跌**：
   - 在 `dq_semaphore` 这类强顺序串行锁下，只要上游 CTA 处理重块（如 Causal 长循环），下游十几个 SM 全部卡在自旋锁上空转。
   - 实测 **FlashAttention-3 开启 `deterministic=True` 在部分形状下吞吐暴跌最高达 37.9%**；直到 **FlashAttention-4 (2026)** 结合 **2-CTA MMA + Head/Batch Swizzle + Causal 降序 Q 块调度（`compute_dq_write_order`）**，才将确定性模式的吞吐拉回非确定峰值的 **85%–90%**。

### 7.5 硬件替代演进与对 Ascend A5 NPU 的直接警示

- **NVIDIA 新架构的演进趋势**：正在尽可能用硬件原语消灭全局内存自旋锁——Hopper/Blackwell 在同一 Thread Block Cluster 内改用**分布式 SMEM `mbarrier` 硬件异步屏障**；Blackwell 动态调度改用 **CLC 硬件工作窃取**；仅跨 Cluster 的全局有序归约（如 `dq_semaphore`）仍需 L2 信号量自旋。
- **对本项目 Ascend A5 NPU 的核心警示**：
  - Ascend A5 仅有 **28 个物理核组**，同样属于**非抢占式独占执行**，且**没有 GPU 的同核多 Warp 切换与 `__nanosleep` 退避原语**。
  - 若在 A5 上模仿 `dq_semaphore` 用 GM 自旋锁（或 `sync_block_lock`）做跨核串行归约，不仅极易触发核组占满死锁，而且任意一个核组忙等就会直接堵死芯片 $1/28$ 的珍贵算力。
  - 因此，A5 上做确定性 Split-Q / Split-KV 归约**应坚决避开核内跨核自旋锁**，优先采用 **FlashInfer / FlashMLA 范式**——主核无锁写入固定小 Workspace 槽位，随后由独立的极轻归约核按固定槽位顺序合并（核间由 Stream 天然同步，核内零自旋）。
