# 05. Ascend A5 NPU 架构映射与本项目落地路线图

前四章全面调研了 NVIDIA 工业界与学术界处理复杂 Mask 负载均衡的方法体系。本章将其与本项目在 **Ascend 950PR (A5)** 上已获得的实测证据（见 [STUDY.md](../../npu_env/flex_study/STUDY.md) 与 [B12_RESEARCH_ANALYSIS.md](../../npu_env/flex_study/B12_RESEARCH_ANALYSIS.md)）逐一对齐，回答两个关键问题：

1. **NVIDIA 的哪些技术可以直接照搬，哪些必须因 NPU 架构差异而重构？**
2. **针对本项目已暴露的五大核心瓶颈，分阶段最具性价比的工程落地路径是什么？**

---

## 1. NVIDIA GPU（Hopper/Blackwell）与 Ascend A5 NPU 的架构差异对照

| 硬件/系统维度 | NVIDIA Hopper (H100) / Blackwell (B200) | Ascend 950PR (A5) 本项目实测环境 | 对负载均衡设计的决定性影响 |
|---|---|---|---|
| **计算核心规模** | H100: 132 SM；B200: 148 SM | **28 Cube 核组 / 56 Vector 核**（1:2 配比） | 核数较少（28），**单核长尾与波次量化（如 `32 % 28 = 4`）的相对放大效应比百核 GPU 更剧烈**，但也使设备端轻量调度表极小（仅 28 行）！ |
| **片上存储结构** | SMEM (~228 KiB) + 寄存器 + Blackwell TMEM，统一编程视图 | 严格分层的独立物理片上存储：**L1 = 512 KiB、L0C = 256 KiB、UB = 248 KiB**，不可互换 | 任何 Split-KV/Split-Q 的中间累加与归约、动态 Mask 评估临时张量都受 **248 KiB UB 与 256 KiB L0C 硬约束**（本项目已实测 `mask_in` 触发 512 KiB UB / 384 KiB L0C 溢出） |
| **核内计算流水** | Warp Specialization（Producer/Consumer 异步 TMA+WGMMA） | **Cube（矩阵乘）与 Vector（Softmax/Mask/归约）分离异步流水** | 不仅需核间负载均衡，还需保持单核内 Cube-Vector 流水满载；过短的内循环或 `full/partial` 双循环切换会瞬间拉低 `aic_mac_ratio` |
| **动态硬件调度原语** | Blackwell 拥有硬件原生 **CLC**；Hopper 支持高速 L2 原子队列 | **无 Blackwell CLC 硬件工作窃取原语** | 必须依靠**设备端确定性规划（Prefix-Sum / Split-Table）**或**软件持久化原子任务队列**替代硬件 CLC |
| **宿主机 Launch 与 D2H 开销** | CUDAGraph 可将整步 Launch 压至数微秒 | Eager Python 下单步宿主机开销高达 **`~340–400 µs`**；D2H 读计数 + CPU 装箱耗时 **`~400–600 µs`** | **铁律**：凡涉及 D2H 同步的 Host 侧调度器，在 `K=1` 新鲜 Mask 或短序列场景下必然负优化！调度规划必须**留在设备端**，且执行路径必须兼容静态图/编译图 |

---

## 2. 本项目实测痛点 × 学术界/NVIDIA 对应解法精准映射

结合 [STUDY.md](../../npu_env/flex_study/STUDY.md) 和 [B12_RESEARCH_ANALYSIS.md](../../npu_env/flex_study/B12_RESEARCH_ANALYSIS.md) 中的定量证据，逐一映射技术解法：

### 痛点 1：/
* **本项目实测现象**：
  - 在 `B=1, L=1024, 12Q/4KV, 128×128` 下，`window → window_sink` 仅增加 4 个全局 sink 列，就使 `KV0` 的 Q 块权重从 `3` 暴涨至 `8`。
  - **Mojo direct-only tasklist** 虽然靠 heavy-light 装箱把 `window` 压到 `max/mean = 1.314`，但面对不可拆分的权重-8 `KV0` 块时束手无策，被硬锁死在 8 步串行下界（`max/mean` 飙升至 `1.910`，`dK/dV` 暴涨 `+60.2%`）。
  - **post11** 未开启拆分策略，核 0 同时背负 `KV0(8) + 尾块(3)`，`max/mean` 达 `2.114–2.132`。
* **对应最佳借鉴**：**FlashInfer（Algorithm 1 阈值切分）+ LeanAttention / Stream-K（选择性跨核拆分）+ FlashMLA（按需 `num_splits`）**
* **NPU 定制方案——“选择性热点 Split-Q（Selective Split-Q for `dK/dV`）”**：
  - **不要一刀切对所有 KV 块做 Split-Q**（否则归约开销与 Workspace 爆炸，且可能触发 UB 溢出）；
  - 仅对权重超过目标均载阈值 $T_{\text{split}} = \lceil \gamma \cdot \frac{\sum w_i}{P} \rceil$（如 $\gamma = 1.2$）的**极少数热点 KV 块**（如 `KV0` 4 个头）沿 Q 维拆分为 $s_i = \lceil w_i / T_{\text{split}} \rceil$ 个子任务（例如权重 8 拆为 `4 + 4`），其余轻块保持 whole-task 零归约！
  - 仅需为这极少数被拆分的热点块分配极小的局部 `dK_part / dV_part` 归约槽位（4 块 × 2 份 = 仅 8 个 `128×128` 块，几十 KiB 级别！），主核末尾或极轻归约核求和写回。
  - **预期收益**：将 `window_sink` `dK/dV` 最慢核权重从 `8` 压降至 `4`（理论 `dK/dV` 主核提速可达 `35%–45%`），且**不产生全局大 Workspace 或 UB 溢出风险**。

### 痛点 2：Host 侧 D2H 回读 + CPU 装箱耗时 `0.4–0.6 ms`，在新鲜 Mask (`K=1`) 下反超核内收益
* **本项目实测现象**：
  - 在 `STUDY.md` 的 `L=4,096, K=1` 全 15 组新鲜 Mask 配对中，**无规划开销的 Round-Robin 反而比带权重装箱的 Mojo 快 `5%–22%`**！根本原因就是 Host 规划需要把稀疏计数从 NPU D2H 拷贝回 CPU，打破异步流水并产生 `0.4–0.6 ms` 同步墙钟成本。
* **对应最佳借鉴**：**FlashInfer Device/Async Planning + MiniMax M3 Prefix-Sum/`divmod` 闭式映射 + FlashAttention-3 Dynamic Persistent Queue**
* **NPU 定制方案（两条并行可选路线）**：
  - **路线 2A（确定性设备端轻量规划器 — 首推）**：
    - 既然 A5 仅有 **28 个 Cube 核组**，直接在 NPU 上用 1 个极轻单核/小核 Kernel（Vector/Scalar 单元，耗时预计 `< 10–15 µs`）直接读取片上/HBM 里的 `kv_num_blocks / q_num_blocks` 计数，完成**前缀和 + 阈值 Split + LPT/贪心装箱**，原地写出固定形状的 `task_table` 到设备 Workspace！
    - **零 D2H、零 H2D、零 Host 同步**，把 `400–600 µs` 的规划瓶颈直接压缩 30–50 倍！
  - **路线 2B（Persistent 原子工作窃取队列 — 适用于 Forward 与不需要严格写序的动态场景）**：
    - 模仿 **FA3 `DynamicPersistentTileScheduler`**，在设备内存放一个按 LPT 粗排（或逆序）的任务列表指针，28 个常驻核通过设备原子计数器动态领取下一个任务块。
    - 优势：无需预先建模精确块耗时（自动吸收 `full` vs `partial` 的实际时间差异）；注意需验证 Ascend A5 全局原子指令延迟及反向确定性要求。

### 痛点 3：块内有效密度 `E/E_tile` 暴跌（低至 `0.385`）与 `full/partial` 双循环切换损耗
* **本项目实测现象**：
  - `window_sink (W=170)` 在 `128×128` 块下，新增 5 个 sink 块每块仅 `4/128 = 3.125%` 有效元素，拉低全图有效密度至 `0.385`。
  - `W=256` 存在 `7 full + 14 partial`，导致 Flex 内核进入两条独立循环，反而比全 partial 的 `W=204` 慢 `20%–27%`、`aic_mac_ratio` 跌 `0.10`。
* **对应最佳借鉴**：**Tessera（逻辑-物理块解耦：Combine / Subdivide）+ FlashMask（列式区间跳过）+ MagiAttention（`AttnSlice`）**
* **NPU 定制方案**：
  - **Sink / Prefix 独立窄列通道（Tessera Combine 思想的最小化落地）**：对于 `window_sink` 或 `text_image` 的全局前缀列（仅 $G \in [4, 16]$ 列），不必为了这 4 列把 128 列的完整矩阵乘重复跑遍全部 Q 块；在物理执行上可将前 $G$ 列以窄块（如 `B_N_sink = 16/32`）或融合进局部循环尾部一次性处理，直接削减 90%+ 的无效填充 FLOPs，并同时消除 `KV0` 的列热点！
  - **统一循环或区间掩码替代双循环（FlashMask 思想）**：对于可用起止列/行区间表达的 `window / causal / text_image` 块，探索用轻量区间边界裁剪（代替 `full/partial` 两套循环切换和沉重的布尔 `mask_out` 张量读写），减少主核内循环建置损耗与 `post11` 高达 `~51 µs` 的 `mask_compact` 辅助核开销。
  - **自适应逻辑-物理粒度解耦（Tessera 中期方向）**：对于短序列或高稀疏块，解耦逻辑块（`64` 或 `32`）与计算 Tile（`128`），通过离线查表（Profile-Guided Regime Selection）在 `BLOCK_N=64`（本项目已验证可把 SWA 活跃核从 16/28 拉满到 28/28）与 `BLOCK_N=128` 间自动切换。

### 痛点 4：只看块计数均衡，忽略 L2/KV 复用（长序列瓶颈）
* **本项目实测现象**：在 `L=16,384` 上，纯贪心重排对总耗时增益微弱（甚至个别种子略慢于 Round-Robin），除了模型本身已较均衡外，打乱 `(Head, Block)` 顺序也会削弱 L2 中 KV 的多核复用。
* **对应最佳借鉴**：**FlashAttention-4 L2-Constrained LPT** + **FlashMask-3 HCC-IPO**（$\epsilon$ 容差交换）
* **NPU 定制方案**：
  - 在设备端规划器中，将同一 `kv_head`（及其共享的 $G$ 个 Q 头）作为 **L2 亲和分组（Section）**；
  - 优先在同 `kv_head` 分组内做 LPT 降序排布，仅当跨组不均衡度超过 $\epsilon$（如 `5%–8%`）时才允许跨组借调核组。这样既保住负载均衡，又最大化多个 Q 头对同一 KV 块的片上 L2 复用。

### 痛点 5：短序列端到端墙钟被宿主机框架开销淹没（占空比仅 `3%–22%`）
* **本项目实测现象**：`B12_RESEARCH_ANALYSIS.md` 实测在 `L=1024 ready` 档，设备有效占空比仅 `6.7%–22%`，`post11` 虽然设备主核更慢，却凭借 `torch.compile(fullgraph=True)` 减少了 Python Eager 发射开销而在端到端墙钟上反超 Mojo！
* **对应最佳借鉴**：**FlashInfer 的 Plan/Run 静态图解耦范式**
* **NPU 定制方案**：
  - 所有设备端规划器输出的 `task_table`、`split_meta`、`reduce_workspace` 必须采用**固定最大容量（定长 Shape + 有效计数标量）**接口；
  - 使“设备端规划 → 主核（Forward / dQ / dK-dV）→ 条件归约核”整条链路能够完整捕获进 **ACL Graph / `torch.compile` 静态图**，避免在 Eager Python 层逐次调用 `zeros_like` / `empty_like` / `autograd.Function` 导致数百微秒发射空档。

---

## 3. 分阶段工程落地路线图（面向本项目 `hw/950-perf`）

```mermaid
flowchart LR
    P1["Phase 1: 零 D2H 与热点拆分 (1-2 周, 高 ROI)"] --> P2["Phase 2: 局部性协同与静态图化 (2-4 周, 端到端传导)"]
    P2 --> P3["Phase 3: 掩码抽象与逻辑-物理完全解耦 (长期架构演进)"]
```

### Phase 1：消除 D2H 同步 + 选择性热点 Split-Q（最优先、立竿见影）
1. **设备端轻量规划 Kernel**：将当前 Mojo A5 中 CPU 侧的 `build_q_tasklist` / `build_dkdv_tasklist` 逻辑迁移为一个纯设备端小核（输入 `kv_num_blocks` / `q_num_blocks`，输出定长 `task_table`，零 D2H 同步）。
   - **验收指标**：`L=4,096 K=1` 新鲜 Mask 下，不再出现 Round-Robin 反超 Mojo 的倒挂现象，规划耗时从 `400–600 µs` 降至 `< 20 µs`。
2. **`dK/dV` 选择性热点 Split-Q**：在设备端规划器中加入阈值判断——仅对权重满足 $w_i > 1.25 \times \text{mean}$ 的热点 KV 块（如 `window_sink` 中的 `KV0`）沿 Q 维二等分/多等分，写入定长小归约缓冲区并由融合/轻量归约核累加回 `dK/dV`。
   - **验收指标**：健康卡 `1650 MHz` 下，`window_sink` `dK/dV` 核间 `max/mean` 从 `1.91` 压降至 `< 1.25`，主核耗时缩短 `30%+`，且严格满足 $\text{UB} \le 248\text{ KiB}$、$\text{L0C} \le 256\text{ KiB}$ 与确定性精度验证。

### Phase 2：L2 感知调度 + 静态图/ACL Graph 兼容（让主核提速传导到端到端）
1. **L2-Constrained LPT（借鉴 FA4）**：在规划器中引入 `kv_head` 亲和分组与 $\epsilon$ 松弛交换，在长序列（`L=16,384` / `32,768`）验证 HBM 访存带宽与 L2 命中率提升。
2. **Plan/Run 静态图化（借鉴 FlashInfer）**：消除 Eager 路径中的动态 Shape 与零碎 `zeros_like` 辅助算子（把清零融合进规划或主核首步），接入静态编译图/ACL Graph，把短序列 `ready` 阶段 `60%–85%` 的宿主机空档打下来。
3. **动态持久化队列原型对比（借鉴 FA3）**：针对无需严格写序的 Forward 阶段，原型化对比“设备端静态规划表” vs “28 核原子计数器 Work-Stealing”在 `text_image / video / block-sparse` 上的真实硬件耗时。

### Phase 3：掩码表示升级与逻辑-物理粒度解耦（攻克有效 MFU 天花板）
1. **几何切片 / 区间表示快速路径（借鉴 FlashMask + MagiAttention `AttnSlice`）**：针对结构化复杂 Mask（`causal / window / window_sink / text_image / video`），跳过 $O(N^2)$ 网格扫描和笨重的布尔 `partial_mask` 预计算，改用 $O(N)$ 区间或 `AttnSlice` 描述，消除 `fresh` 模式下高达 `1.2–5.5 ms` 的构图大头以及 `full/partial` 双循环损耗。
2. **逻辑-物理块解耦（借鉴 Tessera）**：实现离线 Profile 查表，对极稀疏热点列（Sink）做窄块通道处理，对不规则动态块稀疏（如 MiniMax M3 / Top-p）实现逻辑小块（32/64）向物理大 Tile（128）的动态合并（Combine）与细分（Subdivide）。

---

## 4. 建议的标准化评测指标体系（避免“只看纸面均衡”）

汲取本项目已有实测教训与调研论文共识，未来评测任何新调度算法必须同时汇报以下五组正交指标：
1. **核间均衡指标（硬件 PMU 实测，非仅块计数）**：28 Cube 核组耗时 `max/mean`、`CV`、活跃核数 `active/28`（严格剔除降频/异常卡混杂）。
2. **有效算力效率指标**：区分 **Tile 级吞吐**（基于 `E_tile`）与 **有效 MFU**（基于真实有效位置 `E`），显式监控 `E/E_tile` 密度变化。
3. **调度纯开销指标**：分别测量 `fresh (K=1)` 与 `reuse (K=16)` 下的规划时间、构图时间、辅助核占比（归约/清零/压缩）。
4. **局部性指标**：在 `L=16,384+` 长序列上监测片上缓存命中与 HBM 读写流量变化，防止 LPT 破坏 KV 复用。
5. **端到端传导与确定性指标**：无 profiler 同步整步墙钟时间、设备占空比，以及重复运行下的梯度确定性验证。
