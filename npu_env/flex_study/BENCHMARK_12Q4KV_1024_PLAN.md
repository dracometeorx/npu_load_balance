# A5 短序列 attention 基准 · 12Q/4KV，L=1024

在本地项目 `/Users/boxuan/Projects/npu_load_balance` 继续，先读根目录 `AGENTS.md`。目标是解释该形状下有效 MFU 受哪些因素限制。第一阶段在相同输入和 128×128 主核下，比较块内有效密度、核间负载、设备辅助任务和端到端墙钟。第二阶段依据第一阶段的测量决定是否做调度与 tile 消融。

## 1. 输入和测试组

固定 BF16，batch=1，Q/K/V heads=12/4/4，head_dim=128，Q_LEN=KV_LEN=1024。采用连续三头共享一个 KV 头，KV 头编号为 Q 头编号整除 3。Q 为 [1,12,1024,128]，K/V 为 [1,4,1024,128]。同一 seed 的所有实现共享输入、上游梯度、scale=1/√128 和 dropout=0。沿用历史 dO 缩放。第一阶段的稀疏 mask 块及 attention 前向、dQ、dK/dV 主核的 Q×KV tile 均为 128×128。辅助核记录各自实际分块。

| mask | 允许 q 读取 k 的规则 | 要回答的问题 |
|---|---|---|
| causal | k≤q | 规则固定时，通用 Flex 前向与 Flash paged prefill 的差距有多大？ |
| window | k≤q 且 q−k≤W，允许窗口跨文档 | 规则稀疏、块集中在对角带时，Flex 与原生 SWA 怎样执行？ |
| window_sink | k≤q 且 (q−k≤W 或 k<4) | 固定同一个 W，只给前四个 key 增加远距可见性，观察 dK/dV 的任务分配和长尾 |
| text_image | 同文档、k≤q 且（q−k≤W 或 k 位于本篇开头四个位置），或者 q、k 属于同一个正值图像 ID | 文档隔离、局部前缀和图像内部双向可见并存时，mask 构建与不规则块分别耗时多少？ |

window、window_sink 与 text_image 共用旧测试的三个同形状变体，对应 W=256、204、170。前两组按相同 W、seed 和输入配对。text_image 复用原有文档边界和图像 ID 生成器。causal 的 mask 固定。每个训练样本执行一次前向和一次反向。编译预热与 CPU 真值核对均在计时区外。

## 2. 第一阶段 · 全 128×128 实现矩阵

| 测量 | 实现与范围 |
|---|---|
| 四组训练主对比 | post11 Inductor FlexAttention 对 Mojo FlexAttention。Mojo 主表统一使用专用 sparse Triton builder 与默认调度。causal 用单文档、无媒体、W=1023、G=0。window 用单文档、无媒体、G=0。window_sink 用单文档、无媒体、G=4。text_image 传入真实文档/媒体元数据、G=4 |
| 两组 SWA 训练对照 | window、window_sink 使用手写 swa.py 的 MojoSWAFunction。显式传整数 global_window_size=0（window）和 4（window_sink），is_causal=True、gqa_interleave=False、output_f32=True。记录单槽模板缓存在每次前向和反向的命中或重建 |
| 一组 Flash 纯前向对照 | causal 用 post11、Mojo Flex、Flash 三者对齐纯前向。三者均使用 detach 后的 Q/K/V，断言 requires_grad=False，关闭梯度并单独热身。Flash 用 MojoPagedPrefillGQA、AABB、无历史 KV、8 页×128，执行 prepare_metadata 并按页表还原核对 K/V |
| 一个定点诊断 | 在 text_image 上补一次成组对照：① 专用 builder＋默认调度（复用主表结果），② 通用 builder＋默认调度，③ 通用 builder＋轮转调度。①/② 解释预计算，②/③ 检查负载均衡。记录实际执行的 plan，若默认路径也选择轮转，就报告两个分组实际相同 |

## 3. 第一阶段 · 执行顺序与计量

### 3.1 CPU 真值、实际 launch 和正确性

1. 参数化 benchmark、正确性和 profiler 入口，使三者读取同一用例配置。在各自产物中回写实际 shape、seed、W、G、builder、训练或纯前向模式。优先检查旧脚本里的 16/8/4096、32×32 块索引及固定 mask 名单。
2. 先在 CPU 独立生成每个变体的 1024×1024 布尔真值表。保存哈希、单头可见位置数 E、8×8 块的 full/partial/empty 分类，以及每个 KV 块关联的非空 Q 块数。令 `E_tile=(full+partial)×128×128`，报告有效密度 `E/E_tile`。核对窗口两端、远处的 k=3/4、跨文档位置及图像内的未来位置。在三种 W 下，window 都有 21 个非空块，window_sink 都有 26 个，首个 KV 块关联的 Q 块数从 3 增至 8。causal 应有 E=524800、28 个 full、8 个 partial。
3. 再用代表用例探测各实现，在正式结果中将每条不同主核路径关联到实际 launch 或生成代码。post11 用 `torch.compile(fullgraph=True, dynamic=False)`、`enable_gqa=True`、`mask_out=True` 及显式 BlockMask，六个 BLOCK_M/N 常量均设为 128。核对实际 lowering 和 GQA 分组 3。Mojo 核对 A5 模块和 launch。SWA 在首次 autotune 前将两条反向主核的候选限定为已有的 128×128，并核验命中配置。Flash 同时核验页大小和计算 tile。
4. 完整核对各实现、变体和 seed。对可导出的 mask 逐位比对，对 SWA/Flash 隐式模板做边界探针和输出核验。以 CPU FP32 reference 检查训练的 O、dQ、dK、dV，纯前向检查 O，统一 `atol=rtol=0.005`。同时验证 ready 资源属于当前变体。仅对正确性和 tile 审计通过的项计时。

### 3.2 post11 实际调度审计

主表使用项目部署的默认调度。启动时记录 `TORCHINDUCTOR_ASCEND_FLEX_ATTENTION_DISPATCH_STRATEGY` 和解析后的 `config.flex_attention.flexattention_dispatch_strategy`。已核对的默认值分别为未设置和 `None`。若运行环境继承了策略覆盖，在独立主表进程恢复项目默认值并记录。保留每个用例的生成 wrapper、实际调用点及其对应的设备 trace。

按变体记录前向、dQ 和 dK/dV 实际启动的 kernel、tile 及内部 mask_out 辅助核。dK/dV 标明普通路径、tasklist 无拆分、或 tasklist 拆分及对应 reduce。单列实际发生的 partial buffer、归约与主机建表开销。`32 % 28 = 4` 说明形状满足尾部判据，运行时调用和 trace 才能确定本次启动的分支。计时在关闭审计插桩的进程或区间内完成。

### 3.3 fresh 与 ready 单步墙钟

对第 2 节各实现分别测以下两档。训练每个样本只做一次前向和一次反向，纯前向只调用一次。使用同一 seed 的 Q/K/V、dO 及相同的梯度清理规则。共同起点采用设备上已生成的统一布局输入，初始随机生成与编译单列。

| 单步 | 计时边界 |
|---|---|
| **fresh**（每步准备） | 起表后，从本步输入生成所需的 CPU 元数据，执行必要的 H2D、构建、布局转换、分页、计划及公开 attention 调用，到最终设备同步。保留原生缓存行为。只执行各实现实际需要的准备 |
| **ready**（输入资源已就绪） | 起表前完成当前变体的外部准备并同步。Flex 复用已构建的同一个 BlockMask，Mojo 在该对象上预热原生计划。SWA 准备好原生布局、长度和当前 W/G 的模板。Flash 准备好页表、分页 K/V 与 prepare_metadata 的结果。随后计时一次相同的公开调用，到最终设备同步 |

两档都先排空上一样本的工作，再开始计时。ready 的准备和热身可在每个变体测量前单独完成，尤其要验证 SWA 单槽模板是否命中。将两档的缓存状态隔离，避免 ready 热身改变 fresh 的命中序列。接口内部照常执行的工作仍计入两档，包括 post11 的内部 mask_out 和 Flash 在公开路径创建的 1024×3072 布尔辅助 mask。SWA 布局转换、Flash 分页和 Mojo 建计划在 fresh 中按实际发生位置计入，报告写明 ready 移出了哪些工作。历史 K=16 均摊是吞吐量口径，ready 表使用单次调用的实测延迟。

seed=0/1/2，每轮每档 30 个样本。两档使用相同的变体顺序，动态 mask 的三个变体各占 10 个样本。平衡实现运行顺序。记录每个样本的 seed、变体、计时口径、耗时和卡号，保留每轮 p50/p95 和三轮 p50 的中位数，同时按 W 给出配对结果。预热覆盖全部变体，检查正式计时期间的重编译。另做分段计时，给出 CPU 元数据、H2D、外部 mask/计划、前向及反向 API 成本。整步 E2E 独立测量。

### 3.4 设备 trace、逐核 PMU 与 MFU

- 用 seed=0 覆盖各动态变体，causal 采一个。fresh、ready 的 trace 分别标明单步边界。逐核 PMU 对准同一变体和实际主核。两档主核与计划完全相同时可引用同一次 PMU 记录。用 CPU/NPU 关联记录去重，分列前向、dQ、dK/dV，以及构建、mask_out、预处理、清零、转换和归约。fresh 的完整前向包含本步外部构建，反向只计新增任务。
- 按单头 E 计算有效 FLOPs，前向为 `4HDE`、反向为 `8HDE`、训练为 `12HDE`，其中 H=12、D=128。按同型 28-Cube A5 标称 BF16 峰值 378 TFLOPS，分别报告主核、完整设备阶段和两档墙钟的有效 MFU。若实际主核按非空块整块计算，可另报基于 tile 的矩阵乘工作量估算，前向系数 4、dQ 为 6、dK/dV 为 8。注明使用的 tile 访问数和源码假设。将密度、核间长尾和流水线指标用于解释同一段主核时间，避免重复计算损失。
- 记录 Cube MAC、Vector 和搬运流水线活跃比例，以及各主核的实测核组数、每核时长、max/mean、CV 和有证据的空闲核组。设备任务时长求和用于各阶段工作量分析。在同一条 trace 中，取单步区间内所有设备活动时间段的并集时长，除以该单步墙钟时长，得到设备占空比。注明是否含拷贝。结合 CPU 调用与同步事件解释空档。对 window/window_sink 按相同 W 比较密度、KV 块权重和 dK/dV 长尾。

## 4. 第二阶段 · 按第一阶段证据触发

先保存第一阶段结果。用 seed=0 和相同 W 的 window/window_sink 配对数据判断以下两项，均触发时先做 A。配对优先使用同一张健康空卡，跨卡时记录卡号及实测核组数。每项记录“已触发 / 未触发 / 证据不足”，附上 W、测量值和原始 trace/PMU。差异与重复采样波动相当时，先复测配对用例。证据缺失时先补采，仍无法取得则记录原因并继续其他独立项。

### A. post11 dK/dV split/reduce

- **触发条件**　第一阶段确认 post11 默认使用普通 dK/dV。对同一 W，window_sink 相对 window 的首个 KV 块权重增加，同时 dK/dV 主核时长除以 E 后上升，且该核的 Cube 核组时长 max/mean 也上升。多个 W 符合时选 max/mean 增幅最大的一个。
- **实验**　在该 W 上分别跑 window 和 window_sink。两条 post11 路径均用 128×128 稀疏块和主核 tile，在隔离进程及编译缓存中成对比较项目默认策略与显式 `TORCHINDUCTOR_ASCEND_FLEX_ATTENTION_DISPATCH_STRATEGY=bwd_dkdv`。记录实际分支、work items、split bases、max_sub、partial buffer 和实际 reduce launch。若编译资格、UB 或运行时选择导致未拆分，保留实际路径和原因。
- **归因**　在同一 post11 内报告 dK/dV 主核、含归约的完整反向、fresh/ready 单步的差值。Mojo 的 direct tasklist 结果供跨实现对照。

### B. dK/dV 的 128×128 与 128×64

- **触发条件**　对 SWA 和 post11 分别判断。在某个 W 的配对中，dK/dV 是 window 或 window_sink 的 ready 反向里耗时最大的单个设备 kernel，并满足下列至少一项。其一，该 kernel 的任务映射证实有核组未分到 KV 工作。其二，window_sink 的有效密度及 dK/dV Cube MAC 活跃比例均低于对应 window。每个触发的实现只选一个 W，取符合条件的 dK/dV 主核耗时最长者。
- **实验**　在该 W 上分别跑 window 和 window_sink，只将 dK/dV 的 KV 方向计算 tile 边长从 128 改为 64。前向与 dQ 仍用 128×128。SWA 对照固定相同 multibuffer 和原定 G，post11 对照使用默认调度和 128×128 BlockMask。记录最终 launch、实际遍历的子块数及覆盖面积，核对是否减少了 sink 所在块的无效计算。

两个实验均在固定 W、相同缓存状态和同步边界下配对测量。基线也按此口径采样，以控制 SWA 模板缓存等影响。先通过正确性和实际 tile 审计，再采无 profiler 的 fresh/ready 单步时间及独立 trace/PMU。结果单列在第二阶段附表。

## 5. 环境、产物与验收

- 本地只用 XPU-Forces/mojo_opset 的 hw/950-perf 分支，方案核对时提交为 ca28549eb6621bb869cac5a60fbc90e7ccdfdbca。远端为 ssh ascend-950pr，项目根目录 /home/b84361761/npu_load_balance。Mojo 沿用 npu_env/activate.sh 的 post8 环境，Inductor 用 npu_env/torch_npu_post11/activate.sh 的 torch-npu 2.7.1.post11 / PyTorch 2.7.1。CANN 固定 9.1.0。
- 每次 NPU 工作负载（含编译探针、正确性、profiler）前，在远端 mojo_opset 目录经 `python ../npu_env/run_npu.py --device auto -- <command>` 运行并检查 npu-smi info。确认健康、空闲、显存占用低且无附着进程。一次一张卡，串行运行，MAX_JOBS=4、TORCHINDUCTOR_COMPILE_THREADS=4。守卫确认无空卡时继续监视，恢复后从 checkpoint 续跑。守卫执行或解析出错时检查日志、处理错误，再重新检查设备。
- 新结果保存到 `npu_env/flex_study/results/b12q4kv-l1024-all128/`，第二阶段使用其中单独的 `phase2/` 子目录，保留旧结果。交付四组训练表、causal 纯前向表、text_image 定点对照、fresh/ready 单步、有效密度与 MFU、post11 实际分派、流水线和逐核数据，以及第二阶段判定和已触发项目的附表。按用例和阶段保存 checkpoint，记录状态、版本、卡号、实际 tile、原始样本、trace/PMU 和生成代码。失败项保留复现命令和错误。将原始产物、覆盖清单和报告拉回本地，逐文件核验远端生成的 SHA-256 清单。
- 可复用 npu_env/flex_study/ 下的 masks.py、mojo_native_mask.py、worker.py、profile_operator.py，以及 npu_env/torch_npu_post11/ 下的 benchmark.py 和 audit_ub_retest.py。旧 runner 中写死的 16/8/4096 和 mask 名单要一并参数化。
