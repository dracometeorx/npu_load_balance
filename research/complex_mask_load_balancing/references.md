# 参考文献与技术资料完整索引

本索引按技术类别汇总本次调研核验的核心学术论文、NVIDIA 官方技术文档、开源仓库与工程博客（时间跨度：2023–2026）。

---

## 一、NVIDIA 工业界核心架构与内核库

1. **FlashAttention-2**
   - Tri Dao. *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning."* ICLR 2024. [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)
   - 核心贡献：序列维度并行、Causal 逆序块遍历、反向传播工作划分权衡。

2. **FlashAttention-3**
   - Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision."* NeurIPS 2024. [`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)
   - 核心贡献：Hopper TMA/WGMMA 异步流水、Warp Specialization、Dynamic Persistent Tile Scheduler（原子工作窃取队列）处理 Causal 与 Varlen。

3. **FlashAttention-4**
   - Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao. *"FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling."* March 2026. [`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)
   - 核心贡献：Blackwell 非对称硬件协同设计、**L2-Aware LPT 调度器**（L2 分区 + 逆序遍历 + 虚拟批重排）、2-CTA MMA、TMEM、集成 Blackwell CLC 动态调度。

4. **Stream-K**
   - Muhammad Osama, Duane Merrill, Cris Cecka, Michael Garland, John D. Owens. *"Stream-K: Work-Centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU."* ASPLOS 2023. [`arXiv:2301.03598`](https://arxiv.org/abs/2301.03598)
   - 核心贡献：奠定 Work-Centric 跨 Tile 连续工作切分理论，直接启发后续 LeanAttention、FlashInfer、FlashMLA 等 Attention 负载均衡器。

5. **NVIDIA CUTLASS 3.x / 4.x & Blackwell Cluster Launch Control (CLC)**
   - NVIDIA CUTLASS Repository (`examples/77_blackwell_fmha`, `PersistentTileSchedulerSm100`, `PipelineClcFetchAsync`) & NVIDIA Technical Blogs on Blackwell CLC (`clusterlaunchcontrol.try_cancel`).
   - 核心贡献：硬件原生动态工作窃取，消除软件全局原子锁竞争与静态 Persistent Kernel 的 CTA Drift。

6. **PyTorch FlexAttention & FlexAttention + FlashAttention-4 Backend**
   - Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, Horace He. *"FlexAttention: A Programming Model for Generating Optimized Attention Kernels."* December 2024. [`arXiv:2412.05496`](https://arxiv.org/abs/2412.05496)
   - PyTorch Engineering Blog (2026): *"FlexAttention + FlashAttention-4: Fast and Flexible"* ([pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/)).
   - 核心贡献：BSR `BlockMask` 抽象、CuTeDSL 编译内联 `score_mod/mask_mod`、前反向块稀疏遍历、`compute_dq_write_order` 确定性调度与 Blackwell CLC 集成。

---

## 二、学术界单芯片（Inter-SM）负载均衡与稀疏解耦论文

7. **LeanAttention**
   - Rya Sanovar, Srikant Bharadwaj, Renée St. Amant, Victor Rühle, Saravan Rajmohan (Microsoft). *"LeanAttention: Hardware-Aware Scalable Attention Mechanism for the Decode-Phase of Transformers."* May 2024. [`arXiv:2405.10480`](https://arxiv.org/abs/2405.10480)
   - 核心贡献：证明 Online Softmax 重缩放结合律，将 Stream-K 推广至 Attention（LeanTiles）实现近 100% 硬件满载。

8. **FlashInfer**
   - Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze. *"FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving."* MLSys 2025. [`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)
   - 核心贡献：统一 BSR 抽象、**无原子确定性 Stream-K 风格优先队列调度算法（Algorithm 1）**、Plan/Run 解耦实现 CUDAGraph 兼容。

9. **FlashDecoding++**
   - Ke Hong et al. *"FlashDecoding++: Faster Large Language Model Inference on GPUs."* MLSys 2024. [`arXiv:2311.01282`](https://arxiv.org/abs/2311.01282)
   - 核心贡献：Split-KV 基础上的异步统一最大值 Softmax、Flat GEMM 优化与跨架构启发式数据流。

10. **FlashMLA**
    - DeepSeek-AI. *FlashMLA: Efficient MLA Decoding Kernels for Hopper GPUs.* 2025. ([github.com/deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA))
    - 核心贡献：`get_mla_metadata` 规划器动态计算变长 Paged KV 的 Split-KV 切分与 SM 负载均衡，跨层摊销规划开销。

11. **POD-Attention**
    - Aditya K. Kamath, Ramya Prabhu, Jayashree Mohan, Simon Peter, Ramachandran Ramjee, Ashish Panwar. *"POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference."* ASPLOS 2025. [`arXiv:2410.18038`](https://arxiv.org/abs/2410.18038)
    - 核心贡献：异构计算密集（Prefill）与访存密集（Decode）任务的单核融合 SM 级协同负载均衡。

12. **FlashMask**
    - Guoxia Wang, Jinle Zeng, Xiyuan Xiao, Siming Wu, Jiabin Yang, Lujing Zheng, Zeyu Chen, Jiang Bian, Dianhai Yu, Haifeng Wang (Baidu). *"FlashMask: Efficient and Rich Mask Extension of FlashAttention."* October 2024. [`arXiv:2410.01359`](https://arxiv.org/abs/2410.01359)
    - 核心贡献：$O(N)$ 列式区间稀疏表示（LTS/LTE/UTS/UTE），无需 $O(N^2)$ 掩码存储即可在内核中跳过全空与全满块。

13. **FlashMask-3**
    - Guoxia Wang, Qianyue He, Siming Wu, Haoyang Xie, Qiwen Bao, Jinle Zeng, Jiabin Yang, Tian Wu, Dianhai Yu (Baidu). *"FlashMask-3: Efficient and Expressive Mask-Aware Distributed Attention."* October 2026. [`arXiv:2610.17901`](https://arxiv.org/abs/2610.17901)
    - 核心贡献：Hopper 三角色 Warp 专化 Mask-Aware 内核、零通信 `clip-shift-max` 掩码局部化、**HCC-IPO** 计算-通信联合负载均衡器。

14. **Tessera**
    - Shang-Hao Liu, Xiao-Yu Yu, Wen-Qi Jiang. *"Decoupling Logical Masks from GPU Execution for Dynamic Block-Sparse Attention."* September 2026. [`arXiv:2609.25869`](https://arxiv.org/abs/2609.25869)
    - 核心贡献：彻底解耦动态逻辑 Mask 粒度与物理硬件执行 Tile（Physical Mapping Layer: Retain/Combine/Subdivide + Task Organization Layer + 离线 Profile 查表）。

15. **AttentionEngine**
    - Microsoft Research / SJTU / PKU. *"AttentionEngine: A Versatile Framework for Efficient Attention Mechanisms on Diverse Hardware Platforms."* 2025. ([github.com/microsoft/AttentionEngine](https://github.com/microsoft/AttentionEngine))
    - 核心贡献：面向异构硬件的 Tile Config / Resource 两级自动调度与可定制 Mask 模板。

16. **Native Sparse Attention (NSA) & MiniMax Sparse Attention (MSA)**
    - Jingyang Yuan et al. (DeepSeek-AI). *"Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention."* February 2025. [`arXiv:2502.11089`](https://arxiv.org/abs/2502.11089)
    - MiniMax (2026). *MiniMax-M3 / MSA Block-Sparse Attention Kernels*（结合 Prefix-Sum + `divmod` 的块稀疏均衡映射）。

---

## 三、跨卡（Context Parallelism）复杂 Mask 负载均衡论文

17. **Striped Attention**
    - William Brandon, Aniruddha Nrusimha, Kevin Qian, Zachary Ankner, Tian Jin, Zhiye Song, Jonathan Ragan-Kelley. *"Striped Attention: Faster Ring Attention for Causal Transformers."* November 2023. [`arXiv:2311.09431`](https://arxiv.org/abs/2311.09431)

18. **DistFlashAttn**
    - Dacheng Li, Rulin Shao, Anze Xie, Eric P. Xing, Xuezhe Ma, Ion Stoica, Joseph E. Gonzalez, Hao Zhang. *"DistFlashAttn: Distributed Memory-efficient Attention for Long-context LLMs Training."* COLM 2024. [`arXiv:2310.03294`](https://arxiv.org/abs/2310.03294)

19. **WLB-LLM**
    - *"WLB-LLM: Workload-Balanced 4D Parallelism for Large Language Model Training."* March 2025. [`arXiv:2503.17924`](https://arxiv.org/abs/2503.17924)

20. **MagiAttention**
    - SandAI. *"MagiAttention: A Distributed Attention towards Linear Scalability for Ultra-Long Context, Heterogeneous Mask Training."* 2025. ([github.com/SandAI-org/MagiAttention](https://github.com/SandAI-org/MagiAttention))
    - 核心贡献：`AttnSlice` 异构掩码抽象、`Flex-Flash-Attention` 内核、基于最小堆贪心的 **Dispatch Solver**。

21. **FVAttn**
    - *"FVAttn: Adaptive Sparse Attention with Runtime Load Balancing for Video Generation."* July 2026. [`arXiv:2607.16190`](https://arxiv.org/abs/2607.16190)
    - 核心贡献：针对 Top-p 自适应稀疏的 Runtime Load Balancing（热头 P2P 迁移 + Slack-Aware 稀疏增强）。

---

## 四、昇腾 NPU 与本项目内部对照证据

22. **昇腾官方实践**：《基于 Ascend C 的 FlashAttention 算子性能优化最佳实践》（华为昇腾社区文档，涵盖 Causal Mask 下 AICore 核间负载不均、非对称 Tiling、Cube-Vector 流水并行）。
23. **本项目内部实测研究基线**（均保留未修改）：
    - [STUDY.md](../../npu_env/flex_study/STUDY.md)：`L=4,096 / 16,384` 动态 Mask、Host 规划开销与核间 Profile 实测。
    - [B12_RESEARCH_ANALYSIS.md](../../npu_env/flex_study/B12_RESEARCH_ANALYSIS.md)：`12Q/4KV, L=1024` 有效密度 `E/E_tile`、`window_sink` `KV0` 列热点长尾与三级 MFU 漏斗归因。
