"""Render the completed post11 study from saved CPU/NPU evidence only."""
import argparse
import json
from pathlib import Path
import statistics as st

from analyze_performance import kernel_phase


def main(root, plots):
    a=json.loads((root/'analysis.json').read_text())
    cores=json.loads((root/'cores/core_profile_summary.json').read_text())
    assert len(cores)==18
    grouped={}
    for mask in ('text_image','window'):
        for phase in ('forward','dq','dkdv'):
            rows=sorted([r for r in cores if r['label']==mask and kernel_phase(r['kernel'])==phase],
                        key=lambda r:int(Path(r['profile']).parent.name))
            assert [int(Path(r['profile']).parent.name) for r in rows]==[0,1,2]
            assert all(r['block_dim']==28 for r in rows)
            grouped[mask,phase]=rows
    lines=['# Post11 Inductor：4096 tokens，全程 128×128', '',
        '本轮只重测 Inductor；Mojo 未重跑。PyTorch 2.7.1+cpu、Torch-NPU 2.7.1.post11、Triton-Ascend 3.2.2；CANN 保持 9.1.0。', '',
        'B=1，Hq/Hkv=16/8，D=128，BF16；text/image 与 window 各 3 个种子，每轮检查 3 组动态 mask。72 项输出/dQ/dK/dV 检查通过独立 CPU FP32 参考，联合容差 atol=rtol=0.005。', '',
        '每轮预热后采集 30 次，记录编译状态未变化。已核对生成前向、dQ、dK/dV 的 tile 全部为 128×128。每次启动前通过 npu-smi 检查健康、利用率、显存与附着进程，使用一张空闲卡，所有任务串行；MAX_JOBS 和 Inductor 编译线程均为 4。', '',
        '## 正常运行的墙钟耗时', '',
        '单位 ms；数值为三轮中位数的中位数。分阶段测量额外同步，不能相加替代端到端；前向和反向 API 都包含其内部 mask 准备、辅助 kernel、CPU 调度与等待。CPU 元数据项仅指输入元数据生成及 CPU callback 构造，不能代表整个调用的 CPU 时间。', '',
        '| 项目 | text/image | window |','|---|---:|---:|']
    for key,label in [('cpu_metadata_ms','CPU 元数据准备'),('h2d_and_callback_ms','元数据传输及设备 callback'),
                      ('block_mask_api_ms','新建 block mask API'),('forward_api_including_maskout_ms','完整前向 API'),
                      ('backward_api_including_maskout_ms','完整反向 API')]:
        lines.append('| '+label+' | '+' | '.join(f"{a['masks'][m]['components'][key]:.3f}" for m in ('text_image','window'))+' |')
    for key,label in [('full_e2e_ms','完整端到端（含 CPU 元数据与传输）'),('staged_metadata_e2e_ms','端到端（元数据已就绪，与旧测试范围对应）')]:
        lines.append('| '+label+' | '+' | '.join(f"{a['masks'][m]['timing'][key]['median_of_trial_medians']:.3f}" for m in ('text_image','window'))+' |')
    lines+=['','完整端到端排除编译、Q/K/V 与上游梯度的初始随机生成，包含每次新 mask 的构建、前向、反向、所有辅助核及完成同步。旧 Mojo 端到端也包含 block mask 预计算；旧主注意力 kernel 时间不包含所有辅助工作。', '',
            '| Mask | 完整端到端三轮中位数（ms） | 三轮 p95（ms） | 物理卡（依次） |','|---|---|---|---|']
    for mask,r in a['masks'].items():
        t=r['timing']['full_e2e_ms']
        lines.append(f"| {mask} | {', '.join(f'{x:.3f}' for x in t['trial_medians'])} | {', '.join(f'{x:.3f}' for x in t['trial_p95'])} | {', '.join(r['physical_devices'])} |")
    lines+=['','保留了全部样本与异常值；例如 text/image 首轮有一次约 69.7 ms 的长样本，没有删除。三轮差异混合了输入种子及运行状态，不能单独归因于卡。', '',
        '## 设备任务时间与辅助核', '',
        '来自单独的流水线 profiling；单位 μs，表中是三种动态 mask 的中位数。设备时间为任务 duration 之和，排除任务间 CPU 间隙，不能与上面的墙钟分项混加。', '',
        '| 设备任务 | text/image | window |','|---|---:|---:|']
    for cat,label in [('block_mask','外部 block mask 构建'),('internal_mask','前向/反向内部紧凑 mask 准备'),
                      ('forward','前向主核'),('dq','dQ 主核'),('dkdv','dK/dV 主核'),
                      ('reduction','反向独立归约：sum(output × grad_output)'),('other','其他辅助核：清零、缩放及转换')]:
        lines.append('| '+label+' | '+' | '.join(f"{st.median(a['masks'][m]['device_profile'][cat]['device_sum_us_by_variant']):.3f}" for m in ('text_image','window'))+' |')
    for phase,label in [('forward','完整前向设备任务（含内部辅助）'),('backward','完整反向设备任务（含内部辅助）')]:
        lines.append('| '+label+' | '+' | '.join(f"{st.median(a['masks'][m]['complete_stage_device_sum_us'][phase]):.3f}" for m in ('text_image','window'))+' |')
    lines+=['','独立归约核已经计入完整反向及端到端，未计入单列的 dQ/dK-dV 主核。当前采集的是普通 mask_out 路径，没有观察到额外的 task-list split/reduce kernel；归约类型由实际生成源码确认，不能因某条源码分支存在就假设它执行了。H2D memcpy 不属于 kernel_details 的计算任务，不能把该表中的空 H2D 集合解释为传输耗时为零。', '',
        '## 有效 MFU 与流水线', '',
        '这里的 MFU 是有效注意力矩阵运算 FLOPs/时间/标称 BF16 Cube 峰值，不是整个模型 MFU。沿用 28-Cube 950PR 的 378 TFLOPS 参考峰值。前向有效 FLOPs=4×H×D×有效 token 对数；反向=8×H×D×有效 token 对数。部分 tile 的无效计算和重算不增加有效 FLOPs。三个变体按 FLOPs 总和/时间总和聚合。', '',
        '| MFU 口径 | text/image | window |','|---|---:|---:|']
    for source,phase,label in [('kernel_useful_mfu_percent','forward','仅前向主核'),('kernel_useful_mfu_percent','backward','仅 dQ+dK/dV 主核'),
                             ('complete_stage_useful_mfu_percent','forward','前向设备阶段含内部辅助'),('complete_stage_useful_mfu_percent','backward','反向设备阶段含内部辅助')]:
        lines.append('| '+label+' | '+' | '.join(f"{a['masks'][m][source][phase]:.2f}%" for m in ('text_image','window'))+' |')
    lines.append('| 完整端到端（各轮全部样本 FLOPs/总时间，再取三轮中位数） | '+' | '.join(f"{st.median(a['masks'][m]['e2e_mfu_percent']['full_e2e_samples_ms']):.2f}%" for m in ('text_image','window'))+' |')
    lines+=['','| 主核 | Mask | Cube MAC 周期比例 | Vector 周期比例 | Cube MTE2 周期比例 |','|---|---|---:|---:|---:|']
    for mask,r in a['masks'].items():
        for phase in ('forward','dq','dkdv'):
            pipe=r['device_profile'][phase]['pipeline']
            lines.append(f'| {phase} | {mask} | '+' | '.join(f'{st.median(pipe[k])*100:.1f}%' for k in ('aic_mac_ratio','aiv_vec_ratio','aic_mte2_ratio'))+' |')
    lines+=['','流水线指标是各单元活跃周期比例，不等于有效 MFU；不同流水线可能重叠，不能相加为百分之百。频率未锁定；本轮 msprof op 的频率字段为 NA，MFU 采用标称参考，不声称经过实测峰值校准。', '',
        '## 核间执行时长', '',
        '两种 mask × 三种主核 × 三组动态输入，共 18 次 PMU 记录，每次 28 个 profiler block/core-group。下面报告 Cube 最长执行时长/平均执行时长；1 表示一致。它不是负载均衡策略的因果加速比。', '',
        '| Mask | 主核 | 变体 0 | 变体 1 | 变体 2 |','|---|---|---:|---:|---:|']
    for (mask,phase),rows in grouped.items():lines.append(f'| {mask} | {phase} | '+' | '.join(f"{r['cube_us']['max_mean']:.3f}" for r in rows)+' |')
    lines+=['','text/image 的 dK/dV 长尾最值得继续检查；但当前只有一个实现，没有调度策略消融，因此不能把任意性能差直接归因于负载均衡。text/image 的完整调用仍有明显 block mask API 开销；主注意力核的效率与旧 post8 小 tile 基线已发生明显变化。', '',
        '证据：[计时、流水线、分类与 MFU 明细](analysis.json)、[每核时长明细](cores/core_profile_summary.json)。每个 trial JSON 保留全部样本、正确性、环境和生成 kernel 审计；每次启动日志保留 npu-smi 检查。原始完整缓存和 profiling 文件保存在服务器 logs/post11-performance-all128。', '',
        '参考：[950 架构白皮书](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/昇腾950%20NPU架构白皮书.pdf)、[CANN profiling 字段定义](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0067.html)。']
    if plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,3,figsize=(13,6),layout='constrained',sharey=True)
        for i,mask in enumerate(('text_image','window')):
            for j,phase in enumerate(('forward','dq','dkdv')):
                ax=axes[i,j]
                for v,r in enumerate(grouped[mask,phase]):
                    ax.plot([x['block_id'] for x in r['rows']],[x['cube_us']/r['cube_us']['mean'] for x in r['rows']],label=f'variant {v}',linewidth=1.2)
                ax.axhline(1,color='gray',linestyle='--',linewidth=.7)
                ax.set(title=f'{mask} / {phase}',xlabel='Profiler core-group ID',ylabel='Cube duration / group mean')
                if i==0 and j==0:ax.legend(fontsize=8)
        fig.suptitle('Post11 mask_out, L=4096, all tiles 128x128: measured core duration spread')
        fig.savefig(root/'core_balance.png',dpi=180)
        fig.savefig(root/'core_balance.pdf')
        plt.close(fig)
        lines+=['','![Measured core-group duration spread](core_balance.png)']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Report complete:',root/'REPORT.md')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--plots',action='store_true')
    args=p.parse_args();main(args.directory,args.plots)
