"""Compare saved Mojo/post11 profiles with explicit, identical FLOP/time scopes.

CPU-only. Mojo's asynchronous tasks are assigned through torch_to_npu flow links,
not by assuming device execution finishes within its host annotation.
"""
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'flex_study'))
from analyze_efficiency import count, PEAK_TFLOPS, validate_oracle

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'npu_env/flex_study/results'
NEW=ROOT/'npu_env/torch_npu_post11/results/performance'
OUT=ROOT/'npu_env/torch_npu_post11/results/mfu-comparison'


def mojo(mask):
    name=f'backend-mojo_action-profile_mask-{mask}_length-4096_seed-0_mode-fresh'
    case=json.loads((OLD/(name+'.json')).read_text())
    assert case['status']=='passed'
    d=next((OLD/(name+'_profile')).glob('*/ASCEND_PROFILER_OUTPUT'))
    events=json.loads((d/'trace_view.json').read_text())
    starts={e['id']:e for e in events if e.get('cat')=='async_npu' and e.get('ph')=='s'}
    finishes={Decimal(e['ts']):starts[e['id']] for e in events if e.get('cat')=='async_npu' and e.get('ph')=='f'}
    names={'dynamic_mask_build':'mask_build','MojoFlexAttentionFunction':'forward',
           'MojoFlexAttentionFunctionBackward':'backward'}
    scopes=[]
    for name,phase in names.items():
        matches=sorted([e for e in events if e.get('ph')=='X' and e.get('cat')=='cpu_op' and e.get('name')==name],key=lambda e:Decimal(e['ts']))
        assert len(matches)==3,(name,len(matches))
        for variant,e in enumerate(matches):
            scopes.append(dict(phase=phase,variant=variant,start=Decimal(e['ts']),
                               end=Decimal(e['ts'])+Decimal(str(e['dur'])),pid=e['pid'],tid=e['tid']))
    all_rows=[]
    stage={key:[0.,0.,0.] for key in ('mask_build','forward','backward')}
    main={key:[0.,0.,0.] for key in ('forward','dq','dkdv')}
    hits={key:[0,0,0] for key in main}
    for row in csv.DictReader((d/'kernel_details.csv').open()):
        assert row['Device_id']==case['environment']['physical_device']
        host=finishes[Decimal(row['Start Time(us)'].strip())]
        time=Decimal(host['ts'])
        matches=[s for s in scopes if s['pid']==host['pid'] and s['tid']==host['tid'] and s['start']<=time<=s['end']]
        assert len(matches)==1,(row['Name'],host,matches)
        match=matches[0];variant=match['variant'];phase=match['phase'];dur=float(row['Duration(us)'])
        stage[phase][variant]+=dur
        k=row['Name'];key=('forward' if k=='flex_attention_kernel' else
            'dq' if k=='flex_attention_backward_dq_kernel' else
            'dkdv' if k.startswith('flex_attention_backward_dkdv_kernel') else None)
        if key:
            assert phase==('forward' if key=='forward' else 'backward')
            main[key][variant]+=dur;hits[key][variant]+=1
        all_rows.append(dict(variant=variant,phase=phase,host_flow_timestamp=host['ts'],raw=row))
    assert all(v==[1,1,1] for v in hits.values()),hits
    return dict(backend='mojo',versions=case['environment']['versions'],physical_device=case['environment']['physical_device'],
                main_us=main,stage_us=stage,classified_kernels=all_rows,
                kernel_csv=str((d/'kernel_details.csv').relative_to(ROOT)),trace=str((d/'trace_view.json').relative_to(ROOT)))


def main():
    validate_oracle();OUT.mkdir(parents=True,exist_ok=True)
    new=json.loads((NEW/'analysis.json').read_text())
    results=[]
    for mask in ('text_image','window'):
        n=new['masks'][mask]
        records=[mojo(mask),dict(backend='post11_inductor',physical_device=n['physical_devices'][0],
              main_us={k:n['device_profile'][k]['device_sum_us_by_variant'] for k in ('forward','dq','dkdv')},
              stage_us={'mask_build':n['complete_stage_device_sum_us']['block_mask'],
                        **{k:n['complete_stage_device_sum_us'][k] for k in ('forward','backward')}},
              kernel_csv=str((NEW/n['trace_kernel_csv']).relative_to(ROOT)))]
        pairs=[count(mask,4096,v)['useful_pairs_per_head'] for v in range(3)]
        assert pairs==n['allowed_pairs_per_head']
        for r in records:
            r['mask']=mask;r['allowed_pairs_per_head']=pairs
            durations={'forward_main':r['main_us']['forward'],
                       'backward_main':[q+k for q,k in zip(r['main_us']['dq'],r['main_us']['dkdv'])],
                       'forward_ready_mask':r['stage_us']['forward'],
                       'forward_full':[m+f for m,f in zip(r['stage_us']['mask_build'],r['stage_us']['forward'])],
                       'backward_full':r['stage_us']['backward']}
            r['scopes']={}
            for name,times in durations.items():
                factor=8 if name.startswith('backward') else 4
                percent=100*factor*16*128*sum(pairs)/(sum(times)*1e6*PEAK_TFLOPS)
                r['scopes'][name]=dict(duration_us_by_variant=times,aggregate_us=sum(times),
                    useful_mfu_percent=percent,repo_flop_mfu_percent=percent*(14/8 if factor==8 else 1))
            results.append(r)
    out={'peak_tflops':PEAK_TFLOPS,'shape':dict(batch=1,q_heads=16,kv_heads=8,length=4096,head_dim=128,dtype='bf16'),
         'accounting':'All device compute-task sums; exclude CPU, H2D and gaps. Full forward charges fresh external block-mask construction once plus all forward internal work. Backward charges all backward internal work and reuses forward mask. No double charging. Aggregate FLOPs/aggregate duration over three variants.',
         'flops':'Useful FWD=4HDE, BWD=8HDE; Mojo repo script FWD=4HDE, dQ=6HDE, dKdV=8HDE, aggregate BWD=14HDE. E counts allowed positions, not padded tile positions.',
         'limitations':['Saved Mojo post8-stack trace versus saved post11 Inductor trace; no Mojo rerun.',
                        'Mojo host/device attribution uses async_npu flow links; every exported task assigned exactly once.',
                        'Timing protocols differ: old Mojo synchronizes after training step; post11 also synchronizes between stages. Both use instrumented device task duration, not E2E wall.',
                        'Repository profiling protocol reuses one prepared mask and flushes L2 before backward; those conditions are not reproduced by merely changing FLOP coefficients.'],
         'results':results}
    (OUT/'comparison.json').write_text(json.dumps(out,indent=2)+'\n')
    lines=['# Mojo 与 post11 Inductor：统一 MFU 口径','',
           '仅重分析已有 trace，没有重跑 NPU。L=4096，B=1，Hq/Hkv=16/8，D=128，BF16，全程 128×128，三组动态 mask。峰值统一为 378 TFLOPS。', '',
           '## 有效 FLOPs 口径','',
           '前向 4HDE、反向 8HDE，E 是允许的 token 对数，排除被 mask 掉的位置、tile 填充和反向重算。每项按三组输入 FLOPs 总和/设备任务时间总和计算，不平均百分比。', '',
           '| Mask | 实现 | 前向主核 | 反向主核 dQ+dK/dV | 完整前向：含新建 mask 与内部辅助 | 完整反向：含内部辅助与归约 |',
           '|---|---|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['mask']} | {r['backend']} | "+' | '.join(f"{r['scopes'][k]['useful_mfu_percent']:.2f}%" for k in ('forward_main','backward_main','forward_full','backward_full'))+' |')
    lines+=['','完整前向把外部 block-mask 构建记一次：Mojo 的 packed mask 在 builder 中构建，Inductor 的紧凑 mask 部分在前向/反向内部构建；只统计 forward API 内部会遗漏 Mojo 已提前执行的准备。完整反向复用前向已生成的 mask，不重复收费。两边内部的归约、清零、转换和 mask 辅助任务均计入相应阶段。', '',
            '上述完整阶段依然是设备计算任务 duration 之和，不包含 CPU 调度/等待、H2D 或任务间间隙，因此不是端到端 MFU。此前 post11 的前向 30.20%/36.66% 仅包含 forward API 内部辅助任务，没有包含外部 create_block_mask，不能直接拿它与 Mojo 已预计算 mask 的前向做全成本对比。', '',
            '## 按 Mojo 仓库的 FLOPs 系数换算','',
            '仓库 tests/perf/test_flex_attention_mfu.py 使用 n_element=dense_mask.sum()，前向系数 4，dQ 系数 6，dK/dV 系数 8，分别以主核平均时间作分母。它把反向重算算入，合并反向系数为 14。本表固定同一组已测时间，只改 FLOPs 系数；不是声称复现仓库的不同输入、缓存冲刷及采样协议。', '',
            '| Mask | 实现 | 反向主核（14HDE） | 完整反向设备阶段（14HDE） |','|---|---|---:|---:|']
    for r in results:lines.append(f"| {r['mask']} | {r['backend']} | {r['scopes']['backward_main']['repo_flop_mfu_percent']:.2f}% | {r['scopes']['backward_full']['repo_flop_mfu_percent']:.2f}% |")
    lines+=['','反向数值是有效口径的 14/8=1.75 倍，前向不变。仓库的公式仍只用有效 mask 位置数，未计 tile 填充，不能视为真实硬件执行 FLOPs/HFU。两个独立 kernel 的 MFU 不能相加，合并必须用总 FLOPs/总时间。', '',
            '## 原始时间与范围','',
            '| Mask | 实现 | mask 构建总 μs | 前向主核总 μs | 前向 API 内全部设备任务总 μs | 反向主核总 μs | 反向完整总 μs |','|---|---|---:|---:|---:|---:|---:|']
    for r in results:
        s=r['scopes'];lines.append(f"| {r['mask']} | {r['backend']} | {sum(r['stage_us']['mask_build']):.3f} | {s['forward_main']['aggregate_us']:.3f} | {s['forward_ready_mask']['aggregate_us']:.3f} | {s['backward_main']['aggregate_us']:.3f} | {s['backward_full']['aggregate_us']:.3f} |")
    lines+=['','所有总时间覆盖三组变体。Mojo 旧 trace 的 CPU 注释不保证设备任务在注释结束前完成，因此这里用 torch_to_npu 的异步关联将任务归属到 mask builder、forward、backward，所有导出任务恰好归属一次；没有按主机时间窗口粗略截断。', '',
            'Mojo 运行于旧 post8 软件栈，Inductor 运行于 post11；硬件类型、CANN、输入和 FLOPs 口径对应，但采集时刻及同步方式不同。因此这是现有实验数据的统一统计，不是同一环境下新做的配对测量，也不能据此单独归因于调度或负载均衡。', '',
            '[逐任务分类、时间及公式](comparison.json)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
