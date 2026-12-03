"""Analyze completed paired Mojo builder trials without loading Torch or an NPU."""
import argparse
from collections import defaultdict
from decimal import Decimal
import csv
import json
from pathlib import Path
import statistics as st


def main(root):
    analysis={'masks':{},'scope':'Paired generic/native builders in one process, one checked NPU; all attention math unchanged. Wall times exclude compilation. Full E2E includes each builder adapter and metadata transfers.'}
    for mask in ('text_image','window'):
        trials=[json.loads((root/f'{mask}-seed{s}.json').read_text()) for s in range(3)]
        assert all(x['status']=='passed' and x['no_compilation_during_timing'] for x in trials)
        assert len({x['source_sha256'] for x in trials})==1
        checks=sum(len(c['checks']) for t in trials for c in t['correctness'])
        assert checks==72
        assert all(c['mask']['status']=='passed' and c['mask']['positions']==4096**2 for t in trials for c in t['correctness'])
        r={'correctness_tensor_checks':checks,'exact_mask_checks':len(trials)*6,
           'physical_devices':[t['physical_device'] for t in trials],'versions':trials[0]['versions'],
           'source_sha256':trials[0]['source_sha256'],'timing':{},'speedups':{}}
        for kind in ('generic','native'):
            r['timing'][kind]={}
            for scope in ('mask_only','staged_e2e','full_e2e'):
                vals=[t['timing'][kind][scope]['summary']['median'] for t in trials]
                r['timing'][kind][scope]={'median_of_trial_medians_ms':st.median(vals),'trial_medians_ms':vals,
                    'trial_p95_ms':[t['timing'][kind][scope]['summary']['p95'] for t in trials]}
        for scope in ('mask_only','staged_e2e','full_e2e'):
            ratios=[t['timing']['generic'][scope]['summary']['median']/t['timing']['native'][scope]['summary']['median'] for t in trials]
            r['speedups'][scope]=dict(paired_trial_ratios=ratios,median_ratio=st.median(ratios))
        dirs=list((root/f'{mask}-seed0_profile').glob('*/ASCEND_PROFILER_OUTPUT'))
        assert len(dirs)==1
        d=dirs[0];events=json.loads((d/'trace_view.json').read_text())
        if isinstance(events,dict):events=events['traceEvents']
        spans=[e for e in events if e.get('ph')=='X' and any(e.get('name','').startswith(k+'_mask_v') for k in ('generic','native'))]
        assert len(spans)==6
        starts={e['id']:e for e in events if e.get('cat')=='async_npu' and e.get('ph')=='s'}
        finishes={Decimal(e['ts']):starts[e['id']] for e in events if e.get('cat')=='async_npu' and e.get('ph')=='f'}
        groups={k:defaultdict(lambda:dict(total_us=0.,calls=0)) for k in ('generic','native')}
        variant_times={k:[0.,0.,0.] for k in groups}
        classified=[]
        for row in csv.DictReader((d/'kernel_details.csv').open()):
            host=finishes[Decimal(row['Start Time(us)'].strip())]
            time=Decimal(host['ts'])
            hit=[s for s in spans if s['pid']==host['pid'] and s['tid']==host['tid'] and Decimal(s['ts'])<=time<=Decimal(s['ts'])+Decimal(str(s['dur']))]
            assert len(hit)==1,(row['Name'],hit)
            label=hit[0]['name'];kind=label.split('_mask_v')[0];variant=int(label[-1])
            assert row['Device_id']==trials[0]['physical_device']
            g=groups[kind][row['Name']];g['total_us']+=float(row['Duration(us)']);g['calls']+=1
            variant_times[kind][variant]+=float(row['Duration(us)'])
            classified.append(dict(builder=kind,variant=variant,host_flow_timestamp=host['ts'],raw=row))
        for target in ('create_mask_kernel','pack_partial_blocks_kernel'):
            assert sum(x['calls'] for k,x in groups['native'].items() if target in k)==3
            assert not any(target in k for k in groups['generic'])
        native_bool_gathers=[x for x in classified if x['builder']=='native' and x['raw']['Name']=='aclnnIndex_IndexAiCore_Index' and x['raw']['Input Data Types'].startswith('BOOL')]
        assert not native_bool_gathers
        generic_bool_gathers=[x for x in classified if x['builder']=='generic' and x['raw']['Name']=='aclnnIndex_IndexAiCore_Index' and x['raw']['Input Data Types'].startswith('BOOL')]
        assert len(generic_bool_gathers)==3
        r['profile']=dict(device_task_sum_us_by_variant=variant_times,groups=groups,classified_kernels=classified,
                          native_large_bool_gather_count=0,
                          generic_large_bool_gather_mean_us=sum(float(x['raw']['Duration(us)']) for x in generic_bool_gathers)/3,
                          mean_task_counts={k:sum(x['calls'] for x in g.values())/3 for k,g in groups.items()},
                          kernel_csv=str((d/'kernel_details.csv').relative_to(root)))
        analysis['masks'][mask]=r
    (root/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
    lines=['# Mojo 专用 Triton mask builder 复测','',
           'L=4096，B=1，Hq/Hkv=16/8，D=128，BF16；前向/dQ/dK-dV与mask tile均为128×128。仅使用hw/950-perf原有代码，无仓库源码修改。沿用Mojo基线的torch-npu post8、Triton-Ascend 3.2.2与CANN 9.1.0，以避免软件升级混入builder对比。', '',
           'text/image直接映射到原生sparse模式，W使用每组动态窗口，G=4。window映射为全体同一segment、无image（modality=-1）、G=0，因此严格退化为 q>=k 且 q-k<=W。CPU参考始终使用原始callback，不使用适配后的公式。', '',
           '六个进程，每个在同一空闲卡上交替运行通用和专用builder。每种mask三个种子，每个种子三组动态metadata，两个builder。共36次全4096²位置mask逐位检查、144项输出/dQ/dK/dV CPU FP32对照通过（atol=rtol=0.005）。packed索引、偏移和partial/full块数量也已核对。', '',
           '实际launch参数审计确认三个attention阶段BLOCK_M/N=128并读取packed mask，原生builder执行create_mask_kernel(TILE=128, CLASSIFY=True, STORE_MASK=True)和pack_partial_blocks_kernel(Q/KV_BLOCK_SIZE=128)。审计代理仅在正确性检查期间启用，计时前恢复原JIT对象；编译缓存清单在计时前后未变化。', '',
           '## 正常墙钟计时','',
           '单位ms；数值为三轮中位数的中位数，每轮每项30次采样。每个输入变体两种builder的先后顺序平衡。mask-only包含完整builder调用、内部分配/回读和最终同步；staged E2E另含调度、前向、反向及辅助核；full E2E再计入各builder所需的CPU metadata适配和H2D。均排除初始QKV/上游梯度随机生成与编译。', '',
           '| Mask | 指标 | 通用builder | 专用Triton builder | 配对三轮加速比中位数 |','|---|---|---:|---:|---:|']
    for mask,r in analysis['masks'].items():
        for scope,label in [('mask_only','mask构建'),('staged_e2e','元数据已就绪的端到端'),('full_e2e','含CPU准备/传输的端到端')]:
            g=r['timing']['generic'][scope]['median_of_trial_medians_ms'];n=r['timing']['native'][scope]['median_of_trial_medians_ms']
            lines.append(f"| {mask} | {label} | {g:.3f} | {n:.3f} | {r['speedups'][scope]['median_ratio']:.3f}× |")
    lines+=['','加速比先逐轮配对计算再取中位数，未由表中两个汇总值相除。原始样本、p95及卡ID均保留；没有删除异常值。full E2E使用各路径真实需要的元数据形式：通用callback捕获device window tensor，原生接口接受host W标量；适配和传输均计入full E2E，不计入mask-only/staged范围。', '',
            '## 设备mask构建任务','',
            '来自单独profiling，以下为三组变体的算术平均μs，不与上面的墙钟时间相加，也不能用两者相减精确求CPU开销。使用torch_to_npu异步关联归属任务，每个导出任务恰好统计一次；不按设备时间是否落在CPU注释窗口内截断。', '',
            '| Mask | 通用任务总时间 | 原生任务总时间 | 原生生成+分类kernel | 原生打包kernel |','|---|---:|---:|---:|---:|']
    for mask,r in analysis['masks'].items():
        p=r['profile'];g=st.mean(p['device_task_sum_us_by_variant']['generic']);n=st.mean(p['device_task_sum_us_by_variant']['native'])
        ks=[sum(v['total_us'] for k,v in p['groups']['native'].items() if name in k)/3 for name in ('create_mask_kernel','pack_partial_blocks_kernel')]
        lines.append(f'| {mask} | {g:.1f} | {n:.1f} | {ks[0]:.1f} | {ks[1]:.1f} |')
    lines+=['','| Mask | 通用/原生设备任务数（每次构建） | 通用大BOOL gather（μs） |','|---|---:|---:|']
    for mask,r in analysis['masks'].items():
        p=r['profile'];c=p['mean_task_counts']
        lines.append(f"| {mask} | {c['generic']:.0f} / {c['native']:.0f} | {p['generic_large_bool_gather_mean_us']:.1f} |")
    lines+=['','专用builder的trace确认没有旧通用路径的大BOOL高级索引gather。它仍分配stripe dense mask、执行若干PyTorch前缀和/回读/索引整理，并保留block-mask稀疏索引装配；不是整个builder变成单个kernel。4096情况下两种builder均只有一个stripe。', '',
            '每个进程均通过run_npu.py重新检查npu-smi，选择健康、无附着进程、利用率为零且低显存占用的卡；一次只用一张卡，顺序执行。MAX_JOBS=4，TORCHINDUCTOR_COMPILE_THREADS=4。CANN路径保持/usr/local/Ascend/cann-9.1.0。', '',
            '首次启动在记录发行包名时失败，未进入mask验证/计时；已修正为byted-mojo-opset，失败日志单独保存在logs/mojo-native-mask-all128。报告只统计新目录中的完整通过试验。', '',
            '[分析与逐任务记录](analysis.json)。每个mask-seed JSON包含全部正确性、launch审计、原始计时、环境和源码hash；日志保留每次启动前的卡状态。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:24]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    main(p.parse_args().directory)
