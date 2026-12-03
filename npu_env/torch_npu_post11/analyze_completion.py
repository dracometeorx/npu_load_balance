"""CPU-only coverage, timing, compilation and pipeline report for the migration."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'flex_study'))
from analyze_efficiency import count, PEAK_TFLOPS
from analyze_performance import kernel_phase


@lru_cache(None)
def pairs(mask,length):
    return [count(mask,length,v)['useful_pairs_per_head'] for v in range(3)]


def profile(root,job,result):
    paths=list((root/(job['id']+'_profile')).glob('*/ASCEND_PROFILER_OUTPUT/kernel_details.csv'))
    assert len(paths)==1,paths
    rows=list(csv.DictReader(paths[0].open()))
    c=result['case'];repeat=c.get('profile_repeats',1)
    phase={k:[r for r in rows if kernel_phase(r['Name'])==k] for k in ('forward','dq','dkdv')}
    assert all(len(v)==3*repeat for v in phase.values()),{k:len(v) for k,v in phase.items()}
    assert all(r['Device_id']==result['environment']['physical_device'] for r in rows)
    times={k:sum(float(r['Duration(us)']) for r in rs) for k,rs in phase.items()}
    total=sum(float(r['Duration(us)']) for r in rows)
    units=c['q_heads']*128*sum(pairs(c['mask'],c['length']))*repeat
    mfu={k:100*f*units/(t*1e6*PEAK_TFLOPS) for k,f,t in
         [('forward',4,times['forward']),('backward_useful',8,times['dq']+times['dkdv']),
          ('backward_repo_coefficient',14,times['dq']+times['dkdv']),('full_training_device',12,total)]}
    metrics=('aic_mac_ratio','aic_mte1_ratio','aic_mte2_ratio','aic_mte3_ratio',
             'aic_fixpipe_ratio','aiv_vec_ratio','aiv_mte2_ratio','aiv_mte3_ratio','cube_utilization(%)')
    return dict(kernel_csv=str(paths[0].relative_to(root)), main_mean_us={k:v/(3*repeat) for k,v in times.items()},
                mfu_percent=mfu,total_device_mean_us=total/(3*repeat),
                auxiliary_device_mean_us=(total-sum(times.values()))/(3*repeat),
                pipeline={k:{metric:[r[metric] for r in rs] for metric in metrics} for k,rs in phase.items()},
                main_raw_rows=phase,
                scope='Separate instrumented profile. Full-training device includes fresh external mask plus all forward/backward auxiliaries; excludes host time and memcpy. No per-core inference from aggregate pipe counters.')


def main(root):
    manifest=json.loads((root/'plan.json').read_text());coverage=defaultdict(Counter)
    records=[];latencies=defaultdict(list);compiler=[]
    project=Path(__file__).resolve().parents[2]
    for item in manifest['reused']:
        coverage[item['stage']]['reused']+=1
        if item['stage']=='benchmark':
            r=json.loads((project/item['source']).read_text());c=item['case']
            latencies[(c['mask'],c['length'],c['reuse'])].append(dict(seed=c['seed'],median_ms=r['timing']['staged_metadata_e2e_ms']['median'],source=item['source']))
    for job in manifest['jobs']:
        p=root/(job['id']+'.json');r=json.loads(p.read_text()) if p.exists() else {}
        status=r.get('status','not_run');coverage[job['stage']][status]+=1
        rec=dict(id=job['id'],stage=job['stage'],status=status)
        if status=='passed':
            assert r['environment']['versions']['torch-npu']=='2.7.1.post11' and r['mask_out']
            assert r['cann_path']=='/usr/local/Ascend/cann-9.1.0'
            checks=[v for version in r['correctness'] for v in version['checks'].values()]
            assert all(v['close'] and v['finite'] for v in checks)
            rec.update(checks=len(checks),device=r['environment']['physical_device'])
            if job['stage']=='benchmark':
                c=job['case'];latencies[(c['mask'],c['length'],c['reuse'])].append(dict(seed=c['seed'],median_ms=r['timing']['e2e_ms_per_attention']['median'],source=p.name))
            if job['stage']=='compiler':
                states=[dict(phase=x['phase'],stats=x['state'].get('stats',{}),
                             triton_artifacts=len(x['state']['triton_metadata_files'])) for x in r['compile_states']]
                compiler.append(dict(id=job['id'],states=states));rec['compiler_states']=states
            if job['stage'] in ('profile','tiles'):rec['profile']=profile(root,job,r)
            if job['stage']=='tails':rec['timing']=r['timing']
        elif status=='failed':rec['error']=r.get('error',r.get('traceback',''))
        records.append(rec)
    analysis=dict(coverage={k:dict(v) for k,v in coverage.items()},records=records,compiler=compiler,
                  latency=[dict(mask=k[0],length=k[1],reuse=k[2],trials=v,median_ms=st.median(x['median_ms'] for x in v)) for k,v in sorted(latencies.items())],
                  reused=manifest['reused'],tile_policy=manifest['tile_policy'])
    (root/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
    lines=['# post11 Inductor 完整矩阵补测','',
           '环境固定 torch-npu 2.7.1.post11 / PyTorch 2.7.1 / CANN 9.1.0，mask_out=True；主矩阵前向/dQ/dK-dV 均为128×128，单独tile扫描除外。每个进程前重新检查空闲卡，顺序单卡，MAX_JOBS=TORCHINDUCTOR_COMPILE_THREADS=4。', '',
           '| 阶段 | 新通过 | 已有结果复用 | 失败 | 超时 | 未完成 |','|---|---:|---:|---:|---:|---:|']
    for stage,c in coverage.items():
        lines.append(f"| {stage} | {c['passed']} | {c['reused']} | {c['failed']} | {c['timeout']} | {sum(v for k,v in c.items() if k not in ('passed','reused','failed','timeout'))} |")
    lines+=['','## 主矩阵','',
            '单位ms/attention；三轮各30次采样的中位数汇总。一次动态mask构建+K次完整前向/反向，除以K；含预计算、归约等辅助核和CPU调度/回读，元数据初始准备及H2D不计入此历史对比口径。不得与包含CPU准备/H2D的完整端到端混用。原始记录保留各轮分布。已有4096 text/image/window K=1复用此前staged-metadata数据。', '',
            '| Mask | Tokens | K | 已有轮数/3 | 耗时 |','|---|---:|---:|---:|---:|']
    for r in analysis['latency']:lines.append(f"| {r['mask']} | {r['length']} | {r['reuse']} | {len(r['trials'])}/3 | {r['median_ms']:.3f} |")
    lines+=['','## 单头尾块与重编译','',
            '| Q 块数 | 种子数 | 每次前向+反向（含 mask 构建，ms） |','|---:|---:|---:|']
    tail_trials=defaultdict(list)
    for job,record in zip(manifest['jobs'],records):
        if job['stage']=='tails' and record['status']=='passed':
            tail_trials[job['case']['length']//128].append(record['timing']['e2e_ms_per_attention']['median'])
    for blocks,values in sorted(tail_trials.items()):
        lines.append(f'| {blocks} | {len(values)} | {st.median(values):.3f} |')
    lines+=['','| 动态更新方式 | 首次调用之后的累计 Dynamo 图数 | 最终累计图数 |','|---|---:|---:|']
    for item in compiler:
        states=item['states'];mode=item['id'].split('_mode-')[-1]
        lines.append(f"| {mode} | {states[0]['stats'].get('unique_graphs',0)} | {states[-1]['stats'].get('unique_graphs',0)} |")
    lines+=['','## Tile / trace','',
            '扫描名称中的 default 沿用旧版对照配置，显式指定前向 64×64、反向 16×16。f 开头只改前向，b 开头只改反向；每项实际生成的三个 tile 可查对应 JSON 的 generated_calls。', '',
            'post11固定num_stages=2、num_warps=4。旧版f128x128s1资源探针在新版没有独立配置含义，未伪装成stage=1。下表kernel时间和MFU来自单独profiling，不与正常墙钟时间相加；MFU峰值参考378 TFLOPS，前向4HDE、反向有效8HDE，另在JSON保留仓库系数14HDE。实际卡为28 Cube / 56 Vector核。', '',
            '| 配置 | 前向μs | dQ μs | dK/dV μs | 前向MFU | 反向有效MFU |','|---|---:|---:|---:|---:|---:|']
    for r in records:
        if 'profile' in r:
            p=r['profile'];t=p['main_mean_us'];m=p['mfu_percent']
            lines.append(f"| {r['id']} | {t['forward']:.1f} | {t['dq']:.1f} | {t['dkdv']:.1f} | {m['forward']:.2f}% | {m['backward_useful']:.2f}% |")
    lines+=['','## 限定与证据','',
            '每个用例先验证三组动态mask的输出/dQ/dK/dV（atol=rtol=0.005）；小输入用独立CPU FP32参考，大输入用独立分块NPU FP32解析梯度，HF32关闭。失败不会进入性能汇总，也不会悄悄缩小tile重跑。实际生成代码的tile及预计算mask读取均有审计记录。', '',
            '已有全128 text/image/window逐核结果位于此前performance/cores，不重复采集。本次tile扫描的聚合流水线指标不代表逐核负载。本次不运行Mojo，不把历史post8结果标成新版，也不据此宣称负载均衡带来的因果加速。', '',
            '完整清单：[plan.json](plan.json)；状态、原始pipeline指标和编译计数：[analysis.json](analysis.json)。每个用例的JSON/log/command以及编译缓存独立保留。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(analysis['coverage'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    main(p.parse_args().directory)
