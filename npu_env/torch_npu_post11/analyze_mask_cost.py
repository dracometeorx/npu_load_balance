"""CPU-only mask construction cost breakdown from previously validated traces."""
from collections import defaultdict
import json
from pathlib import Path
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'npu_env/flex_study'))
from analyze_efficiency import count
OUT=ROOT/'npu_env/torch_npu_post11/results/mfu-comparison'
NEW=ROOT/'npu_env/torch_npu_post11/results/performance'
old=json.loads((OUT/'comparison.json').read_text())
new=json.loads((NEW/'analysis.json').read_text())
records=[]
for record in old['results']:
    mask,backend=record['mask'],record['backend']
    if backend=='mojo':
        rows=[r['raw'] for r in record['classified_kernels'] if r['phase']=='mask_build']
    else:
        rows=[r['raw'] for r in new['masks'][mask]['classified_device_kernels'] if r['category']=='block_mask']
    groups=defaultdict(lambda:dict(duration_us=0.,calls=0))
    for row in rows:
        g=groups[row['Name']];g['duration_us']+=float(row['Duration(us)']);g['calls']+=1
    main=sum(record['main_us']['forward'])/3
    forward=sum(record['stage_us']['forward'])/3
    builder=sum(record['stage_us']['mask_build'])/3
    assert abs(sum(g['duration_us'] for g in groups.values())/3-builder)<1e-8
    gather=[r for r in rows if r['Name']=='aclnnIndex_IndexAiCore_Index' and r['Input Data Types'].startswith('BOOL')]
    if backend=='mojo':
        assert len(gather)==3
        for variant,row in enumerate(gather):
            assert row['Output Shapes'].strip('"')==f"{sum(count(mask,4096,variant)['q_partial'])},128,128"
    value=dict(mask=mask,backend=backend,builder_device_us=builder,forward_main_us=main,
               forward_aux_us=forward-main,forward_full_device_us=builder+forward,
               builder_calls_per_variant=len(rows)/3,
               bool_gather_us=sum(float(r['Duration(us)']) for r in gather)/3,
               bool_gather_rows=gather,operator_groups=dict(sorted(groups.items(),key=lambda kv:-kv[1]['duration_us'])))
    if backend=='post11_inductor':
        value['internal_forward_mask_us']=sum(float(r['raw']['Duration(us)']) for r in new['masks'][mask]['classified_device_kernels']
            if r['annotation'].startswith('post11_forward') and r['category']=='internal_mask')/3
    records.append(value)
result=dict(aggregation='Arithmetic mean of three dynamic variants. Device compute-task durations only, not unprofiled wall time.',
            mojo_stripes=dict(target_bytes=256*1024**2,estimated_bytes_per_element=8,max_rows=8192,
                              q_length=4096,stripe_q_blocks=32,actual_stripes=1),results=records)
(OUT/'mask_breakdown.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# 为什么加入 mask 准备后 Mojo 的前向 MFU 较低','',
       '重分析已有数据，未运行 NPU。MFU 分子没有变化，变化来自纳入分母的 mask 准备设备任务时间。下面均为三组动态 mask 的算术平均，单位 μs；与前面报告的中位数略有差别。', '',
       '| Mask | 实现 | 外部 builder | 前向内部辅助 | 前向主核 | 完整前向设备总计 | builder 设备任务数 |',
       '|---|---|---:|---:|---:|---:|---:|']
for r in records:
    lines.append(f"| {r['mask']} | {r['backend']} | {r['builder_device_us']:.1f} | {r['forward_aux_us']:.1f} | {r['forward_main_us']:.1f} | {r['forward_full_device_us']:.1f} | {r['builder_calls_per_variant']:.0f} |")
lines+=['','Mojo 主核略快，但外部 builder 多出的设备时间超过该优势。这里的完整前向包括外部 builder 及 forward 内部全部计算任务；CPU、传输和任务间空隙不在这个 MFU 分母中。', '',
        '## 实际执行的构建路径','',
        'Mojo 本轮 worker 选择 create_block_mask_patched，即通用 PyTorch streaming builder；没有选择另一个 _build_packed_block_mask_streaming / create_mask_kernel 专用 Triton 路径。B=H=1 时，它直接以二维索引调用 mask_mod，避免通用 vmap；随后分类，构建 flags，统计 partial 数量，执行 nonzero、高级索引 gather、cumsum/max、索引表写入和 cat，最后生成双向稀疏索引。', '',
        '该 builder 的 stripe 上限是 256 MiB/(KV_LEN×8)。KV_LEN=4096 时上限为8192行，实际 Q_LEN=4096，因此只执行一个 stripe：本例仍形成覆盖4096²位置的 bool mask（16 MiB），并有大尺寸整数/布尔临时量。不能将这里的额外成本归因于反复遍历多个 stripe；流式实现的峰值内存优势需要在更大规模下另测。', '',
        'post11 外部仍调用未编译的 PyTorch create_block_mask：create_mask/vmap → _convert_mask_to_block_mask → 稀疏索引。分类会将 bool mask 归约，生成 full/partial 表；这一阶段也不是免成本的，trace 中有宽范围比较、INT64 运算、cast、transpose、sum 和 sort。Attention 使用 Inductor，并不意味着外部 create_block_mask 已经整体编译融合。', '',
        '区别在 partial mask 物化：Mojo 从已生成的稠密 bool mask 中，用通用高级索引 gather 出 partial tiles；post11 在编译后的 forward 中，用 offsets、compact_mapping 和 workspace_mask_compact 专门 kernel 对 partial blocks 再执行 mask_mod，直接写入紧凑 buffer。它牺牲少量 predicate 重算，避免该次通用大 gather 和一部分 PyTorch 打包操作。这个判断来自源码和实际 kernel 名称，不是单纯按 API 名推测。', '',
        '## 最直接的打包证据','',
        '| Mask | Mojo 大 bool gather 平均 μs | 输出 partial tiles（3个变体） | post11 前向 offsets+mapping+compact mask 平均 μs |',
        '|---|---:|---|---:|']
for mask in ('text_image','window'):
    m=next(r for r in records if r['mask']==mask and r['backend']=='mojo')
    n=next(r for r in records if r['mask']==mask and r['backend']=='post11_inductor')
    lines.append(f"| {mask} | {m['bool_gather_us']:.1f} | {', '.join(r['Output Shapes'].strip(chr(34)) for r in m['bool_gather_rows'])} | {n['internal_forward_mask_us']:.1f} |")
lines+=['','Mojo 的大 gather 输入为16777216个 BOOL位置，输出是 partial_count×128×128；每组变体只有一次。上述专门 kernel 与 gather 承担的工作范围不完全相同，不能将时间差直接称为某项优化的因果收益，但它明确指出 packed mask 物化值得优化。','',
        '外部 builder 的设备任务数量也一致增加了52个：text/image为167对115，window为149对97。它们包括额外的 flags、nonzero、cumsum/max、index/index_put、copy、cast等。数量增加本身不能线性换算成延迟；源码和各任务duration共同支持定位。', '',
        '## 外部 builder 的高耗时算子','',
        '以下列出每个实现排名前六的算子类型。每项可能包含多次调用；Index中既有元数据索引也有打包gather，不能全部视为一种语义操作。', '',
        '| Mask | 实现 | 算子 | 平均 μs | 每变体调用数 |','|---|---|---|---:|---:|']
for r in records:
    for name,g in list(r['operator_groups'].items())[:6]:
        lines.append(f"| {r['mask']} | {r['backend']} | {name} | {g['duration_us']/3:.1f} | {g['calls']/3:g} |")
lines+=['','## CPU 与端到端口径','',
        'Mojo 的 .tolist()/nonzero、动态分配及负载计划会引入主机协调和等待；这些不会直接体现在设备任务duration之和中。post11 外部 builder 的通用vmap/dispatcher路径也有主机开销。不能用一次profiling的设备时间减去另一轮未profile的API墙钟时间，精确求CPU耗时。', '',
        '已有未profile测量中，text/image 的 Mojo block-mask API 约2.35ms，而post11约5.47ms；元数据已就绪的端到端约3.73ms与6.55ms。也就是说，当前设备阶段MFU排序不能当作text/image端到端排序。window对应端到端约3.21ms与1.88ms。它们来自不同时间的软件栈，保留作历史对照，不是本轮重新配对的性能结论。', '',
        '## 后续优化优先级','',
        '最直接的候选是把 partial tiles 物化改成专用 Triton kernel，并融合 flags/offset/table 等小算子；可比较从dense mask直接按块copy与重算partial predicate两种方案。进一步减少每个stripe的计数回读和动态分配，或者在可复用拓扑时缓存mask。更根本的方向是直接按block判断full/partial/empty，减少完整L² predicate评估。所有候选需要单独消融，不应先承诺收益。', '',
        '证据：[逐算子统计与大gather输入输出](mask_breakdown.json)、[统一MFU与逐任务归属](comparison.json)。实现：Mojo a5/flex_attention.py 的3125–3373行；post11 source_flexattention_template.py 的compact mask模板及source_flex_attention.py的forward workspace分支。']
(OUT/'MASK_COST.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:15]))
