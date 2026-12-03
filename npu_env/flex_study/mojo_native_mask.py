"""Compare unmodified Mojo generic/native builders with identical dynamic masks.

Launch only through run_npu.py. The sparse native kernel encodes text/image
directly; window is its all-one-document, no-image, G=0 specialization.
"""
import argparse
import hashlib
import importlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from masks import metadata, mask_callback, chunked_reference
from worker import summary


def main(args, result):
    assert os.environ.get('NPU_PREFLIGHT_DEVICE') is not None
    assert os.environ['ASCEND_RT_VISIBLE_DEVICES']==os.environ['NPU_PREFLIGHT_DEVICE']
    assert os.environ['MAX_JOBS']==os.environ['TORCHINDUCTOR_COMPILE_THREADS']=='4'
    assert Path('/usr/local/Ascend/cann').resolve()==Path('/usr/local/Ascend/cann-9.1.0')
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'mojo_opset'))
    os.environ.update(MOJO_ASCEND_ARCH='a5',MOJO_BACKEND='ttx',MOJO_RUN_MODE='EAGER')
    import torch
    import torch_npu
    from mojo_opset.experimental import mojo_flex_attention,MojoFlexAttentionFunction
    m=importlib.import_module('mojo_opset.backends.ttx.kernels.npu.a5.flex_attention')
    assert MojoFlexAttentionFunction.forward.__module__=='mojo_opset.backends.ttx.functions.flex_attention'
    assert m.TILE_BLOCK_SIZE==m.MASK_BLOCK_SIZE==128
    torch.set_num_threads(4);torch.npu.set_device(0)
    assert torch.npu.device_count()==1
    torch.npu.matmul.allow_hf32=False
    result.update(physical_device=os.environ['NPU_PREFLIGHT_DEVICE'],
                  versions={n:md.version(n) for n in ('torch','torch-npu','triton','triton-ascend','byted-mojo-opset')},
                  source_path=m.__file__,source_sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),
                  cann_path=str(Path('/usr/local/Ascend/cann').resolve()),tile=128,
                  shape=dict(batch=1,q_heads=16,kv_heads=8,length=4096,head_dim=128,dtype='bf16'),
                  max_jobs=4,inductor_compile_threads=4,atol=.005,rtol=.005)
    def save(phase):
        result['phase']=phase;args.output.write_text(json.dumps(result,indent=2)+'\n');print('PHASE',phase,flush=True)
    def telemetry():
        p=subprocess.run(['npu-smi','info','-t','common','-i',result['physical_device']],capture_output=True,text=True)
        return dict(stdout=p.stdout,stderr=p.stderr,exit_code=p.returncode)
    result['telemetry_before']=telemetry()
    gen=torch.Generator().manual_seed(args.seed)
    def rand(shape):return torch.randn(shape,generator=gen).to(torch.bfloat16).npu()
    q=rand((1,16,4096,128)).requires_grad_();k=rand((1,8,4096,128)).requires_grad_();v=rand(k.shape).requires_grad_()
    grad=rand(q.shape)/128**.5
    def prepare(i,kind):
        h=metadata(torch,4096,i%3,'cpu')
        if kind=='generic':
            d={n:x.npu() for n,x in h.items()}
            return mask_callback(args.mask,d)
        if args.mask=='text_image':
            tables=(h['segment'],h['start'],h['modality']);g=4
        else:
            tables=(torch.zeros_like(h['segment']),torch.zeros_like(h['start']),torch.full_like(h['modality'],-1));g=0
        return dict(q=q,total_s=4096,segment_ids=tables[0].npu(),doc_start=tables[1].npu(),
                    modality=tables[2].npu(),sliding_window=int(h['window'].item()),global_window=g)
    def build(kind,p):
        if kind=='native':
            return m._build_packed_block_mask_streaming('sparse',p,4096,128,128,classify_strategy='fused')
        return m.create_block_mask_patched(p,B=1,H=1,Q_LEN=4096,KV_LEN=4096,device='npu',BLOCK_SIZE=128)
    def train(bm):
        q.grad=k.grad=v.grad=None
        out=mojo_flex_attention(q,k,v,bm);out.backward(grad);return out
    def mask_check(bm,rule):
        packed=bm.packed_partial_mask.cpu();table=bm.partial_block_table.cpu()
        nums=bm.kv_num_blocks.cpu().reshape(32);inds=bm.kv_indices.cpu().reshape(32,32)
        fnums=bm.full_kv_num_blocks.cpu().reshape(32);finds=bm.full_kv_indices.cpu().reshape(32,32)
        assert packed.shape==(int(nums.sum()),128,128)
        offsets=bm.partial_mask_offsets.cpu().reshape(32)
        torch.testing.assert_close(offsets,(nums.cumsum(0)-nums).to(offsets.dtype),rtol=0,atol=0)
        seen=[];allowed=0
        for qb in range(32):
            reconstructed=torch.zeros((128,4096),dtype=torch.bool)
            for kb in finds[qb,:int(fnums[qb])].tolist():reconstructed[:,kb*128:(kb+1)*128]=True
            for kb in inds[qb,:int(nums[qb])].tolist():
                ix=int(table[qb,kb]);assert 0<=ix<len(packed);seen.append(ix)
                reconstructed[:,kb*128:(kb+1)*128]=packed[ix]
            expected=rule(0,0,torch.arange(qb*128,(qb+1)*128)[:,None],torch.arange(4096)[None,:])
            assert torch.equal(reconstructed,expected),f'mask mismatch in q block {qb}'
            allowed+=int(expected.sum())
        assert sorted(seen)==list(range(len(packed)))
        return dict(status='passed',positions=4096**2,allowed_pairs=allowed,partial_blocks=len(packed),full_blocks=int(fnums.sum()))
    # Record actual launch kwargs only during validation, then restore JIT
    # objects before timing. No branch code or math is replaced.
    launch_records=[];context={}
    names=('create_mask_kernel','pack_partial_blocks_kernel','flex_attention_kernel',
           'flex_attention_backward_dq_kernel','flex_attention_backward_dkdv_kernel',
           'flex_attention_backward_dkdv_kernel_tasklist')
    originals={n:getattr(m,n) for n in names}
    class LaunchAudit:
        def __init__(self,name,original):self.name=name;self.original=original
        def __getattr__(self,name):return getattr(self.original,name)
        def __getitem__(self,grid):
            invoke=self.original[grid]
            def run(*a,**kw):
                keys=('BLOCK_M','BLOCK_N','TILE','Q_BLOCK_SIZE','KV_BLOCK_SIZE','CLASSIFY','STORE_MASK','USE_PACKED_PARTIAL_MASK')
                launch_records.append(dict(context, kernel=self.name,options={k:kw[k] for k in keys if k in kw}))
                return invoke(*a,**kw)
            return run
    for n,fn in originals.items():setattr(m,n,LaunchAudit(n,fn))
    pools={kind:[prepare(i,kind) for i in range(3)] for kind in ('generic','native')}
    result['correctness']=[]
    try:
        for i in range(3):
            save('validate_'+str(i))
            host=metadata(torch,4096,i,'cpu');rule=mask_callback(args.mask,host)
            refs=chunked_reference(torch,*(x.detach().cpu() for x in (q,k,v,grad)),rule)
            masks=[]
            for kind in ('generic','native'):
                context.update(builder=kind,variant=i)
                bm=build(kind,pools[kind][i]);mc=mask_check(bm,rule);masks.append(mc)
                out=train(bm);torch.npu.synchronize()
                checks={}
                for name,got,ref in zip(('output','dq','dk','dv'),(out,q.grad,k.grad,v.grad),refs):
                    got=got.detach().float().cpu();torch.testing.assert_close(got,ref,atol=.005,rtol=.005)
                    checks[name]=dict(status='passed',max_abs=float((got-ref).abs().max()))
                result['correctness'].append(dict(builder=kind,variant=i,mask=mc,checks=checks))
            assert masks[0]==masks[1]
    finally:
        for n,fn in originals.items():setattr(m,n,fn)
    for row in launch_records:
        opts=row['options']
        if row['kernel'].startswith('flex_attention'):
            assert opts['BLOCK_M']==opts['BLOCK_N']==128 and opts['USE_PACKED_PARTIAL_MASK']
        elif row['kernel']=='create_mask_kernel':assert opts['TILE']==128 and opts['CLASSIFY'] and opts['STORE_MASK']
        else:assert opts['Q_BLOCK_SIZE']==opts['KV_BLOCK_SIZE']==128
    assert sum(r['kernel']=='create_mask_kernel' for r in launch_records)==3
    assert sum(r['kernel']=='pack_partial_blocks_kernel' for r in launch_records)==3
    result['launch_audit']=launch_records
    for i in range(6):
        for kind in ('generic','native'):train(build(kind,pools[kind][i%3]))
    torch.npu.synchronize()
    def cache_state():
        p=Path(os.environ['TRITON_CACHE_DIR'])
        return sorted(str(f.relative_to(p)) for f in p.rglob('*.json') if f.name!='__grp__')
    before=cache_state()
    result['timing']={k:{} for k in ('generic','native')}
    for scope in ('mask_only','staged_e2e','full_e2e'):
        save('timing_'+scope);samples={k:[] for k in ('generic','native')}
        orders=[]
        for i in range(args.steps):
            order=('generic','native') if (i+args.seed)%2==0 else ('native','generic');orders.append(order)
            for kind in order:
                torch.npu.synchronize();t=time.perf_counter()
                prep=prepare(i,kind) if scope=='full_e2e' else pools[kind][i%3]
                bm=build(kind,prep)
                if scope!='mask_only':train(bm)
                torch.npu.synchronize();samples[kind].append((time.perf_counter()-t)*1000)
        for kind in samples:result['timing'][kind][scope]=dict(summary=summary(samples[kind]),samples_ms=samples[kind])
        result.setdefault('timing_orders',{})[scope]=orders
    assert before==cache_state(),'New compiler artifacts during measured loops'
    result['no_compilation_during_timing']=True
    result['timing_scope']='Mask-only/staged E2E exclude initial metadata preparation and H2D. Full E2E includes builder-specific CPU metadata adaptation and H2D, but excludes QKV/grad random generation. All include fresh mask allocations and any sync/readback inside builder; E2E includes scheduling, fwd/bwd and auxiliaries. Paired order alternates.'
    if args.profile:
        save('mask_profile')
        directory=args.output.parent/(args.output.stem+'_profile')
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU],
            record_shapes=True,
            experimental_config=torch_npu.profiler._ExperimentalConfig(profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(directory))) as prof:
            for i in range(3):
                for kind in ('generic','native'):
                    with torch.profiler.record_function(f'{kind}_mask_v{i}'):
                        bm=build(kind,pools[kind][i]);torch.npu.synchronize()
                prof.step()
        result['profile_dir']=str(directory)
    result['telemetry_after']=telemetry();result['status']='passed';save('done')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mask',choices=('text_image','window'),required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=30)
    p.add_argument('--profile',action='store_true');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();assert args.steps>=6 and args.steps%6==0
    args.output=args.output.resolve();args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise RuntimeError('Refusing to overwrite result')
    result={'status':'started','case':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'started_unix':time.time()}
    try:main(args,result)
    except Exception:result.update(status='failed',traceback=traceback.format_exc());traceback.print_exc()
    result['finished_unix']=time.time();args.output.write_text(json.dumps(result,indent=2)+'\n')
    sys.exit(0 if result['status']=='passed' else 1)
