"""Post11 all-128 timing and profiling; run through the NPU availability guard."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'flex_study'))
from masks import metadata, mask_callback, chunked_reference
from worker import summary, compiler_state
from audit_ub_retest import callsite_evidence


def main(args, result):
    assert os.environ.get('NPU_PREFLIGHT_DEVICE') == os.environ.get('ASCEND_RT_VISIBLE_DEVICES')
    assert os.environ.get('NPU_PREFLIGHT_DEVICE') is not None
    assert os.environ['MAX_JOBS'] == os.environ['TORCHINDUCTOR_COMPILE_THREADS'] == '4'
    assert Path('/usr/local/Ascend/cann').resolve() == Path('/usr/local/Ascend/cann-9.1.0')
    import torch
    import torch_npu
    import torch_npu._inductor
    from torch_npu._inductor import config
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    config.flex_attention.flexattention_mask_out = True
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    assert torch.npu.device_count() == 1
    torch.npu.matmul.allow_hf32 = False
    options = {k: 128 for k in ('BLOCK_M', 'BLOCK_N', 'BLOCK_M1', 'BLOCK_N1', 'BLOCK_M2', 'BLOCK_N2')}
    result.update(versions={k: md.version(k) for k in ('torch','torch-npu','triton','triton-ascend')},
                  physical_device=os.environ['NPU_PREFLIGHT_DEVICE'], cann_path=str(Path('/usr/local/Ascend/cann').resolve()),
                  kernel_options=options, mask_out=True, shape=dict(batch=1,q_heads=16,kv_heads=8,length=4096,head_dim=128),
                  dtype='bfloat16', max_jobs=4, compile_threads=4)
    assert result['versions']['torch-npu'] == '2.7.1.post11'
    def save(phase):
        result['phase'] = phase
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print('PHASE', phase, flush=True)
    def telemetry():
        p = subprocess.run(['npu-smi','info','-t','common','-i',result['physical_device']],capture_output=True,text=True)
        return dict(stdout=p.stdout,stderr=p.stderr,exit_code=p.returncode)
    result['telemetry_before'] = telemetry()
    gen = torch.Generator().manual_seed(args.seed)
    def rand(shape):
        return torch.randn(shape,generator=gen).to(torch.bfloat16).npu()
    q=rand((1,16,4096,128)).requires_grad_()
    k=rand((1,8,4096,128)).requires_grad_()
    v=rand(k.shape).requires_grad_()
    grad=rand(q.shape)/128**0.5
    def attention(q,k,v,bm):
        return flex_attention(q,k,v,block_mask=bm,enable_gqa=True,kernel_options=options)
    attention=torch.compile(attention,backend='inductor',fullgraph=True,dynamic=False)
    def cpu_prep(i):
        host=metadata(torch,4096,i%3,'cpu')
        return host,mask_callback(args.mask,host)
    def stage(host):
        data={key:value.npu() for key,value in host.items()}
        return mask_callback(args.mask,data)
    def build(rule):
        return create_block_mask(rule,B=1,H=1,Q_LEN=4096,KV_LEN=4096,device='npu',BLOCK_SIZE=128)
    def train(bm):
        q.grad=k.grad=v.grad=None
        out=attention(q,k,v,bm)
        out.backward(grad)
        return out
    if args.action=='inspect':
        # One invocation per metadata variant for msprof op. Correctness is
        # established separately by the benchmark's CPU reference checks.
        for i in range(3):
            h,_=cpu_prep(i)
            train(build(stage(h)))
            torch.npu.synchronize()
        result['profiled_variants']=[0,1,2]
        result['validation_reference']='Matching seed-0 bench record and prior all128 validation; no reference inside PMU replay.'
    else:
        result['correctness']=[]
        pools=[]
        for i in range(3):
            save('validate_'+str(i))
            h,hr=cpu_prep(i); rule=stage(h); pools.append(rule)
            out=train(build(rule)); torch.npu.synchronize()
            refs=chunked_reference(torch,*(x.detach().cpu() for x in (q,k,v,grad)),hr)
            checks={}
            for name,got,ref in zip(('output','dq','dk','dv'),(out,q.grad,k.grad,v.grad),refs):
                got=got.detach().float().cpu()
                torch.testing.assert_close(got,ref,atol=.005,rtol=.005)
                checks[name]={'status':'passed','max_abs':(got-ref).abs().max().item()}
            result['correctness'].append(dict(variant=i,checks=checks))
        for i in range(6): train(build(pools[i%3]))
        torch.npu.synchronize()
        before=compiler_state(torch)
        save('timing')
        samples=[]; legacy=[]; parts=[]
        for i in range(args.steps):
            torch.npu.synchronize(); t=time.perf_counter()
            h,_=cpu_prep(i); bm=build(stage(h)); train(bm)
            torch.npu.synchronize()
            samples.append((time.perf_counter()-t)*1000)
        # Historical scope excludes initial CPU metadata generation and H2D.
        for i in range(args.steps):
            torch.npu.synchronize(); t=time.perf_counter()
            train(build(pools[i%3])); torch.npu.synchronize()
            legacy.append((time.perf_counter()-t)*1000)
        # Synchronized component diagnostics are not additive E2E times.
        for i in range(args.steps):
            torch.npu.synchronize(); t0=time.perf_counter()
            h,_=cpu_prep(i); t1=time.perf_counter()
            rule=stage(h); torch.npu.synchronize(); t2=time.perf_counter()
            bm=build(rule); torch.npu.synchronize(); t3=time.perf_counter()
            q.grad=k.grad=v.grad=None
            out=attention(q,k,v,bm); torch.npu.synchronize(); t4=time.perf_counter()
            out.backward(grad); torch.npu.synchronize(); t5=time.perf_counter()
            parts.append(dict(zip(('cpu_metadata_ms','h2d_and_callback_ms','block_mask_api_ms',
                                   'forward_api_including_maskout_ms','backward_api_including_maskout_ms'),
                                  [1000*(b-a) for a,b in zip((t0,t1,t2,t3,t4),(t1,t2,t3,t4,t5))])))
        after=compiler_state(torch)
        assert before==after, 'Compilation state changed during timed region'
        result['timing']={'steps':args.steps,'full_e2e_ms':summary(samples),'full_e2e_samples_ms':samples,
                          'staged_metadata_e2e_ms':summary(legacy),'staged_metadata_samples_ms':legacy,
                          'components':{key:summary([p[key] for p in parts]) for key in parts[0]},
                          'component_samples':parts,'no_recompile_during_timing':True,
                          'scope':'Full E2E includes fresh CPU metadata, H2D, block mask, mask_out work inside forward/backward, gradients, final synchronization. QKV and grad generation and compilation excluded. Component walls include host dispatch and waits; not pure device times.'}
        if args.profile:
            save('profile')
            profile_dir=args.output.parent/(args.output.stem+'_profile')
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU],
                record_shapes=True,
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir))) as prof:
                for i in range(3):
                    with torch.profiler.record_function(f'post11_cpu_metadata_v{i}'):
                        h,_=cpu_prep(i)
                    with torch.profiler.record_function(f'post11_h2d_v{i}'):
                        rule=stage(h); torch.npu.synchronize()
                    with torch.profiler.record_function(f'post11_block_mask_v{i}'):
                        bm=build(rule); torch.npu.synchronize()
                    q.grad=k.grad=v.grad=None
                    with torch.profiler.record_function(f'post11_forward_v{i}'):
                        out=attention(q,k,v,bm); torch.npu.synchronize()
                    with torch.profiler.record_function(f'post11_backward_v{i}'):
                        out.backward(grad); torch.npu.synchronize()
                    prof.step()
            result['profile_dir']=str(profile_dir)
    evidence=callsite_evidence(Path(os.environ['TORCHINDUCTOR_CACHE_DIR']))
    assert {x['phase'] for x in evidence}=={'forward','dq','dkdv'}
    assert all(set(x['constants'].values())=={128} and x['reads_precomputed_mask'] for x in evidence)
    result['generated_calls']=evidence
    result['telemetry_after']=telemetry()
    result['status']='passed'
    save('done')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mask',choices=('text_image','window'),required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=30)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--action',choices=('bench','inspect'),default='bench')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    assert args.steps>=3 and args.steps%3==0
    args.output=args.output.resolve();args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise RuntimeError('Refusing to overwrite result')
    result={'status':'running','case':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'started_unix':time.time(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:main(args,result)
    except Exception:
        result.update(status='failed',traceback=traceback.format_exc());traceback.print_exc()
    result['finished_unix']=time.time()
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    sys.exit(0 if result['status']=='passed' else 1)
