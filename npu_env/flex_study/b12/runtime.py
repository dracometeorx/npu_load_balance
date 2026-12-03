"""Adapters for the deployed post11 and Mojo A5 public attention entry points."""
import contextlib
import gzip
import hashlib
import importlib
import importlib.metadata as md
import linecache
import os
import re
from pathlib import Path
import sys

from cases import ROOT, OUT, L, D, HQ, HKV, BLOCK, truth_path
sys.path.insert(0,str(ROOT/"npu_env/flex_study"))
sys.path.insert(0,str(ROOT/"mojo_opset"))
sys.path.insert(0,str(ROOT/"npu_env/torch_npu_post11"))
from masks import metadata, mask_callback, chunked_reference

STRATEGY = "TORCHINDUCTOR_ASCEND_FLEX_ATTENTION_DISPATCH_STRATEGY"


class Runtime:
    def __init__(self, case, result, tile_n=128, dispatch=None, multibuffer=None):
        self.case, self.result, self.tile_n = case, result, tile_n
        assert os.environ["NPU_PREFLIGHT_DEVICE"] == os.environ["ASCEND_RT_VISIBLE_DEVICES"]
        assert os.environ["MAX_JOBS"] == os.environ["TORCHINDUCTOR_COMPILE_THREADS"] == "4"
        assert Path("/usr/local/Ascend/cann").resolve()==Path("/usr/local/Ascend/cann-9.1.0")
        os.environ.update(MOJO_ASCEND_ARCH="a5",MOJO_BACKEND="ttx",MOJO_RUN_MODE="EAGER")
        inherited=os.environ.pop(STRATEGY,None)
        if dispatch: os.environ[STRATEGY]=dispatch
        import torch
        import torch_npu
        self.t=torch
        self.sync=torch.npu.synchronize
        self.training=case.mode=="train"
        torch.set_num_threads(4)
        torch.npu.set_device(0)
        torch.npu.matmul.allow_hf32=False
        torch.set_grad_enabled(self.training)
        assert torch.npu.device_count()==1
        versions={n:md.version(n) for n in ("torch","torch-npu","triton","triton-ascend")}
        assert versions["torch-npu"]=="2.7.1.post"+("11" if case.impl=="post11" else "8")
        result.update(versions=versions,card=os.environ["NPU_PREFLIGHT_DEVICE"],cann="9.1.0",
                      inherited_dispatch=inherited,dispatch_env=os.environ.get(STRATEGY))
        if case.impl=="post11":
            import torch_npu._inductor
            from torch_npu._inductor import config
            from torch.nn.attention.flex_attention import create_block_mask,flex_attention
            config.flex_attention.flexattention_mask_out=True
            result["resolved_dispatch"]=config.flex_attention.flexattention_dispatch_strategy
            result["ub_bytes"]=getattr(config,"ub_size",None)
            assert result["resolved_dispatch"]==dispatch
            opts={k:128 for k in ("BLOCK_M","BLOCK_N","BLOCK_M1","BLOCK_N1","BLOCK_M2","BLOCK_N2")}
            opts["BLOCK_N1"]=tile_n
            result.update(kernel_options=opts,mask_out=True,enable_gqa=True,fullgraph=True,dynamic=False)
            def call(q,k,v,bm):
                return flex_attention(q,k,v,block_mask=bm,enable_gqa=True,kernel_options=opts)
            self.attention=torch.compile(call,fullgraph=True,dynamic=False,backend="inductor")
            self.builder=create_block_mask
            return
        base="mojo_opset.backends.ttx.kernels.npu.a5."
        if case.impl=="swa":
            from mojo_opset import MojoSWAFunction
            self.module=importlib.import_module(base+"swa")
            assert MojoSWAFunction.forward.__module__.startswith("mojo_opset.backends.ttx")
            self.attention=MojoSWAFunction.apply
            self.names=["_swa_fwd_kernel","_swa_bwd_dq_kernel","_swa_bwd_dkdv_kernel"]
            for name in self.names:
                kernel=getattr(self.module,name)
                bn=tile_n if "dkdv" in name else BLOCK
                ref=OUT/case.key/"validate-0-fresh.json"
                selected=None
                if result["action"] in ("bench","pmu","trace") and ref.is_file():
                    import json
                    baseline=json.loads(ref.read_text())
                    audit=next((z for z in baseline.get("checks",[]) if z.get("launches")),None)
                    if audit:
                        selected=next(z["params"]["multibuffer"] for z in audit["launches"] if z["kernel"]==name)
                if multibuffer is not None and "dkdv" in name: selected=bool(multibuffer)
                kernel.configs=[c for c in kernel.configs if c.kwargs["BLOCK_M"]==BLOCK
                                and c.kwargs["BLOCK_N"]==bn and (selected is None or c.kwargs["multibuffer"]==selected)]
                assert kernel.configs
        elif case.impl=="flash":
            from mojo_opset import MojoPagedPrefillGQA
            self.attention=MojoPagedPrefillGQA(is_causal=True,gqa_layout="AABB")
            assert type(self.attention).__module__.startswith("mojo_opset.backends.ttx")
            self.module=importlib.import_module(base+"flash_attention")
            self.names=["paged_prefill_kernel"]
        else:
            from mojo_opset.experimental import MojoFlexAttentionFunction,mojo_flex_attention
            from mojo_opset.backends.ttx.functions import flex_attention as wrapper
            self.module=importlib.import_module(base+"flex_attention")
            assert wrapper.flex_attention_fwd.__module__==self.module.__name__
            assert MojoFlexAttentionFunction.forward.__module__==wrapper.__name__
            self.attention=mojo_flex_attention
            self.builder=self.module.create_block_mask_patched
            self.names=["flex_attention_kernel","flex_attention_backward_dq_kernel",
                        "flex_attention_backward_dkdv_kernel","flex_attention_backward_dkdv_kernel_tasklist"]
            if case.impl=="rr":
                self.module._may_need_q_task_schedule=lambda *a,**kw:False
                original=self.module._build_dkdv_side_plan
                def round_robin(bm,Z,Hkv,num_kv_blocks,sparse_kv_multiple,num_core,device,build_dkdv):
                    return original(bm,Z,Hkv,num_kv_blocks,sparse_kv_multiple,num_core,device,False)
                self.module._build_dkdv_side_plan=round_robin
        result.update(source=self.module.__file__,source_sha256=hashlib.sha256(Path(self.module.__file__).read_bytes()).hexdigest())

    def inputs(self,seed):
        t=self.t
        gen=t.Generator().manual_seed(seed)
        def rand(h):
            return t.randn((1,h,L,D),generator=gen).to(t.bfloat16).npu()
        self.qkv=[rand(h).detach().requires_grad_(self.training) for h in (HQ,HKV,HKV)]
        self.grad=rand(HQ)/D**.5 if self.training else t.zeros_like(self.qkv[0])
        assert all(x.requires_grad==self.training for x in self.qkv)
        if self.result["action"] in ("audit","validate"):
            self.result.setdefault("input_sha256",{})[seed]=[
                hashlib.sha256(x.detach().cpu().view(t.uint8).numpy().tobytes()).hexdigest()
                for x in self.qkv+([self.grad] if self.training else [])]

    def host(self,s):
        t=self.t
        impl,mask=self.case.impl,self.case.mask
        if impl in ("swa","flash"):
            return dict(lengths=t.tensor([0,L],dtype=t.int32),**(
                dict(pages=t.arange(L//BLOCK,dtype=t.int32)[None,:]) if impl=="flash" else {}))
        if mask=="text_image":
            h=metadata(t,L,s["variant"])
            return {k:h[k] for k in ("segment","start","modality","window")}
        if impl=="mojo":
            return dict(segment=t.zeros(L,dtype=t.int64),start=t.zeros(L,dtype=t.int64),
                        modality=t.full((L,),-1,dtype=t.int64))
        return {} if mask=="causal" else dict(window=t.tensor(s["W"]))

    def build(self,s,h,verify=False):
        t=self.t
        impl,mask=self.case.impl,self.case.mask
        if impl in ("swa","flash"):
            q,k,v=[x.detach().squeeze(0).transpose(0,1).contiguous().requires_grad_(self.training) for x in self.qkv]
            if impl=="swa":
                return (q,k,v,h["lengths"],self.grad.squeeze(0).transpose(0,1).contiguous())
            pages=h["pages"]
            def pack(x):
                buf=x.reshape(L//BLOCK,BLOCK,HKV,D).transpose(1,2).contiguous()
                if verify:
                    restored=buf[pages.long().flatten()].transpose(1,2).reshape_as(x)
                    assert t.equal(restored,x)
                return buf
            pk,pv=pack(k),pack(v)
            self.attention.prepare_metadata(h["lengths"],h["lengths"],HQ,HKV,BLOCK)
            return q,pk,pv,h["lengths"],pages
        if impl=="mojo":
            p=dict(q=self.qkv[0],total_s=L,segment_ids=h["segment"],doc_start=h["start"],
                   modality=h["modality"],sliding_window=s["W"],global_window=s["G"])
            return self.module._build_packed_block_mask_streaming("sparse",p,L,BLOCK,BLOCK,classify_strategy="fused")
        if mask=="causal":
            def rule(b,h,q,k): return q>=k
        elif mask in ("window","window_sink"):
            w=h["window"]
            if mask=="window":
                def rule(b,h,q,k): return (q>=k)&(q-k<=w)
            else:
                def rule(b,h,q,k): return (q>=k)&((q-k<=w)|(k<4))
        else:
            rule=mask_callback(mask,dict(h,frame=None))
        return self.builder(rule,B=1,H=1,Q_LEN=L,KV_LEN=L,device="npu",BLOCK_SIZE=BLOCK)

    def prepare(self,s,verify=False):
        return self.build(s,{k:x.npu() for k,x in self.host(s).items()},verify)

    def forward(self,s,r):
        if self.case.impl=="swa":
            q,k,v,lens,_=r
            return self.attention(q,k,v,lens,lens,True,s["W"],s["G"],D**-.5,False,True)
        if self.case.impl=="flash":
            q,k,v,lens,pages=r
            return self.attention(q,k,v,lens,pages,D**-.5,lens)
        return self.attention(*self.qkv,r)

    def clear(self,r):
        xs=r[:3] if self.case.impl=="swa" else self.qkv
        for x in xs: x.grad=None

    def backward(self,out,r):
        if self.training:
            out.backward(r[-1] if self.case.impl=="swa" else self.grad)

    def run(self,s,r):
        self.clear(r)
        out=self.forward(s,r)
        self.backward(out,r)
        return out

    def verify(self,s,r,out):
        t=self.t
        truth=t.frombuffer(bytearray(gzip.decompress(truth_path(self.case.mask,s["variant"]).read_bytes())),
                           dtype=t.bool).reshape(L,L)
        impl=self.case.impl
        if impl not in ("swa","flash"):
            n=L//BLOCK
            got=t.zeros_like(truth)
            if impl=="post11":
                pos=t.arange(L,device="npu")
                partial=r.mask_mod(0,0,pos[:,None],pos[None,:]).cpu()
            else:
                packed=r.packed_partial_mask.cpu()
                table=r.partial_block_table.cpu()
            for full,nums,idx in ((True,r.full_kv_num_blocks,r.full_kv_indices),
                                  (False,r.kv_num_blocks,r.kv_indices)):
                nums,idx=nums.cpu().reshape(n),idx.cpu().reshape(n,-1)
                for qb in range(n):
                    for kb in idx[qb,:int(nums[qb])].tolist():
                        rows,cols=slice(qb*BLOCK,(qb+1)*BLOCK),slice(kb*BLOCK,(kb+1)*BLOCK)
                        got[rows,cols]=True if full else (partial[rows,cols] if impl=="post11" else packed[table[qb,kb]])
            assert t.equal(got,truth)
        def canonical(x):
            return x.transpose(0,1).unsqueeze(0) if impl in ("swa","flash") else x
        measured=[canonical(out)]
        if self.training:
            measured.extend(canonical(x.grad) for x in (r[:3] if impl=="swa" else self.qkv))
        refs=chunked_reference(t,*(x.detach().cpu() for x in self.qkv),self.grad.cpu(),
                               lambda b,h,q,k:truth[q,k])
        checks={}
        for name,x,y in zip(("O","dQ","dK","dV"),measured,refs):
            x=x.detach().float().cpu()
            t.testing.assert_close(x,y,atol=.005,rtol=.005)
            checks[name]=float((x-y).abs().max())
        if impl in ("swa","flash"):
            # Uniform scores and one indicator value-channel per boundary key.
            probes=[(L-1,L-1-s["W"]),(L-1,max(0,L-2-s["W"])),(L-1,3),(L-1,4),(127,128),(128,128)]
            original=self.qkv
            try:
                self.qkv=[t.zeros_like(x) for x in original]
                for ch,(_,k) in enumerate(probes): self.qkv[2][:,:,k,ch]=1
                with t.no_grad():
                    pr=self.prepare(s)
                    probe=canonical(self.forward(s,pr)).float().cpu()
                for ch,(q,k) in enumerate(probes):
                    want=float(truth[q,k])/int(truth[q].sum())
                    t.testing.assert_close(probe[0,:,q,ch],t.full((HQ,),want),rtol=.01,atol=1e-6)
            finally:
                self.qkv=original
        return checks

    def audit(self,s):
        t=self.t
        records=[]
        def spy(frame,event,arg):
            if event=="call" and frame.f_code.co_name=="call" and str(os.environ["TORCHINDUCTOR_CACHE_DIR"]) in frame.f_code.co_filename:
                return lines
        def lines(frame,event,arg):
            if event=="line":
                path=frame.f_code.co_filename
                line=linecache.getline(path,frame.f_lineno).strip()
                records.append(dict(file=path,line=frame.f_lineno,code=line))
            return lines
        originals={}
        class Launch:
            def __init__(self,kernel,name): self.kernel,self.name=kernel,name
            def __getattr__(self,k): return getattr(self.kernel,k)
            def __getitem__(self,grid):
                invoke=self.kernel[grid]
                def call(*args,**kw):
                    ret=invoke(*args,**kw)
                    names=getattr(self.kernel,"arg_names",[])
                    params=dict(zip(names,args),**kw)
                    opts={k:v for k,v in params.items() if isinstance(v,(int,bool)) and
                          (k.isupper() or k in ("gqa_interleave","num_q_heads","num_kv_heads","page_size"))}
                    best=getattr(self.kernel,"best_config",None)
                    if best is not None: opts.update(best.kwargs)
                    records.append(dict(kernel=self.name,grid=str(grid),params=opts))
                    return ret
                return call
        hooks=[]
        if self.case.impl=="post11":
            self.run(s,self.prepare(s))
            self.sync()
            # The runtime autotuner is shared by the Python frontend and the
            # native autograd engine. Inspect its live caller on either thread.
            from torch_npu._inductor.runtime.triton_heuristics import NPUCachingAutotuner
            from torch._inductor.runtime.triton_heuristics import CachingAutotuner
            def install(cls):
                original=cls.run
                def observed(runner,*args,**kw):
                    fr=sys._getframe(1)
                    while fr and fr.f_code.co_name!="call": fr=fr.f_back
                    if fr:
                        path=fr.f_code.co_filename
                        code=linecache.getline(path,fr.f_lineno).strip()
                        match=re.search(r"(\w+)\.run\(",code)
                        if match:
                            workspaces={}
                            for key,value in fr.f_locals.items():
                                if not re.search("partial|work_items|split_bases|task_offsets|max_sub|use_tasklist",key):
                                    continue
                                if t.is_tensor(value):
                                    workspaces[key]=dict(shape=list(value.shape),dtype=str(value.dtype),
                                        bytes=value.numel()*value.element_size())
                                    if value.dtype==t.int32 and value.numel()<=1024:
                                        workspaces[key]["values"]=value.detach().cpu().tolist()
                                elif isinstance(value,(bool,int)):
                                    workspaces[key]=value
                            records.append(dict(file=path,line=fr.f_lineno,code=code,workspaces=workspaces,
                                called=match[1],shapes=[list(a.shape) for a in args if t.is_tensor(a)],
                                tensor_args=[dict(shape=list(a.shape),dtype=str(a.dtype),bytes=a.numel()*a.element_size())
                                             for a in args if t.is_tensor(a)]))
                    return original(runner,*args,**kw)
                hooks.append((cls,original))
                cls.run=observed
            for cls in (NPUCachingAutotuner,CachingAutotuner): install(cls)
            from torch_npu._inductor.kernel import flex_attention_tasklist as tasklist
            import time
            original_build=tasklist.get_or_build_dkdv_task_list
            def observed_plan(*args,**kwargs):
                start=time.perf_counter_ns()
                use,items,offsets,bases,max_sub=original_build(*args,**kwargs)
                elapsed=time.perf_counter_ns()-start
                plan=dict(spec=s,use=use,items=items.cpu().tolist() if items is not None else None,
                          offsets=offsets.cpu().tolist() if offsets is not None else None,
                          split_bases=bases.cpu().tolist() if bases is not None else None,
                          max_sub=max_sub,host_api_us=elapsed/1000)
                self.result.setdefault("tasklist_calls",[]).append(plan)
                return use,items,offsets,bases,max_sub
            # Generated wrappers may import this function directly.
            from torch._inductor.codecache import PyCodeCache
            plan_bindings=[]
            for mod in [tasklist,*PyCodeCache.modules]:
                for key,obj in list(vars(mod).items()):
                    if obj is original_build:
                        plan_bindings.append((mod,key,obj))
                        setattr(mod,key,observed_plan)
            sys.settrace(spy)
        else:
            auxiliaries={"mojo":["create_mask_kernel","pack_partial_blocks_kernel","block_classify_kernel"],
                         "swa":["_swa_bwd_preprocess"]}.get(self.case.impl,[])
            for name in self.names+auxiliaries:
                originals[name]=getattr(self.module,name)
                setattr(self.module,name,Launch(originals[name],name))
        try:
            r=self.prepare(s,True)
            with t.autograd.set_multithreading_enabled(False):
                out=self.run(s,r)
            self.sync()
        finally:
            sys.settrace(None)
            for cls,fn in hooks: cls.run=fn
            if self.case.impl=="post11":
                for mod,key,obj in plan_bindings: setattr(mod,key,obj)
            for name,kernel in originals.items(): setattr(self.module,name,kernel)
        data=dict(spec=s,launches=records)
        if self.case.impl=="post11":
            from audit_ub_retest import callsite_evidence
            directory=Path(os.environ["TORCHINDUCTOR_CACHE_DIR"])
            calls=callsite_evidence(directory)
            active=[c for c in calls if "reduce" not in c["kernel"] and any(str(directory/c["wrapper"])==row["file"] and
                    (row.get("called")==c["kernel"] or c["kernel"]+".run(" in row["code"]) for row in records)]
            self.result["last_audit"]=dict(active=active,records=records)
            data["active"]=active
            assert {x["phase"] for x in active}==({"forward","dq","dkdv"} if self.training else {"forward"}), (active,records[-8:])
            for c in active:
                source=(directory/c["wrapper"]).read_text()
                c["gqa_groups"]=sorted(set(map(int,re.findall(r"GQA_SHARED_HEADS\s*:\s*tl.constexpr\s*=\s*(\d+)",source))))
                assert c["gqa_groups"]==[HQ//HKV],c
                assert len(c["constants"])==2 and all(val==(self.tile_n if k=="BLOCK_N1" else BLOCK)
                    for k,val in c["constants"].items()) and c["reads_precomputed_mask"]
        else:
            main_records=[row for row in records if row["kernel"] in self.names]
            assert len(main_records)==(3 if self.training else 1),records
            for rec in main_records:
                p=rec["params"]
                assert p.get("BLOCK_M",p.get("BLOCK_SIZE_M"))==BLOCK and p.get("BLOCK_N",p.get("BLOCK_SIZE_N"))==(self.tile_n if "dkdv" in rec["kernel"] else BLOCK),rec
            if self.case.impl not in ("swa","flash"):
                plan=r._load_balance_plan
                data["plan"]={key:(val.detach().cpu().tolist() if t.is_tensor(val) else val)
                              for key,val in vars(plan).items() if isinstance(val,(int,bool)) or t.is_tensor(val)}
        if self.case.impl=="swa":
            for rec in main_records:
                p=rec["params"]
                assert p["NUM_Q_HEADS"]==HQ and p["NUM_KV_HEADS"]==HKV and not p["GQA_INTERLEAVE"],p
        if self.case.impl=="flash":
            data["paged_cache_shape"]=list(r[1].shape)
            assert list(r[1].shape)==[L//BLOCK,HKV,BLOCK,D]
        data["max_abs"]=self.verify(s,r,out)
        return data
