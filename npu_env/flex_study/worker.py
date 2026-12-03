"""One backend/case per process. Launch through ../run_npu.py only."""
import argparse
from collections import Counter
import hashlib
import importlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

from masks import MASKS, chunked_reference, mask_callback, metadata, update_metadata


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("inductor", "mojo", "mojo-rr"), required=True)
    p.add_argument("--action", choices=("validate", "bench", "compile", "profile", "inspect"), default="validate")
    p.add_argument("--mask", choices=MASKS, default="window")
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--q-heads", type=int, default=16)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=("fresh", "inplace", "switch", "scalar"), default="fresh")
    p.add_argument("--reuse", type=int, default=1)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--kernel-options", type=json.loads, default={}, help="Explicit Inductor FlexAttention kernel options (JSON)")
    p.add_argument("--profile-repeats", type=int, default=1)
    p.add_argument("--profile-metrics", choices=("PipeUtilization", "ArithmeticUtilization"), default="PipeUtilization")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.length <= 0 or args.length % 128 or args.q_heads % args.kv_heads or min(args.reuse, args.steps) < 1:
        p.error("positive lengths divisible by 128, divisible GQA heads, and positive steps/reuse required")
    if not isinstance(args.kernel_options, dict) or args.profile_repeats < 1:
        p.error("kernel-options must be a JSON object and profile-repeats must be positive")
    if args.kernel_options and args.backend != "inductor":
        p.error("kernel-options is only supported for the Inductor baseline")
    return args


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, default=str) + "\n")
    tmp.replace(path)


def summary(values):
    ordered = sorted(values)
    return {"median": statistics.median(ordered), "p95": ordered[math.ceil(.95 * len(ordered)) - 1],
            "min": ordered[0], "max": ordered[-1]}


def load_summary(loads):
    mean = statistics.mean(loads)
    return {"loads": loads, "max_mean": max(loads) / mean if mean else 1,
            "coefficient_of_variation": statistics.pstdev(loads) / mean if mean else 0}


def compiler_state(torch):
    from torch._dynamo.utils import counters
    state = {group: dict(counts) for group, counts in counters.items() if counts}
    files = set()
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        directory = Path(os.environ[key])
        for path in directory.rglob("*.json"):
            try:
                info = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(info,dict) and "name" in info and "target" in info:
                files.add(key + "/" + str(path.relative_to(directory)))
    state["triton_metadata_files"] = sorted(files)
    return state


def main(args, result):
    if not os.environ.get("NPU_PREFLIGHT_DEVICE") or os.environ["NPU_PREFLIGHT_DEVICE"] != os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        raise RuntimeError("Run with npu_env/run_npu.py; exactly one checked physical device is required")
    for name in ("MAX_JOBS", "TORCHINDUCTOR_COMPILE_THREADS"):
        if os.environ.get(name) != "4":
            raise RuntimeError(f"{name}=4 is required")
    os.environ["MOJO_ASCEND_ARCH"] = "a5"
    os.environ["MOJO_BACKEND"] = "ttx"
    os.environ["MOJO_RUN_MODE"] = "EAGER"
    os.environ["TORCHINDUCTOR_NPU_BACKEND"] = "default"
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "mojo_opset"))
    import torch
    import torch_npu
    import triton
    # Independent matrix cases must not consume each other's Dynamo specialization
    # budget. Within one case (including strategy switching), retain all guards.
    torch._dynamo.reset()
    from torch._dynamo.utils import counters
    counters.clear()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    assert torch.npu.device_count() == 1
    torch.npu.matmul.allow_hf32 = False
    props = triton.runtime.driver.active.utils.get_device_properties("npu")
    result["environment"] = {"device": torch.npu.get_device_name(0), "physical_device": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "properties": props, "versions": {n: md.version(n) for n in ("torch", "torch-npu", "triton", "triton-ascend")},
        "MAX_JOBS": "4", "TORCHINDUCTOR_COMPILE_THREADS": "4", "mojo_commit": "ca28549eb6621bb869cac5a60fbc90e7ccdfdbca"}
    def telemetry():
        command = ["npu-smi", "info", "-t", "common", "-i", os.environ["ASCEND_RT_VISIBLE_DEVICES"]]
        try:
            observation = subprocess.run(command,capture_output=True,text=True,timeout=20)
            return {"unix":time.time(),"exit_code":observation.returncode,"stdout":observation.stdout,
                    "stderr":observation.stderr}
        except (OSError,subprocess.TimeoutExpired) as exc:
            return {"unix":time.time(),"error":str(exc)}
    if args.action in ("bench","profile"):
        result["environment"]["telemetry_before"] = telemetry()
    cube_cores = int(props["num_aicore"])
    module = None
    if args.backend == "inductor":
        import torch_npu._inductor
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        kernel_options = getattr(args, "kernel_options", {})
        def attention(q, k, v, bm):
            return flex_attention(q, k, v, block_mask=bm, enable_gqa=True, kernel_options=kernel_options)
        attention = torch.compile(attention, backend="inductor", fullgraph=True, dynamic=False)
        builder = create_block_mask
        result["dispatch"] = "torch.compile(fullgraph=True, dynamic=False, backend=inductor), TORCHINDUCTOR_NPU_BACKEND=default; fixed shapes, runtime mask data"
        result["kernel_options"] = kernel_options
    else:
        from mojo_opset.experimental import MojoFlexAttentionFunction, mojo_flex_attention
        module = importlib.import_module("mojo_opset.backends.ttx.kernels.npu.a5.flex_attention")
        names = ("_may_need_q_task_schedule", "_build_dkdv_side_plan", "_build_q_side_plan", "_get_or_build_load_balance_plan")
        if not hasattr(module, "_study_original_functions"):
            module._study_original_functions = {name: getattr(module,name) for name in names}
        for name, fn in module._study_original_functions.items():
            setattr(module,name,fn)
        implementation = MojoFlexAttentionFunction.forward.__module__
        if implementation != "mojo_opset.backends.ttx.functions.flex_attention":
            raise RuntimeError(f"Refusing unexpected Mojo fallback: {implementation}")
        from mojo_opset.backends.ttx.functions import flex_attention as wrapper
        if wrapper.flex_attention_fwd.__module__ != module.__name__:
            raise RuntimeError(f"Refusing non-A5 kernel: {wrapper.flex_attention_fwd.__module__}")
        result["dispatch"] = {"wrapper": implementation, "kernel": str(module.__file__),
                              "kernel_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()}
        builder, attention = module.create_block_mask_patched, mojo_flex_attention
        if args.backend == "mojo-rr":
            # Only this process changes; branch source and public API are untouched.
            # Both gates bypass readback/packing, rather than building then discarding.
            module._may_need_q_task_schedule = lambda *a, **kw: False
            original = module._build_dkdv_side_plan
            def rr_dkdv(bm, Z, Hkv, num_kv_blocks, sparse_kv_multiple, num_core, device, build_dkdv):
                return original(bm, Z, Hkv, num_kv_blocks, sparse_kv_multiple, num_core, device, False)
            module._build_dkdv_side_plan = rr_dkdv

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    def random(shape):
        return torch.randn(shape, generator=generator).to(torch.bfloat16).to("npu")
    q = random((1, args.q_heads, args.length, 128)).requires_grad_()
    k = random((1, args.kv_heads, args.length, 128)).requires_grad_()
    v = random(k.shape).requires_grad_()
    grad = random(q.shape) / math.sqrt(128)
    # Metadata is generated on the host and staged outside the timed interval.
    data_pool = [metadata(torch, args.length, i, "npu") for i in range(3)]
    data = {key: value.clone() for key, value in data_pool[0].items()}
    stable_rule = mask_callback(args.mask, data)
    torch.npu.synchronize()

    def build(rule):
        return builder(rule, B=1, H=1, Q_LEN=args.length, KV_LEN=args.length, device="npu", BLOCK_SIZE=128)

    def run_attention(bm):
        q.grad = k.grad = v.grad = None
        out = attention(q, k, v, bm)
        out.backward(grad)
        return out

    def check(rule, out):
        reference_device = "cpu" if args.length <= 1024 else "npu"
        # Recreate the same captured data on reference device in caller via fields.
        rd = {key: value.detach().to(reference_device) for key, value in data.items()}
        ref_rule = mask_callback(current_strategy, rd, current_scalar)
        actual = [out, q.grad, k.grad, v.grad]
        refs = chunked_reference(torch, *(t.detach().to(reference_device) for t in (q, k, v, grad)), ref_rule)
        checks = {}
        for name, got, expected in zip(("output", "dq", "dk", "dv"), actual, refs):
            got, expected = got.detach().float().cpu(), expected.float().cpu()
            error = (got - expected).abs()
            checks[name] = {"max_abs": error.max().item(), "rms": error.square().mean().sqrt().item(),
                            "ref_rms": expected.square().mean().sqrt().item(),
                            "finite": bool(torch.isfinite(got).all()),
                            "close": bool(torch.allclose(got, expected, atol=5e-3, rtol=5e-3))}
        return checks

    def select(i):
        nonlocal data, current_strategy, current_scalar
        current_strategy, current_scalar = args.mask, None
        if args.mode == "inplace":
            data = update_metadata(data, data_pool[i % 3], True)
            return stable_rule
        if args.mode == "switch":
            current_strategy = (args.mask, "causal" if args.mask != "causal" else "window", args.mask)[i % 3]
        if args.mode == "scalar":
            current_scalar = (args.length // 4, args.length // 8, args.length // 4)[i % 3]
        data = data_pool[i % 3]
        return mask_callback(current_strategy, data, current_scalar)

    current_strategy, current_scalar = args.mask, None
    result["cold"] = {}
    torch.npu.synchronize()
    start = time.perf_counter()
    rule = select(0)
    bm = build(rule)
    torch.npu.synchronize()
    mask_end = time.perf_counter()
    out = attention(q, k, v, bm)
    torch.npu.synchronize()
    forward_end = time.perf_counter()
    out.backward(grad)
    torch.npu.synchronize()
    result["cold"] = {"mask_ms": (mask_end-start)*1000, "forward_ms": (forward_end-mask_end)*1000,
                      "backward_ms": (time.perf_counter()-forward_end)*1000,
                      "note": "first invocation includes compile/cache lookup; see trace and cache state"}
    result["correctness"] = [{"version": 0, "checks": check(rule, out)}]
    save(args.output, result)
    if not all(x["close"] and x["finite"] for x in result["correctness"][0]["checks"].values()):
        raise AssertionError("Reference correctness failed; timing is prohibited")

    # Inspect plans outside timing; estimates are work counts, never hardware times.
    def scheduling(bm):
        partial = bm.kv_num_blocks.reshape(-1).cpu().tolist()
        full = bm.full_kv_num_blocks.reshape(-1).cpu().tolist() if bm.full_kv_num_blocks is not None else [0]*len(partial)
        qw = [max(1, a+b) for a,b in zip(partial, full)]
        dpartial = bm.q_num_blocks.reshape(-1).cpu().tolist()
        dfull = bm.full_q_num_blocks.reshape(-1).cpu().tolist() if bm.full_q_num_blocks is not None else [0]*len(dpartial)
        dw = [a+b for a,b in zip(dpartial, dfull)]
        n = len(qw)
        baseline = [0.] * cube_cores
        for t in range(n * args.q_heads):
            baseline[t % min(cube_cores, n * args.q_heads)] += qw[t % n]
        output = {"kind": "modeled block visits, not measured physical core time", "cube_cores": cube_cores,
                  "q_partial": partial, "q_full": full, "dkdv_weights": dw,
                  "persistent_round_robin_q": load_summary(baseline)}
        if module is not None:
            plan = bm._load_balance_plan
            qloads = [0.] * cube_cores
            tasks = plan.q_task_ids.cpu().tolist() if plan.use_q_task_list else list(range(n * args.q_heads))
            for slot,t in enumerate(tasks):
                qloads[slot % min(cube_cores,len(tasks))] += qw[t % n]
            dloads = [0.] * cube_cores
            dbase = [0.] * cube_cores
            for t in range(len(dw) * args.kv_heads):
                dbase[t % min(cube_cores,len(dw)*args.kv_heads)] += dw[t % len(dw)]
            if plan.use_dkdv_task_list:
                tasks = plan.dkdv_work_items.cpu().tolist()
                offsets = plan.dkdv_task_offsets.cpu().tolist()
                for core in range(cube_cores):
                    dloads[core] = sum(dw[kv] for head,kv in tasks[offsets[core]:offsets[core+1]])
            else:
                dloads = dbase
            output.update(q_tasklist=plan.use_q_task_list, dkdv_tasklist=plan.use_dkdv_task_list,
                          actual_q_schedule=load_summary(qloads), actual_dkdv_schedule=load_summary(dloads),
                          persistent_round_robin_dkdv=load_summary(dbase))
        return output
    result["scheduling"] = scheduling(bm)
    result["compile_states"] = [{"phase": "initial", "state": compiler_state(torch)}]

    if args.action in ("validate", "compile"):
        for i in range(1, 6 if args.action == "compile" else 3):
            torch.npu.synchronize()
            start = time.perf_counter()
            rule = select(i)
            bm = build(rule)
            out = run_attention(bm)
            torch.npu.synchronize()
            elapsed = (time.perf_counter()-start)*1000
            checks = check(rule, out)
            result["correctness"].append({"version": i, "strategy": current_strategy, "checks": checks,
                                          "scheduling": scheduling(bm)})
            result["compile_states"].append({"phase": i, "elapsed_ms": elapsed, "state": compiler_state(torch)})
            save(args.output, result)
            if not all(x["close"] and x["finite"] for x in checks.values()):
                raise AssertionError(f"Dynamic mask correctness failed at version {i}")
    elif args.action in ("bench", "profile"):
        # Validate every input variant before timing; no stale-mask reuse is allowed.
        for i in (1,2):
            rule = select(i)
            bm = build(rule)
            out = run_attention(bm)
            checks = check(rule, out)
            result["correctness"].append({"version": i, "checks": checks, "scheduling": scheduling(bm)})
            if not all(x["close"] and x["finite"] for x in checks.values()):
                raise AssertionError(f"Dynamic correctness failed at version {i}")
    if args.action == "bench":
        rule = select(0)
        bm = build(rule)
        for i in range(args.warmup):
            rule = select(i)
            bm = build(rule)
            run_attention(bm)
        torch.npu.synchronize()
        samples = []
        torch.npu.reset_peak_memory_stats()
        for i in range(args.steps):
            # One input update + preparation followed by K full training calls.
            torch.npu.synchronize()
            start = time.perf_counter()
            rule = select(i)
            bm = build(rule)
            for _ in range(args.reuse):
                run_attention(bm)
            torch.npu.synchronize()
            samples.append((time.perf_counter()-start)*1000 / args.reuse)
        result["timing"] = {"e2e_ms_per_attention": summary(samples), "samples_ms": samples,
                            "peak_allocated_mb": torch.npu.max_memory_allocated()/2**20,
                            "includes": "metadata selection/update + fresh mask + scheduling + K forward/backward calls, divided by K"}
        # Separate synchronized decomposition; never sum it as a substitute for E2E.
        parts = {"mask_ms": [], "forward_ms": [], "backward_ms": []}
        schedule_samples = []
        if module is not None:
            original_get_plan = module._get_or_build_load_balance_plan
            def measured_plan(*a, **kw):
                torch.npu.synchronize()
                t = time.perf_counter()
                plan = original_get_plan(*a, **kw)
                torch.npu.synchronize()
                schedule_samples.append((time.perf_counter()-t)*1000)
                return plan
            module._get_or_build_load_balance_plan = measured_plan
        for i in range(min(args.steps, 10)):
            rule = select(i)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            bm = build(rule)
            torch.npu.synchronize()
            t1 = time.perf_counter()
            q.grad = k.grad = v.grad = None
            out = attention(q,k,v,bm)
            torch.npu.synchronize()
            t2 = time.perf_counter()
            out.backward(grad)
            torch.npu.synchronize()
            t3 = time.perf_counter()
            for name,val in zip(parts, ((t1-t0)*1000,(t2-t1)*1000,(t3-t2)*1000)):
                parts[name].append(val)
        result["timing"]["synchronized_components"] = {k: summary(v) for k,v in parts.items()}
        if module is not None:
            module._get_or_build_load_balance_plan = original_get_plan
            result["timing"]["schedule_diagnostic"] = {
                "forward_plan_ms": summary(schedule_samples[::2]),
                "backward_cached_plan_ms": summary(schedule_samples[1::2]),
                "note": "intrusive synchronized diagnostic; included in component forward/backward, not added to E2E"}
    elif args.action == "profile":
        if module is not None:
            def annotate(fn, label):
                def wrapped(*a, **kw):
                    with torch.profiler.record_function(label):
                        return fn(*a, **kw)
                return wrapped
            for name in ("_build_q_side_plan", "_build_dkdv_side_plan", "_get_or_build_load_balance_plan"):
                setattr(module, name, annotate(getattr(module, name), name))
        for _ in range(args.warmup):
            run_attention(bm)
        torch.npu.synchronize()
        profile_dir = args.output.parent / (args.output.stem + "_profile")
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            record_shapes=True,
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=getattr(torch_npu.profiler.AiCMetrics, getattr(args, "profile_metrics", "PipeUtilization"))),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir)),
        ) as prof:
            for i in range(3 * getattr(args, "profile_repeats", 1)):
                with torch.profiler.record_function("dynamic_mask_build"):
                    rule = select(i)
                    bm = build(rule)
                with torch.profiler.record_function("attention_training_step"):
                    run_attention(bm)
                torch.npu.synchronize()
                prof.step()
        result["profile_dir"] = str(profile_dir)
    if args.action in ("bench","profile"):
        result["environment"]["telemetry_after"] = telemetry()
    result["compile_states"].append({"phase": "final", "state": compiler_state(torch)})
    result["status"] = "passed"


if __name__ == "__main__":
    args = arguments()
    result = {"status": "running", "case": vars(args), "started_unix": time.time()}
    save(args.output, result)
    try:
        main(args, result)
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        result["finished_unix"] = time.time()
        save(args.output, result)
        error = result.get("error")
        print(json.dumps({"status": result["status"], "output": str(args.output),
                          "error": error[:400] if error else None}), flush=True)
    sys.exit(0 if result["status"] == "passed" else 1)
