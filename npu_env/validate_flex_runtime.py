"""Small dynamic-mask correctness probe, with no performance measurements."""
import importlib.metadata
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent / "flex_study"))
from masks import chunked_reference, mask_callback, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--q-heads", type=int, default=2)
    parser.add_argument("--kv-heads", type=int, default=1)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--mask", choices=("window", "text_image"), default="text_image")
    parser.add_argument("--mask-out", choices=("default", "on", "off"), default="default")
    parser.add_argument("--kernel-options", type=json.loads, default={})
    args = parser.parse_args()
    if args.length <= 0 or args.length % 128 or args.q_heads % args.kv_heads:
        parser.error("length must be divisible by 128; q-heads must be divisible by kv-heads")
    if not isinstance(args.kernel_options, dict):
        parser.error("kernel-options must be a JSON object")
    output = args.output
    result = {
        "status": "started",
        "physical_device": os.environ.get("NPU_PREFLIGHT_DEVICE"),
        "cann_path": os.path.realpath("/usr/local/Ascend/cann"),
        "mask": args.mask,
        "shape": {"batch": 1, "q_heads": args.q_heads, "kv_heads": args.kv_heads,
                  "length": args.length, "head_dim": args.head_dim},
        "seed": args.seed,
        "kernel_options": args.kernel_options,
        "mask_out_requested": args.mask_out,
        "reference_device": "cpu",
        "atol": 5e-3,
        "rtol": 5e-3,
        "variants": [],
        "performance_measured": False,
    }
    def checkpoint(phase):
        result["phase"] = phase
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print("PHASE", phase, flush=True)
    try:
        assert result["physical_device"] is not None, "Use npu_env/run_npu.py"
        assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == result["physical_device"]
        assert result["cann_path"] == "/usr/local/Ascend/cann-9.1.0"
        assert os.environ["MAX_JOBS"] == os.environ["TORCHINDUCTOR_COMPILE_THREADS"] == "4"
        import torch
        import torch_npu
        import torch_npu._inductor
        from torch_npu._inductor import config as npu_config
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        if args.mask_out != "default":
            npu_config.flex_attention.flexattention_mask_out = args.mask_out == "on"
        result["mask_out_configured"] = bool(npu_config.flex_attention.flexattention_mask_out)
        source = Path(torch_npu.__file__).resolve().parent / "_inductor/kernel/flex_attention.py"
        result["lowering_source"] = {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}

        result["versions"] = {
            name: importlib.metadata.version(name)
            for name in ("torch", "torch-npu", "triton", "triton-ascend")
        }
        torch.set_num_threads(4)
        torch.npu.set_device(0)
        assert torch.npu.device_count() == 1
        torch.npu.matmul.allow_hf32 = False
        generator = torch.Generator().manual_seed(args.seed)
        q, k, v = [
            torch.randn(shape, generator=generator).to(torch.bfloat16).npu().requires_grad_()
            for shape in ((1, args.q_heads, args.length, args.head_dim),
                          (1, args.kv_heads, args.length, args.head_dim),
                          (1, args.kv_heads, args.length, args.head_dim))
        ]
        grad = torch.randn(q.shape, generator=generator).to(torch.bfloat16).npu() / args.head_dim**0.5

        def attention(q, k, v, block_mask):
            return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True,
                                  kernel_options=args.kernel_options)

        compiled = torch.compile(attention, backend="inductor", fullgraph=True, dynamic=False)
        for version in range(3):
            checkpoint(f"mask_{version}")
            host_data = metadata(torch, args.length, version, "cpu")
            device_data = {key: value.npu() for key, value in host_data.items()}
            rule = mask_callback(args.mask, device_data)
            block_mask = create_block_mask(rule, B=1, H=1, Q_LEN=args.length, KV_LEN=args.length,
                                           device="npu", BLOCK_SIZE=128)
            q.grad = k.grad = v.grad = None
            checkpoint(f"forward_{version}")
            actual = compiled(q, k, v, block_mask)
            checkpoint(f"backward_{version}")
            actual.backward(grad)
            torch.npu.synchronize()
            checkpoint(f"reference_{version}")
            expected = chunked_reference(
                torch, *(x.detach().cpu() for x in (q, k, v, grad)),
                mask_callback(args.mask, host_data),
            )
            checks = {}
            for name, got, reference in zip(("output", "dq", "dk", "dv"),
                                             (actual, q.grad, k.grad, v.grad), expected):
                got = got.detach().float().cpu()
                torch.testing.assert_close(got, reference, atol=result["atol"], rtol=result["rtol"])
                checks[name] = {"status": "passed", "max_absolute_error": (got-reference).abs().max().item()}
            result["variants"].append({"version": version, "checks": checks})
            checkpoint(f"validated_{version}")
        result["status"] = "passed"
    except Exception:
        result["status"] = "failed"
        result["traceback"] = traceback.format_exc()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
