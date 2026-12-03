"""Same-input A5 forward/backward case and independent analytic FP32 check."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import traceback

import torch
import torch_npu

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "mojo_opset"))
sys.path.insert(0, str(ROOT / "npu_env/flex_study"))
from masks import metadata, mask_callback, chunked_reference

base = importlib.import_module("mojo_opset.backends.ttx.kernels.npu.a5.flex_attention")


def rule_for(mask, length, window, device):
    if mask == "window_sink":
        def sink(b, h, q, k):
            return (q >= k) & ((q-k <= window) | (k < 4))
        return sink
    return mask_callback(mask, metadata(torch, length, 0, device), scalar_window=window)


class Case:
    def __init__(self, length, mask, window, seed=0):
        self.length, self.mask, self.window = length, mask, window
        hq, hkv = {1024: (12, 4), 4096: (16, 8)}[length]
        gen = torch.Generator().manual_seed(seed)
        def sample(heads):
            return torch.randn(1, heads, length, 128, generator=gen).bfloat16()
        self.cpu = [sample(heads) for heads in (hq, hkv, hkv)]
        self.grad = sample(hq) / 128**0.5
        self.inputs = [x.to("npu:0").requires_grad_() for x in self.cpu]
        self.dout = self.grad.to("npu:0")
        self.rule = rule_for(mask, length, window, "npu:0")

    def build(self):
        return base.create_block_mask_patched(self.rule, B=1, H=1, Q_LEN=self.length,
                                               KV_LEN=self.length, device="npu:0", BLOCK_SIZE=128)

    def reference(self):
        return chunked_reference(torch, *self.cpu, self.grad,
                                 rule_for(self.mask, self.length, self.window, "cpu"))

    def step(self, mod, bm):
        out, lse = mod.flex_attention_fwd_impl(*self.inputs, bm)
        grads = mod.flex_attention_bwd_impl(self.dout, *self.inputs, out, lse, bm)
        return (out, *grads)


def validate(case, mod):
    bm = case.build()
    truth = case.reference()
    first = [x.detach().cpu() for x in case.step(mod, bm)]
    again = [x.detach().cpu() for x in case.step(mod, bm)]
    stats = {}
    for name, x, y, repeat in zip(("out","dq","dk","dv"), first, truth, again):
        delta = (x.float() - y).abs()
        good = torch.isclose(x.float(), y, rtol=.005, atol=.005)
        stats[name] = dict(max_abs=float(delta.max()), violations=int((~good).sum()),
                           repeat_equal=torch.equal(x.view(torch.int16), repeat.view(torch.int16)))
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--mask", default="window_sink")
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--impl", choices=["base","onchip","device_plan"], default="onchip")
    p.add_argument("--output", type=Path, default=Path(os.environ["A5_CASE_DIR"])/"case.json")
    args = p.parse_args()
    card = os.environ["NPU_PREFLIGHT_DEVICE"]
    assert card == os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    torch.set_num_threads(4)
    result = dict(physical_card=card, length=args.length, mask=args.mask, window=args.window,
                  impl=args.impl, block=[128,128])
    try:
        mod = base if args.impl == "base" else importlib.import_module(args.impl)
        result["checks"] = validate(Case(args.length,args.mask,args.window), mod)
        result["passed"] = all(x["violations"] == 0 and x["repeat_equal"] for x in result["checks"].values())
    except Exception:
        result.update(passed=False, traceback=traceback.format_exc())
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2), flush=True)
    sys.exit(0 if result["passed"] else 1)
