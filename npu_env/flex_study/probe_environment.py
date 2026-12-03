"""Small guarded environment/dispatch probe; does not run attention kernels."""
import importlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
import traceback

assert os.environ.get("NPU_PREFLIGHT_DEVICE") == os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
assert os.environ["MAX_JOBS"] == "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "mojo_opset"))
import torch
import torch_npu
import triton

torch.npu.set_device(0)
print(json.dumps({
    "versions": {n: md.version(n) for n in ("torch", "torch-npu", "triton", "triton-ascend")},
    "device": torch.npu.get_device_name(0),
    "visible_devices": torch.npu.device_count(),
    "properties": triton.runtime.driver.active.utils.get_device_properties("npu"),
}, default=str, indent=2), flush=True)
for name in ("torch_npu._inductor", "mojo_opset", "mojo_opset.backends.ttx.kernels.npu.a5.flex_attention"):
    try:
        m = importlib.import_module(name)
        print("IMPORT", name, getattr(m, "__file__", None), flush=True)
    except Exception:
        traceback.print_exc()
        raise
from mojo_opset.experimental import MojoFlexAttentionFunction
print("DISPATCH", MojoFlexAttentionFunction.forward.__module__, flush=True)
assert MojoFlexAttentionFunction.forward.__module__ == "mojo_opset.backends.ttx.functions.flex_attention"
