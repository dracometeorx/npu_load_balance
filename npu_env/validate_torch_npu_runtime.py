"""Validate an isolated Torch-NPU environment through the guarded launcher."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    output = Path(sys.argv[1])
    result = {
        "status": "started",
        "physical_device": os.environ.get("NPU_PREFLIGHT_DEVICE"),
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "cann_path": os.path.realpath("/usr/local/Ascend/cann"),
        "python": sys.version,
        "packages": {},
        "checks": {},
    }
    try:
        assert result["physical_device"] is not None, "Use npu_env/run_npu.py"
        assert result["visible_devices"] == result["physical_device"]
        assert result["cann_path"] == "/usr/local/Ascend/cann-9.1.0"
        assert os.environ["MAX_JOBS"] == "4"
        for package in ("torch", "torch-npu", "triton-ascend"):
            try:
                result["packages"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                result["packages"][package] = None
        import torch
        import torch_npu

        result["checks"]["import"] = "passed"
        result["torch_file"] = torch.__file__
        result["torch_npu_file"] = torch_npu.__file__
        torch.npu.set_device(0)
        torch.npu.matmul.allow_hf32 = False
        result["visible_device_count"] = torch.npu.device_count()
        assert result["visible_device_count"] == 1
        result["device_name"] = torch.npu.get_device_name(0)
        x = torch.arange(256, dtype=torch.float32)
        torch.testing.assert_close((x.npu() + 1).cpu(), x + 1)
        result["checks"]["add"] = "passed"

        torch.manual_seed(17)
        a = torch.randn(128, 64, requires_grad=True)
        b = torch.randn(64, 32, requires_grad=True)
        an = a.detach().npu().requires_grad_(True)
        bn = b.detach().npu().requires_grad_(True)
        expected = a @ b
        actual = an @ bn
        expected.square().mean().backward()
        actual.square().mean().backward()
        torch.npu.synchronize()
        for name, got, reference in (
            ("matmul", actual, expected),
            ("matmul_grad_a", an.grad, a.grad),
            ("matmul_grad_b", bn.grad, b.grad),
        ):
            got = got.detach().cpu()
            torch.testing.assert_close(got, reference.detach(), rtol=1e-3, atol=1e-3)
            result["checks"][name] = {
                "status": "passed",
                "max_absolute_error": (got - reference.detach()).abs().max().item(),
            }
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
