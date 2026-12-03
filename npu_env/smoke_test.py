"""Run only through run_npu.py: small Torch and compiled Triton correctness checks."""
import json
import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def add_kernel(x, y, out, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + offsets, tl.load(x + offsets, offsets < N, 0)
             + tl.load(y + offsets, offsets < N, 0), offsets < N)


def main():
    torch.npu.set_device(0)
    x = torch.arange(4096, dtype=torch.float32, device="npu")
    y = torch.ones_like(x)
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(x.numel(), 256),)](x, y, out, x.numel(), 256)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.arange(4096, dtype=torch.float32) + 1)
    a = torch.randn(64, 64)
    b = torch.randn(64, 64)
    torch.testing.assert_close((a.npu() @ b.npu()).cpu(), a @ b, rtol=1e-3, atol=1e-3)
    print(json.dumps({"device": torch.npu.get_device_name(0), "torch": torch.__version__,
                      "torch_npu": torch_npu.__version__, "triton": triton.__version__,
                      "torch_matmul": "PASS", "triton_add": "PASS"}, indent=2))


if __name__ == "__main__":
    main()
