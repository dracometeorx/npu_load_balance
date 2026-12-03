"""Fast CPU-only unit tests for M1.1 mask LRU cache, AST guard, and reference math."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_m11


def _install_minimal_stubs_if_needed():
    """Install tiny torch/triton/mojo stubs ONLY when torch is absent locally."""
    try:
        import torch  # noqa: F401
        return False
    except ImportError:
        pass

    class FakeDevice:
        def __init__(self, spec):
            if isinstance(spec, FakeDevice):
                self.type, self.index = spec.type, spec.index
            elif ":" in str(spec):
                t, idx = str(spec).split(":", 1)
                self.type, self.index = t, int(idx)
            else:
                self.type, self.index = str(spec), None

        def __str__(self):
            return f"{self.type}:{self.index}" if self.index is not None else self.type

    class FakeBoolTensor:
        def __init__(self, rows, cols, data=None, device="cpu"):
            self.shape = (rows, cols)
            self.device = device
            if data is None:
                self.data = [[False] * cols for _ in range(rows)]
            else:
                self.data = data

        def tril(self):
            r, c = self.shape
            return FakeBoolTensor(
                r, c, [[self.data[i][j] and (j <= i) for j in range(c)] for i in range(r)], self.device
            )

        def triu(self, diagonal=0):
            r, c = self.shape
            return FakeBoolTensor(
                r, c, [[self.data[i][j] and (j - i >= diagonal) for j in range(c)] for i in range(r)], self.device
            )

        def __and__(self, other):
            r, c = self.shape
            return FakeBoolTensor(
                r, c, [[self.data[i][j] and other.data[i][j] for j in range(c)] for i in range(r)], self.device
            )

        def __or__(self, other):
            r, c = self.shape
            return FakeBoolTensor(
                r, c, [[self.data[i][j] or other.data[i][j] for j in range(c)] for i in range(r)], self.device
            )

        def __setitem__(self, key, val):
            rs, cs = key
            r_idx = range(*rs.indices(self.shape[0])) if isinstance(rs, slice) else [rs]
            c_idx = range(*cs.indices(self.shape[1])) if isinstance(cs, slice) else [cs]
            if isinstance(val, bool):
                for i in r_idx:
                    for j in c_idx:
                        self.data[i][j] = val
            else:
                for ii, i in enumerate(r_idx):
                    for jj, j in enumerate(c_idx):
                        self.data[i][j] = val.data[ii][jj]

        def to(self, device=None):
            return FakeBoolTensor(self.shape[0], self.shape[1], self.data, device=str(device))

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = FakeBoolTensor
    torch_mod.bool = bool
    torch_mod.device = FakeDevice
    torch_mod.ones = lambda r, c, dtype=bool: FakeBoolTensor(r, c, [[True] * c for _ in range(r)])
    torch_mod.zeros = lambda r, c, dtype=bool: FakeBoolTensor(r, c, [[False] * c for _ in range(r)])
    torch_mod.npu = types.SimpleNamespace(current_device=lambda: 0)
    sys.modules["torch"] = torch_mod

    triton_mod = types.ModuleType("triton")
    triton_mod.jit = lambda fn: fn
    triton_mod.autotune = lambda **_kw: (lambda fn: fn)
    triton_mod.Config = lambda *a, **kw: (a, kw)
    tl_mod = types.ModuleType("triton.language")
    tl_mod.constexpr = int
    triton_mod.language = tl_mod
    sys.modules["triton"] = triton_mod
    sys.modules["triton.language"] = tl_mod

    for pkg in (
        "mojo_opset",
        "mojo_opset.backends",
        "mojo_opset.backends.ttx",
        "mojo_opset.backends.ttx.kernels",
        "mojo_opset.backends.ttx.kernels.npu",
        "mojo_opset.backends.ttx.kernels.npu.utils",
    ):
        m = types.ModuleType(pkg)
        if pkg.endswith(".utils"):
            m.get_num_cores = lambda op_type="cube": 28 if op_type == "cube" else 56
            m.is_910 = lambda: False
        sys.modules[pkg] = m
    return True


def test_lru_mask_cache():
    used_stubs = _install_minimal_stubs_if_needed()
    swa_m11 = importlib.import_module("swa_m11")
    swa_m11.clear_mask_cache()

    dev = "cpu" if not used_stubs else "npu"
    windows = [(0, 256), (0, 204), (0, 170), (4, 256), (4, 204), (4, 170), (0, 1024), (4, 1024)]

    # Cold pass: 8 misses
    masks = {}
    for gw, lw in windows:
        masks[(gw, lw)] = swa_m11.get_mask_causal_with_window(128, 128, lw, gw, device=dev)
    st = swa_m11.get_mask_cache_stats()
    assert st["misses"] == 8 and st["hits"] == 0 and st["size"] == 8, st

    # None vs 0 normalization must hit existing (0, 256) slot
    m_none = swa_m11.get_mask_causal_with_window(128, 128, 256, None, device=dev)
    assert m_none is masks[(0, 256)]

    # Multi-window sweep: 100% hit rate across 3 full rounds
    hits_before = swa_m11.get_mask_cache_stats()["hits"]
    misses_before = swa_m11.get_mask_cache_stats()["misses"]
    for _ in range(3):
        for gw, lw in windows:
            m = swa_m11.get_mask_causal_with_window(128, 128, lw, gw, device=dev)
            assert m is masks[(gw, lw)]
    st_after = swa_m11.get_mask_cache_stats()
    assert st_after["misses"] == misses_before, f"Unexpected cache miss during sweep: {st_after}"
    assert st_after["hits"] - hits_before == 3 * len(windows)

    # Device key separation: "cpu" vs "npu:0" (or "cpu" vs "cpu:0")
    if used_stubs:
        m_cpu = swa_m11.get_mask_causal_with_window(128, 128, 256, 0, device="cpu")
        assert m_cpu is not masks[(0, 256)]
        m_npu0 = swa_m11.get_mask_causal_with_window(128, 128, 256, None, device="npu:0")
        assert m_npu0 is masks[(0, 256)]  # "npu" normalized to "npu:0"

    # Eviction capacity check (max_size = 32)
    swa_m11.clear_mask_cache()
    for lw in range(1, 40):
        swa_m11.get_mask_causal_with_window(64, 64, lw, 0, device=dev)
    st_evict = swa_m11.get_mask_cache_stats()
    assert st_evict["size"] == swa_m11._MASK_CACHE_MAX_SIZE == 32, st_evict
    # Key lw=39 is hot; lw=1 was evicted
    misses_pre = st_evict["misses"]
    swa_m11.get_mask_causal_with_window(64, 64, 39, 0, device=dev)
    assert swa_m11.get_mask_cache_stats()["misses"] == misses_pre
    swa_m11.get_mask_causal_with_window(64, 64, 1, 0, device=dev)
    assert swa_m11.get_mask_cache_stats()["misses"] == misses_pre + 1


def test_g0_balance_ratio_ast():
    src = (HERE / "swa_m11.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    # Ensure no @triton.jit function has chained >2 boolean operators (unsupported in Triton 3.2)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any("jit" in ast.dump(d) for d in node.decorator_list):
            for sub in ast.walk(node):
                if isinstance(sub, ast.BoolOp):
                    assert len(sub.values) <= 2, f"Chained BoolOp in {node.name} line {sub.lineno}"
    dkdv_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_swa_bwd_dkdv_kernel")
    dkdv_src = ast.get_source_segment(src, dkdv_fn)
    assert "if GLOBAL_WINDOW is not None and LOCAL_WINDOW is not None:" in dkdv_src
    assert "if GLOBAL_WINDOW > 0:" in dkdv_src


def main() -> int:
    assert bench_m11.run_unit_mode() == 0
    test_lru_mask_cache()
    test_g0_balance_ratio_ast()
    cases_short = bench_m11.build_cases("short")
    cases_long = bench_m11.build_cases("long")
    assert len(cases_short) == 10 and len(cases_long) == 6
    assert len(bench_m11.build_cases("all")) == 16
    print("All M1.1 CPU unit tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
