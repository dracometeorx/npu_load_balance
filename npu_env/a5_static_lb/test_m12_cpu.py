"""Fast CPU-only unit tests for M1.2 GQA+Causal kernels and bench harness."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_m12
import test_m11_cpu


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _decode_split_q_py(item_idx: int, n_q: int, n_kv: int, n_split: int, s_split: int):
    max_sw = _cdiv(n_q, s_split)
    n_uh = max(0, min(n_kv - n_split, n_q - max_sw + 1 - n_split))
    n_sp = n_split * s_split
    if item_idx < n_uh:
        c = n_split + item_idx
        return c, 0, 0, c, n_q
    if item_idx < n_uh + n_sp:
        sp = item_idx - n_uh
        c = sp // s_split
        s = sp % s_split
        w_col = n_q - c
        base, rem = divmod(w_col, s_split)
        qb = c + s * base + min(s, rem)
        qe = c + (s + 1) * base + min(s + 1, rem)
        return c, 1, c * s_split + s, qb, qe
    c = n_split + n_uh + (item_idx - n_uh - n_sp)
    assert c < n_kv, f"item_idx={item_idx} out of range for n_q={n_q}, n_kv={n_kv}"
    return c, 0, 0, c, n_q


def test_ast_and_imports():
    src = (HERE / "swa_m12_causal.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    jit_fns = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and any("jit" in ast.dump(d) for d in n.decorator_list)
    ]
    assert len(jit_fns) >= 10
    for fn in jit_fns:
        def _check_ctrl(node, in_ctrl=False):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.If, ast.For, ast.While)):
                    _check_ctrl(ch, True)
                elif isinstance(ch, (ast.Return, ast.Continue, ast.Break)) and (
                    in_ctrl or not isinstance(ch, ast.Return)
                ):
                    raise AssertionError(f"Unsupported {type(ch).__name__} inside control flow in {fn.name}:{ch.lineno}")
                else:
                    _check_ctrl(ch, in_ctrl)

        _check_ctrl(fn, False)
        for sub in ast.walk(fn):
            if isinstance(sub, ast.BoolOp):
                assert len(sub.values) <= 2, f"Chained BoolOp in {fn.name} line {sub.lineno}"

    used_stubs = test_m11_cpu._install_minimal_stubs_if_needed()
    if used_stubs:
        class StrictConfig:
            def __init__(self, kwargs, num_warps=4, num_stages=2, num_ctas=1, maxnreg=None, pre_hook=None):
                self.kwargs = dict(kwargs)
                self.num_warps = num_warps
                self.num_stages = num_stages
                self.num_ctas = num_ctas
                self.maxnreg = maxnreg
                self.pre_hook = pre_hook
        sys.modules["triton"].Config = StrictConfig

    # Also verify AST triton.Config keyword safety regardless of stub/real triton
    allowed_cfg_kw = {"kwargs", "num_warps", "num_stages", "num_ctas", "maxnreg", "pre_hook"}
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "Config":
            for kw in sub.keywords:
                assert kw.arg in allowed_cfg_kw, f"Invalid triton.Config kwarg {kw.arg!r} at line {sub.lineno}"

    # Verify autotuned kernel tail placement & exact positional arg binding at every kernel[grid](...) call
    autotune_param_pool = {"BLOCK_M", "BLOCK_N", "BLOCK_SIZE"}
    kernel_params = {}
    kernel_auto_tail = {}
    for fn in jit_fns:
        params = [a.arg for a in fn.args.args]
        is_auto = any("autotune" in ast.dump(d) for d in fn.decorator_list)
        auto_params = [p for p in params if p in autotune_param_pool] if is_auto else []
        if is_auto:
            assert auto_params and params[-len(auto_params):] == auto_params, (
                f"Autotune params {auto_params} must be at tail of {fn.name}: {params}"
            )
        kernel_params[fn.name] = params
        kernel_auto_tail[fn.name] = len(auto_params)

    checked_launches = 0
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Subscript) and isinstance(sub.func.value, ast.Name):
            kname = sub.func.value.id
            if kname in kernel_params:
                expected_pos = len(kernel_params[kname]) - kernel_auto_tail[kname]
                assert len(sub.args) == expected_pos, (
                    f"{kname} call at line {sub.lineno} passes {len(sub.args)} positional args, expected {expected_pos}"
                )
                checked_launches += 1
    assert checked_launches >= 8, f"Expected >= 8 kernel launches, checked {checked_launches}"

    assert "q_pos_offs >=" not in src, "Banned 2D int32 coordinate mask broadcast found in swa_m12_causal.py"
    assert "get_causal_tril_band" in src

    mod = importlib.import_module("swa_m12_causal")
    assert hasattr(mod, "swa_m12_causal_fwd_impl")
    assert hasattr(mod, "swa_m12_causal_bwd_impl")
    assert hasattr(mod, "swa_fwd_impl")
    assert hasattr(mod, "swa_bwd_impl")
    fwd_cfgs = mod._get_fwd_autotune_configs()
    assert len(fwd_cfgs) == 1
    assert fwd_cfgs[0].kwargs["multibuffer"] is False
    assert fwd_cfgs[0].kwargs["BLOCK_M"] == 128 and fwd_cfgs[0].kwargs["BLOCK_N"] == 128
    assert "unit_flag" not in fwd_cfgs[0].kwargs
    assert "limit_auto_multi_buffer_of_local_buffer" not in fwd_cfgs[0].kwargs
    assert "enable_hivm_auto_cv_balance" not in fwd_cfgs[0].kwargs
    bwd_cfgs = mod._get_bwd_autotune_configs()
    assert len(bwd_cfgs) == 2
    assert {c.kwargs["multibuffer"] for c in bwd_cfgs} == {True, False}
    assert all(c.kwargs["BLOCK_M"] == 128 and c.kwargs["BLOCK_N"] == 128 for c in bwd_cfgs)
    import inspect
    assert inspect.signature(mod.swa_m12_causal_fwd_impl).parameters["use_tile_mix_hint"].default is False
    assert inspect.signature(mod.swa_m12_causal_fwd_impl).parameters["use_full_split"].default is None
    assert inspect.signature(mod.swa_m12_causal_bwd_impl).parameters["use_tile_mix_hint"].default is False


def test_dual_die_zigzag_and_affinity():
    n_programs = 28
    die_cores = 14
    bm = bn = 128

    # Test both bsz=1 target shapes and bsz=2 varlen packed batches, plus GQA_INTERLEAVE=True/False
    configs = [
        ([(1024, 1024)], 12, 4, False, True),
        ([(1024, 1024)], 12, 4, False, False),
        ([(4096, 4096)], 16, 8, False, False),
        ([(4096, 4096)], 16, 8, True, False),
        ([(16384, 16384)], 16, 8, False, False),
        ([(52000, 52000)], 16, 8, False, False),
        ([(512, 512), (1024, 1024)], 16, 8, False, True),
        ([(768, 1024), (2048, 2048)], 16, 8, True, False),
    ]

    for seqs, hq_num, hkv_num, gqa_interleave, split_q in configs:
        h_die = hkv_num // 2
        hq_group = hq_num // 2
        gqa_group = hq_num // hkv_num

        # 1) Fwd / dQ coordinate bijection + die affinity + descending q_row balance
        seen_q = set()
        expected_q = set()
        q_core_loads = [0] * n_programs
        for b_id, (q_len, _) in enumerate(seqs):
            nq = _cdiv(q_len, bm)
            for q_row in range(nq):
                for hq in range(hq_num):
                    expected_q.add((b_id, hq, q_row))

        for pid in range(n_programs):
            die_id = pid // die_cores
            core_local = pid % die_cores
            cursor = 0
            for b_id, (q_len, _) in enumerate(seqs):
                nq = _cdiv(q_len, bm)
                tasks_per_die = nq * hq_group
                w_start = cursor // die_cores
                w_end = _cdiv(cursor + tasks_per_die, die_cores)
                for w in range(w_start, w_end):
                    slot = core_local if (w % 2 == 0) else (die_cores - 1 - core_local)
                    local_id = w * die_cores + slot - cursor
                    if 0 <= local_id < tasks_per_die:
                        q_row = nq - 1 - (local_id // hq_group)
                        hq_loc = local_id % hq_group
                        if gqa_interleave:
                            hkv_loc = hq_loc % h_die
                            g_rpt = hq_loc // h_die
                            hkv = die_id * h_die + hkv_loc
                            hq = hkv + g_rpt * hkv_num
                        else:
                            hq = die_id * hq_group + hq_loc
                            hkv = hq // gqa_group
                        # Verify die affinity: hkv strictly on die_id
                        assert die_id * h_die <= hkv < (die_id + 1) * h_die
                        key = (b_id, hq, q_row)
                        assert key not in seen_q, f"Duplicate Fwd/dQ task {key}"
                        seen_q.add(key)
                        q_core_loads[pid] += q_row + 1
                cursor += tasks_per_die
        assert seen_q == expected_q
        if len(seqs) == 1:
            L = seqs[0][0]
            q_mean = sum(q_core_loads) / n_programs
            q_max_over_mean = max(q_core_loads) / q_mean
            if L == 1024:
                assert q_max_over_mean <= 1.04, f"L=1024 Fwd/dQ desc max/mean={q_max_over_mean}"
            elif L >= 4096:
                assert q_max_over_mean <= 1.005, f"L={L} Fwd/dQ desc max/mean={q_max_over_mean}"

        # 2) dK/dV coordinate bijection + die affinity + Split-Q partition + balance
        seen_kv = set()
        core_loads = [0] * n_programs
        split_slices_by_col = {}
        for pid in range(n_programs):
            die_id = pid // die_cores
            core_local = pid % die_cores
            cursor = 0
            for b_id, (q_len, kv_len) in enumerate(seqs):
                nq = _cdiv(q_len, bm)
                nk = _cdiv(kv_len, bn)
                kv_comp = kv_len - q_len
                use_sq = split_q and (kv_comp == 0) and (nk * h_die < 2 * die_cores) and (nq > 5)
                n_split = min(min(nk, 8), max(nq - 5, 0)) if use_sq else 0
                s_split = 3 if nq > 10 else 2
                items_per_head = (n_split * s_split + (nk - n_split)) if n_split > 0 else nk
                tasks_per_die = items_per_head * h_die
                w_start = cursor // die_cores
                w_end = _cdiv(cursor + tasks_per_die, die_cores)
                for w in range(w_start, w_end):
                    slot = core_local if (w % 2 == 0) else (die_cores - 1 - core_local)
                    local_id = w * die_cores + slot - cursor
                    if 0 <= local_id < tasks_per_die:
                        item_idx = local_id // h_die
                        hkv = die_id * h_die + (local_id % h_die)
                        assert die_id * h_die <= hkv < (die_id + 1) * h_die
                        if n_split > 0:
                            kv_col, out_mode, out_slot, qb, qe = _decode_split_q_py(item_idx, nq, nk, n_split, s_split)
                        else:
                            kv_col, out_mode, out_slot = item_idx, 0, 0
                            qb = max(kv_col * bn - kv_comp, 0) // bm
                            qe = nq
                        key = (b_id, hkv, kv_col, out_mode, out_slot)
                        assert key not in seen_kv, f"Duplicate dK/dV task {key}"
                        seen_kv.add(key)
                        split_slices_by_col.setdefault((b_id, hkv, kv_col), []).append((qb, qe, out_mode, out_slot))
                        core_loads[pid] += max(0, qe - qb)
                cursor += tasks_per_die

        # Verify every (b_id, hkv, kv_col) partitions [q_act_beg, NQ) cleanly
        for b_id, (q_len, kv_len) in enumerate(seqs):
            nq = _cdiv(q_len, bm)
            nk = _cdiv(kv_len, bn)
            kv_comp = kv_len - q_len
            for hkv in range(hkv_num):
                for kv_col in range(nk):
                    expected_beg = max(kv_col * bn - kv_comp, 0) // bm
                    spans = sorted(split_slices_by_col[(b_id, hkv, kv_col)])
                    cur = expected_beg
                    for qb, qe, om, os_id in spans:
                        assert qb == cur and qe > qb, f"Bad split span {spans} at {(b_id, hkv, kv_col)}"
                        cur = qe
                    assert cur == nq

        # Verify load balance on bsz=1 targets
        if len(seqs) == 1:
            L = seqs[0][0]
            mean_load = sum(core_loads) / n_programs
            max_over_mean = max(core_loads) / mean_load
            active = sum(1 for x in core_loads if x > 0)
            assert active == 28
            if L >= 4096:
                assert max_over_mean <= 1.02, f"L={L} max/mean={max_over_mean}"
            elif L == 1024 and split_q:
                assert max_over_mean <= 1.18, f"L=1024 split_q max/mean={max_over_mean}"


def test_full_partial_tile_coverage():
    bm = bn = 128
    for L, kv_comp in ((1024, 0), (4096, 0), (16384, 0), (52000, 0), (1024, 256), (1000, 37)):
        q_len = L
        kv_len = L + kv_comp
        nq = _cdiv(q_len, bm)
        nk = _cdiv(kv_len, bn)

        # 1) Fwd / dQ coverage
        for q_row in range(nq):
            q0 = q_row * bm
            qlen = min(bm, q_len - q0)
            q_pos = q0 + kv_comp
            total_b = _cdiv(q_pos + qlen, bn)
            f_beg = 0
            f_end = min(max(0, min((q_pos + 1) // bn, kv_len // bn)), total_b)
            p_beg = f_end
            p_end = total_b
            assert f_beg == 0 and f_end <= p_beg and p_end == total_b

            # Check every full tile is 100% causal and non-OOB on K/V
            for kv_col in range(f_beg, f_end):
                k0 = kv_col * bn
                k1 = k0 + bn
                assert k1 <= kv_len
                assert (q_pos) >= (k1 - 1), f"Non-causal tile in full: q_pos={q_pos}, k1={k1}"

            # Check tiles >= total_b have zero causal pairs
            for kv_col in range(total_b, nk):
                k0 = kv_col * bn
                assert (q_pos + qlen - 1) < k0

        # 2) dK / dV coverage (including 52000 % 128 = 32 OOB tail guard)
        seen_pairs = set()
        for kv_col in range(nk):
            k0 = kv_col * bn
            k1 = min(k0 + bn, kv_len)
            klen = k1 - k0
            q_act_beg = max(k0 - kv_comp, 0) // bm
            q_act_end = nq

            full_q_floor = k1 - 1 - kv_comp
            f_beg_full = max(q_act_beg, _cdiv(max(full_q_floor, 0), bm))
            f_end_full = max(f_beg_full, min(q_act_end, q_len // bm))
            f_beg = f_beg_full if klen == bn else q_act_beg
            f_end = f_end_full if klen == bn else q_act_beg

            p_top_beg, p_top_end = q_act_beg, min(f_beg, q_act_end)
            p_bot_beg, p_bot_end = max(f_end, q_act_beg), q_act_end

            # Partition check
            tiles_top = list(range(p_top_beg, p_top_end))
            tiles_full = list(range(f_beg, f_end))
            tiles_bot = list(range(p_bot_beg, p_bot_end))
            assert tiles_top + tiles_full + tiles_bot == list(range(q_act_beg, q_act_end))

            # Full tile OOB & causal invariant
            for q_row in tiles_full:
                q0 = q_row * bm
                q1 = q0 + bm
                assert q1 <= q_len, f"OOB Q tail leaked into full: q1={q1} > q_len={q_len}"
                assert k1 <= kv_len, f"OOB KV tail leaked into full: k1={k1} > kv_len={kv_len}"
                assert (q0 + kv_comp) >= (k1 - 1)

            for q_row in tiles_top + tiles_full + tiles_bot:
                seen_pairs.add((q_row, kv_col))

        # Check every active causal tile (q_row, kv_col) is in seen_pairs
        for q_row in range(nq):
            q0 = q_row * bm
            q1 = min(q0 + bm, q_len)
            for kv_col in range(nk):
                k0 = kv_col * bn
                if (q1 - 1 + kv_comp) >= k0:
                    assert (q_row, kv_col) in seen_pairs, f"Missed active tile {(q_row, kv_col)} at L={L}"

    # Explicit 52000 tail check: kv_col=406 and q_row=406 never full
    assert 52000 % 128 == 32


def test_split_q_all_small_nq():
    for nq in range(6, 15):
        n_split = min(min(nq, 8), max(nq - 5, 0))
        s_split = 3 if nq > 10 else 2
        total_items = n_split * s_split + (nq - n_split)
        seen = []
        by_col = {}
        for idx in range(total_items):
            col, om, os_id, qb, qe = _decode_split_q_py(idx, nq, nq, n_split, s_split)
            seen.append((col, qb, qe, om, os_id))
            if om == 1:
                assert 0 <= col < n_split
                assert os_id // s_split == col
            else:
                assert n_split <= col < nq and os_id == 0
            by_col.setdefault(col, []).append((qb, qe, om, os_id))
        for c in range(nq):
            spans = sorted(by_col[c])
            cur = c
            for qb, qe, _, _ in spans:
                assert qb == cur and qe > qb
                cur = qe
            assert cur == nq
        if nq in (6, 7, 8):
            weights = [qe - qb for _, qb, qe, _, _ in seen]
            assert weights == sorted(weights, reverse=True)


def test_causal_tril_band_mask_out_equiv():
    bm = bn = 128
    # Build (3*BM, BN) table in pure Python identically to get_causal_tril_band
    band = [[((r - bm) >= c) for c in range(bn)] for r in range(3 * bm)]

    def load_band(q_pos: int, k0: int):
        d = max(min(q_pos - k0, bm), -bm)
        r0 = bm + d
        return [band[r0 + m] for m in range(bm)]

    for L in (1000, 1024, 4096, 16384, 52000):
        for kv_comp in (0, 37, 256):
            q_len, kv_len = L, L + kv_comp
            nq = _cdiv(q_len, bm)
            nk = _cdiv(kv_len, bn)
            sample_q = sorted({0, 1, nq - 2, nq - 1} & set(range(nq)))
            for q_row in sample_q:
                q0 = q_row * bm
                q_pos = q0 + kv_comp
                # Include diag, below-diag, beyond-diag, and last KV block
                diag_k = max(0, q_pos // bn)
                cand_k = {0, diag_k - 1, diag_k, diag_k + 1, nk - 1}
                for kv_col in sorted(k for k in cand_k if 0 <= k < nk):
                    k0 = kv_col * bn
                    loaded = load_band(q_pos, k0)
                    for m in (0, 1, 63, bm - 1):
                        qv = (q0 + m) < q_len
                        row = loaded[m]
                        for n in (0, 1, 31, bn - 1):
                            kv = (k0 + n) < kv_len
                            got = row[n] and qv and kv
                            exp = ((q_pos + m) >= (k0 + n)) and qv and kv
                            assert got == exp, (
                                f"Mismatch L={L}, kv_comp={kv_comp}, q_row={q_row}, kv_col={kv_col}, m={m}, n={n}: got={got}, exp={exp}"
                            )


def main() -> int:
    test_ast_and_imports()
    test_dual_die_zigzag_and_affinity()
    test_full_partial_tile_coverage()
    test_causal_tril_band_mask_out_equiv()
    test_split_q_all_small_nq()
    cases = bench_m12.build_m12_cases("all")
    assert len(cases) == 4
    print("All M1.2 CPU unit tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
