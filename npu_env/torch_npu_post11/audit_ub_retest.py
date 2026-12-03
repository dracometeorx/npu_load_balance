"""Audit final generated call sites, attention tile constants and compiler errors."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re


def callsite_evidence(directory):
    evidence = []
    for path in sorted(directory.rglob("*.py")):
        if ".debug" in str(path):
            continue  # Duplicate debug export of the same generated module.
        text = path.read_text()
        if "def call(" not in text:
            continue
        tree = ast.parse(text)
        sources = {}
        calls = set()
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                value = node.value
                if (isinstance(value.func, ast.Attribute) and value.func.attr == "triton"
                        and len(value.args) >= 2 and isinstance(value.args[1], ast.Constant)):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            sources[target.id] = value.args[1].value
            if isinstance(node, ast.FunctionDef) and node.name == "call":
                for call in ast.walk(node):
                    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                            and call.func.attr == "run" and isinstance(call.func.value, ast.Name)):
                        calls.add(call.func.value.id)
        for name in sorted(calls & sources.keys()):
            source = sources[name]
            constants = {k: int(v) for k, v in re.findall(
                r"\b(BLOCK_[MN](?:[12])?)\s*:\s*tl\.constexpr\s*=\s*(\d+)", source)}
            if not constants:
                continue
            if "fwd_mask_out" in name:
                phase = "forward"
            elif "bwd_dq" in name:
                phase = "dq"
            elif "bwd_dkdv" in name:
                phase = "dkdv"
            elif "BLOCK_M1" in constants and "BLOCK_M2" in constants and "DQ" in source and "DO" in source:
                phase = "backward_combined"
            elif "BLOCK_M" in constants and "tl.dot(" in source:
                phase = "forward"
            else:
                continue
            used_keys = {"forward": ("BLOCK_M", "BLOCK_N"), "dq": ("BLOCK_M2", "BLOCK_N2"),
                         "dkdv": ("BLOCK_M1", "BLOCK_N1"),
                         "backward_combined": ("BLOCK_M1", "BLOCK_N1", "BLOCK_M2", "BLOCK_N2")}[phase]
            constants = {k: constants[k] for k in used_keys if k in constants}
            evidence.append({"wrapper": str(path.relative_to(directory)), "kernel": name,
                             "phase": phase, "constants": constants,
                             "mask_out_kernel": "mask_out" in name or "tasklist" in name,
                             "reads_precomputed_mask": "arg_SPARSE_MASK" in source,
                             "kernel_sha256": hashlib.sha256(source.encode()).hexdigest()})
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    records = []
    for path in sorted(root.glob("*_maskout_*.json")):
        result = json.loads(path.read_text())
        if result.get("status") == "started":
            continue
        record = {k: result.get(k) for k in ("identity", "status", "phase", "physical_device",
                                            "shape", "mask", "mask_out_configured", "kernel_options")}
        record["identity"] = result.get("identity", path.stem)
        record["variants_passed"] = len(result.get("variants", []))
        diagnostic = result.get("traceback", "") + path.with_suffix(".log").read_text()
        requirements = sorted(set(re.findall(
            r"ub overflow, requires (\d+) bits while (\d+) bits available", diagnostic)))
        record["ub_errors"] = [{"required_kib": int(a)/8192, "available_kib": int(b)/8192}
                               for a, b in requirements]
        record["memory_errors"] = [
            {"address_space": region, "required_bits": int(a), "available_bits": int(b),
             "required_kib": int(a)/8192, "available_kib": int(b)/8192}
            for region, a, b in sorted(set(re.findall(
                r"(\w+) overflow, requires (\d+) bits while (\d+) bits available", diagnostic)))
        ]
        record["failed_configs"] = [
            {"kernel": name, "config": ast.literal_eval(cfg)}
            for name, cfg in re.findall(r"Compile Fail for no-benchmark choice (\w+) config=(\{[^\n]*?\}) during", diagnostic)
        ]
        cache = root / "cache" / path.stem
        evidence = callsite_evidence(cache / "inductor")
        record["generated_calls"] = evidence
        if result.get("status") == "passed":
            expected = {(k[4:] if k.startswith(("fwd_", "bwd_")) else k): v
                        for k, v in result["kernel_options"].items() if "BLOCK_" in k}
            observed = {key: sorted({e["constants"][key] for e in evidence if key in e["constants"]})
                        for key in expected}
            assert all(observed[k] == [v] for k, v in expected.items()), (path, expected, observed)
            assert len(result["variants"]) == 3
            assert all(c["status"] == "passed" for v in result["variants"] for c in v["checks"].values())
            if result["mask_out_configured"]:
                assert {e["phase"] for e in evidence} == {"forward", "dq", "dkdv"}
                assert all(e["mask_out_kernel"] and e["reads_precomputed_mask"] for e in evidence)
            record["tile_audit"] = {"expected": expected, "observed": observed, "passed": True}
        selected_names = {e["kernel"] for e in evidence}
        compiled = []
        for metadata_path in sorted((cache / "triton").rglob("*.json")):
            metadata = json.loads(metadata_path.read_text())
            if not isinstance(metadata, dict) or metadata.get("name") not in selected_names:
                continue
            fields = ("name", "num_warps", "num_stages", "target", "enable_ubuf_saving",
                      "multibuffer", "intra_cache_num", "inter_cache_num", "enable_ub_refine_opt",
                      "limit_auto_multi_buffer_of_local_buffer", "enable_auto_bind_sub_block")
            compiled.append({k: metadata.get(k) for k in fields})
        record["compiled_metadata"] = compiled
        records.append(record)
    (root / "audit.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps([{k: r.get(k) for k in ("identity", "status", "phase", "physical_device",
                                          "variants_passed", "memory_errors")} for r in records], indent=2))


if __name__ == "__main__":
    main()
