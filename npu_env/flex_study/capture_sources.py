"""Record exact installed sources without importing accelerator packages."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("output", type=Path)
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
manifest = []
for package, files in {
    "torch": ["_inductor/kernel/flex_attention.py", "nn/attention/flex_attention.py"],
    "torch_npu": ["_inductor/__init__.py", "_inductor/kernel/flex_attention.py", "_inductor/select_algorithm.py"],
    "triton": ["backends/ascend/compiler.py", "backends/ascend/driver.py", "backends/ascend/runtime.py", "backends/ascend/utils.py"],
}.items():
    spec = importlib.util.find_spec(package)
    root = Path(spec.origin).parent
    for rel in files:
        path = root / rel
        if path.exists():
            target = args.output / package / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            manifest.append({"source": str(path), "copy": str(target.relative_to(args.output)),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
(args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"Captured {len(manifest)} installed source files")
