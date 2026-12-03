"""Package completed validation, timing and profiling evidence for local review."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

ROOT=Path(__file__).resolve().parent/"results"
DEST=ROOT/"stage3-current.tar.gz"
partial=DEST.with_suffix(".tmp")
include=[]
for directory in ROOT.iterdir():
    if not directory.is_dir() or directory.name.split("-")[0] not in {"validate","graph","bench","pipeline","occupancy","queue","op"}:
        continue
    if directory.name.startswith("occupancy-watch-"):
        continue
    if not (directory/"exit").exists():
        continue
    for path in directory.rglob("*"):
        if path.is_file() and (path.suffix in {".json",".jsonl",".csv",".log",".txt",".bin"} or path.name=="exit" or path.name.startswith("info.json.")):
            include.append(path)
kernels=[]
for name in ("onchip_dkdv", "build_plan", "reduce_hot"):
    for metadata in sorted((ROOT/"compiler-cache").glob("*/"+name+".json")):
        d=json.loads(metadata.read_text())
        binary=metadata.with_suffix(".npubin")
        if not binary.exists():
            continue
        kernels.append(dict(name=name,arch=d.get("arch"),mix_mode=d.get("mix_mode"),
                            hash=d.get("hash"),metadata=str(metadata.relative_to(ROOT)),
                            binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                            shared_mem_dynamic_size=d.get("shared_mem_dynamic_size"),
                            required_ub_bits=d.get("required_ub_bits")))
        include.extend(f for f in metadata.parent.glob(name+".*")
                       if f.suffix in (".npubin",".ttir",".ttadapter",".json"))
(ROOT/"stage3_compiler.json").write_text(json.dumps(kernels,indent=2)+"\n")
include.extend(p for p in ROOT.glob("stage3_*") if p.is_file() and p.suffix in (".csv",".json"))
include.extend(p for p in ROOT.glob("occupancy-watch-*/*") if p.is_file() and p.suffix in (".csv",".log"))
with tarfile.open(partial,"w:gz",compresslevel=3) as archive:
    archive.add(ROOT.parent/"REPORT.md",arcname="stage3_report.md",recursive=False)
    for p in sorted(include):
        archive.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
partial.replace(DEST)
digest=hashlib.sha256()
with DEST.open("rb") as f:
    for chunk in iter(lambda:f.read(1<<20),b""):
        digest.update(chunk)
(DEST.parent/(DEST.name+".sha256")).write_text(digest.hexdigest()+"  "+DEST.name+"\n")
print(len(include),"files,",DEST.stat().st_size,"bytes,",digest.hexdigest())
