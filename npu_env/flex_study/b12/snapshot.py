"""Pack a remote checkpoint and verify its individual files at the destination."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from cases import OUT, CASES


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def pack(path,complete):
    selected=[]
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or p.name in ("SHA256SUMS","LOCAL_VERIFICATION.json") or p.name.endswith(".tmp"):continue
        rel=p.relative_to(OUT)
        if not complete:
            if rel.parts[0] not in ("truth","case_matrix.json") and not (
                len(rel.parts)>1 and (OUT/rel.parts[0]).is_dir() and
                any(p.name.startswith(s.name.removesuffix(".status.json")+".")
                    for s in p.parent.glob("*.status.json"))): continue
        selected.append(p)
    manifest=OUT/"SHA256SUMS"
    manifest.write_text("".join(f"{digest(p)}  {p.relative_to(OUT)}\n" for p in selected))
    with tarfile.open(path,"w:gz",compresslevel=2,dereference=True) as archive:
        for p in selected+[manifest]:archive.add(p,arcname=str(p.relative_to(OUT)),recursive=False)
    print(len(selected),path.stat().st_size,flush=True)


def verify(root):
    manifest=root/"SHA256SUMS"
    failures=[];count=0;total=0
    for line in manifest.read_text().splitlines():
        want,name=line.split("  ",1)
        p=root/name
        if not p.is_file() or digest(p)!=want: failures.append(name)
        else: total+=p.stat().st_size
        count+=1
    result=dict(files=count,bytes=total,manifest_sha256=digest(manifest),failures=failures)
    (root/"LOCAL_VERIFICATION.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
    assert not failures


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["pack","verify"])
    p.add_argument("path",type=Path)
    p.add_argument("--complete",action="store_true")
    a=p.parse_args()
    if a.action=="verify":verify(a.path)
    else:pack(a.path,a.complete)
