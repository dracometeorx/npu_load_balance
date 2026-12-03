"""Shared case matrix and independent, byte-per-position CPU oracle."""
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "npu_env/flex_study/results/b12q4kv-l1024-all128"
MASKS = ("causal", "window", "window_sink", "text_image")
L, HQ, HKV, D, BLOCK = 1024, 12, 4, 128, 128


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


@dataclass(frozen=True)
class Case:
    impl: str
    mask: str
    mode: str = "train"

    @property
    def key(self):
        return f"{self.impl}-{self.mask}-{self.mode}"

    @property
    def variants(self):
        return range(1 if self.mask == "causal" else 3)

    def spec(self, v, seed):
        assert v in self.variants
        return dict(**asdict(self), seed=seed, variant=v, batch=1, length=L, q_heads=HQ,
                    kv_heads=HKV, head_dim=D, dtype="bfloat16", scale=D**-.5, dropout=0,
                    W=L-1 if self.mask == "causal" else L//(4+v),
                    G=4 if self.mask in ("window_sink","text_image") else 0,
                    builder={"mojo":"sparse", "generic":"generic", "rr":"generic",
                             "post11":"create_block_mask", "swa":"template",
                             "flash":"paged" }[self.impl], mask_block=BLOCK)


CASES = [Case(i,m) for m in MASKS for i in ("mojo","post11")]
CASES += [Case("swa",m) for m in ("window","window_sink")]
CASES += [Case(i,"causal","forward") for i in ("mojo","post11","flash")]
CASES += [Case(i,"text_image") for i in ("generic","rr")]


def oracle(mask, v):
    spec = Case("mojo",mask).spec(v,0)
    w,g = spec["W"],spec["G"]
    cut = L//2+(v-1)*(L//11)
    image_begin, image_end = L//13+v*(L//31), L//3-(v%2)*(L//17)
    rows = []
    for q in range(L):
        row = bytearray(L)
        doc = cut if q >= cut and mask == "text_image" else 0
        lo = max(doc, q-w)
        row[lo:q+1] = bytes([1])*(q+1-lo)
        end = min(q+1,doc+g)
        row[doc:end] = bytes([1])*(end-doc)
        if mask == "text_image" and image_begin <= q-doc < image_end:
            row[doc+image_begin:doc+image_end] = bytes([1])*(image_end-image_begin)
        rows.append(row)
    raw = b"".join(rows)
    grid = [[sum(sum(row[k:k+BLOCK]) for row in rows[q:q+BLOCK])
             for k in range(0,L,BLOCK)] for q in range(0,L,BLOCK)]
    counts = [n for r in grid for n in r]
    weights = [sum(n>0 for n in c) for c in zip(*grid)]
    full,empty = counts.count(BLOCK**2),counts.count(0)
    et = (len(counts)-empty)*BLOCK**2
    probes = {}
    def probe(q,k,want):
        assert rows[q][k] == want, (mask,v,q,k)
        probes[f"{q},{k}"] = bool(want)
    if mask == "causal":
        assert sum(raw)==524800 and full==28 and empty==28
        probe(512,512,1)
        probe(512,513,0)
    else:
        probe(L-1,L-1-w,1)
        probe(L-1,L-2-w,0)
        probe(L-1,3,mask=="window_sink")
        probe(L-1,4,0)
        probe(cut,cut-1,mask!="text_image")
        probe(image_begin,image_begin+1,mask=="text_image")
        if mask=="text_image":
            probe(L-1,cut+3,1)
            probe(L-1,cut+4,0)
        else:
            assert len(counts)-empty == (26 if g else 21) and weights[0]==(8 if g else 3)
    return raw,dict(mask=mask,variant=v,W=w,G=g,sha256=hashlib.sha256(raw).hexdigest(),
                    E=sum(raw),E_tile=et,density=sum(raw)/et,full=full,empty=empty,
                    partial=len(counts)-empty-full,block_visible_positions=grid,
                    kv_nonempty_q_counts=weights,probes=probes)


def truth_path(mask,v):
    return OUT/"truth"/f"{mask}-v{v}.u8.gz"


def generate():
    records = []
    for mask in MASKS:
        for v in Case("mojo",mask).variants:
            raw,record = oracle(mask,v)
            path = truth_path(mask,v)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(gzip.compress(raw,mtime=0))
            records.append(record)
    write(OUT/"truth/index.json",records)
    write(OUT/"case_matrix.json",[c.spec(v,s) for c in CASES for s in range(3) for v in c.variants])


if __name__ == "__main__":
    generate()
