"""Follow one detached server run, then retrieve and verify its final archive."""
import argparse
from collections import Counter
import json
import os
import posixpath
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from cases import OUT
from snapshot import verify

HOST="ascend-950pr"
REMOTE="/home/b84361761/npu_load_balance"
SSH_OPTIONS=["-o","BatchMode=yes","-o","ConnectTimeout=12","-o","ServerAliveInterval=20","-o","ServerAliveCountMax=3"]
# All remote actions here are read-only. The experiment has its own supervisor.
QUERY="""
from pathlib import Path
from collections import Counter
import json
root=Path('/home/b84361761/npu_load_balance')
s=json.loads((root/'logs/b12-supervisor/status.json').read_text())
d=root/'npu_env/flex_study/results/b12q4kv-l1024-all128'
counts=Counter()
for p in d.glob('*/*.status.json'):
    action=p.name.split('-')[0]
    counts[action+'.'+json.loads(p.read_text())['status']]+=1
s['counts']=dict(counts)
s['alive']=Path('/proc',str(s['pid'])).exists()
print('B12_STATUS '+json.dumps(s))
"""


def poll(run_id):
    cmd=["ssh",*SSH_OPTIONS,HOST,"python3 -c "+shlex.quote(QUERY)]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
    p.check_returncode()
    s=json.loads(next(x[len("B12_STATUS "):] for x in p.stdout.splitlines() if x.startswith("B12_STATUS ")))
    if s["run_id"]!=run_id:raise ValueError("Remote run ID changed")
    return s


def retrieve(s,run_id):
    expected=REMOTE+"/logs/b12-complete.tar.gz"
    assert s["archive"]==expected
    archive=Path(tempfile.gettempdir())/("npu-b12-"+run_id+".tar.gz")
    while True:
        action="reget" if archive.exists() else "get"
        p=subprocess.run(["sftp","-q",*SSH_OPTIONS,"-b","-",HOST],
            input=f'{action} "{expected}" "{archive}"\n',text=True)
        if p.returncode==0:break
        time.sleep(45)
    with tempfile.TemporaryDirectory(dir=OUT.parent,prefix=".b12-verify-") as folder:
        stage=Path(folder)
        with tarfile.open(archive,"r:gz") as bundle:
            for member in bundle:
                rel=Path(member.name)
                if rel.is_absolute() or ".." in rel.parts or not member.isfile():
                    raise ValueError("Unexpected archive member: "+member.name)
                target=stage/rel
                target.parent.mkdir(parents=True,exist_ok=True)
                with bundle.extractfile(member) as src,target.open("wb") as dst:
                    shutil.copyfileobj(src,dst)
        verify(stage)
        for p in stage.rglob("*"):
            if not p.is_file():continue
            target=OUT/p.relative_to(stage)
            target.parent.mkdir(parents=True,exist_ok=True)
            os.replace(p,target)
    verify(OUT)


def main(run_id):
    last=None
    while True:
        try:s=poll(run_id)
        except (subprocess.SubprocessError,OSError,StopIteration) as exc:
            print("Waiting for connection:",exc,flush=True)
            time.sleep(45)
            continue
        key=(s["status"],s["stage"],s["counts"])
        if key!=last:print(time.strftime("%H:%M:%S"),key,flush=True)
        last=key
        if s["status"] in ("complete","complete_with_gaps"):
            retrieve(s,run_id)
            return
        if not s["alive"] or s["status"]=="interrupted":
            raise RuntimeError(s)
        time.sleep(45)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id")
    main(p.parse_args().run_id)
