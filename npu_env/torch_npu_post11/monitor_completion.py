"""CPU-only progress reports and final evidence archive; never launches NPU work."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pid',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();root=Path(__file__).resolve().parents[2]
    process=Path(f'/proc/{a.pid}/cmdline');previous=None
    while True:
        cmd=process.read_bytes() if process.exists() else b''
        active=b'completion_suite.py' in cmd and out.name.encode() in cmd
        events=out/'events.jsonl';stamp=events.stat().st_size if events.exists() else 0
        if stamp!=previous or not active:
            rc=subprocess.call([sys.executable,str(Path(__file__).with_name('analyze_completion.py')),str(out)])
            progress=dict(runner_pid=a.pid,runner_active=active,updated_unix=time.time(),analysis_exit_code=rc)
            if (out/'analysis.json').exists():progress['coverage']=json.loads((out/'analysis.json').read_text())['coverage']
            tmp=out/'progress.tmp';tmp.write_text(json.dumps(progress,indent=2)+'\n');tmp.replace(out/'progress.json')
            previous=stamp
        if not active:break
        time.sleep(30)
    sources=['npu_env/run_npu.py','npu_env/flex_study/worker.py','npu_env/flex_study/masks.py',
             'npu_env/flex_study/suite.py','npu_env/flex_study/tile_scan.py',
             'npu_env/torch_npu_post11/completion_worker.py','npu_env/torch_npu_post11/completion_suite.py',
             'npu_env/torch_npu_post11/analyze_completion.py','npu_env/torch_npu_post11/monitor_completion.py',
             'npu_env/torch_npu_post11/activate.sh','npu_env/torch_npu_post11/audit_ub_retest.py',
             'npu_env/torch_npu_post11/analyze_performance.py','npu_env/flex_study/analyze_efficiency.py']
    for source in sources:
        dest=out/'sources'/source;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/source,dest)
    # Export every result/log/profile and readable generated source. Binary caches
    # stay on the server and are explicitly excluded from the portable archive.
    selected=[]
    for f in sorted(out.rglob('*')):
        if not f.is_file() or f.name in ('SHA256SUMS','monitor.log'):continue
        rel=f.relative_to(out)
        if 'cache' in rel.parts and f.suffix not in ('.py','.json','.ttir','.ttgir','.llir','.txt'):continue
        selected.append(f)
    (out/'EXPORT.json').write_text(json.dumps(dict(remote_run=str(out),
        scope='All case records, logs, profiles and source snapshots; readable compiler cache files. Binary compiler caches remain on server.',
        complete=all(k in ('passed','reused') or v==0 for counts in progress.get('coverage',{}).values() for k,v in counts.items()),
        generated_unix=time.time()),indent=2)+'\n')
    selected=[f for f in selected if f.name!='EXPORT.json']+[out/'EXPORT.json']
    entries=[hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(out)) for f in selected]
    (out/'SHA256SUMS').write_text('\n'.join(entries)+'\n');selected.append(out/'SHA256SUMS')
    archive=out.parent/(out.name+'-evidence.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:
        for f in selected:tar.add(f,arcname=str(Path(out.name)/f.relative_to(out)))
    print('ARCHIVE',archive,'FILES',len(selected),'SHA256',hashlib.sha256(archive.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':main()
