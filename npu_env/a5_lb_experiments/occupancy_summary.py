"""Describe occupancy from observed snapshots, preserving sample gaps."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import re
from monitor_cards import HERE,rows


def snapshots():
    result=HERE/"results"
    times={}
    for p in result.rglob("*.log"):
        if any(s.startswith("triton-cache") for s in p.parts):
            continue
        m=re.search(r"(20\d{6}T\d{6}Z)",p.name)
        if not m or p.stat().st_size>20_000_000:
            continue
        try:
            data=rows(p.read_text(errors="replace"))
        except ValueError:
            continue
        times[datetime.strptime(m[1],"%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)]=data
    for p in result.glob("status-smi-*"):
        try:
            times[datetime.fromtimestamp(p.stat().st_mtime,timezone.utc)]=rows(p.read_text())
        except ValueError:
            continue
    return sorted(times.items())


if __name__=="__main__":
    data=snapshots()
    print("snapshots",len(data),data[0][0],data[-1][0])
    print("card busy_at_zero active eligible distinct_pids longest_seen_pid samples minutes max_gap_sec")
    for i in range(7):
        sample=[(t,next(row for row in r if row[0]==i)) for t,r in data]
        runs={}
        best=(0,0,0,0)
        allp=set()
        for t,(_,_,util,_,_,pids,_) in sample:
            allp.update(pids)
            current={}
            for pid in pids:
                start,last,count,gap=runs.get(pid,(t,t,0,0))
                gap=max(gap,(t-last).total_seconds())
                current[pid]=(start,t,count+1,gap)
                current_run=((t-start).total_seconds(),pid,count+1,gap)
                best=max(best,current_run)
            runs=current
        print(i,sum(r[2]==0 and bool(r[5]) for _,r in sample),sum(r[2]>0 for _,r in sample),
              sum(r[6] for _,r in sample),len(allp),best[1],best[2],round(best[0]/60,1),round(best[3],1))
