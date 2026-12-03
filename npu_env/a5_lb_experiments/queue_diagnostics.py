"""Time actual queue attempts even when the independently checked claims are wrong."""
import json
import os
from pathlib import Path
import time
from clock_audit import Clock
from probe_atomics_a5 import CORES, drain_queue, tensor, torch


def main():
    torch.set_num_threads(4)
    clock = Clock()
    rows=[]
    cursor, counts, sums = tensor((1,)), tensor((CORES,)), tensor((CORES,))
    for n in (256,1024):
        for chunk in (1,2,4):
            def launch():
                return drain_queue[(CORES,)](cursor,counts,sums,n,chunk)
            for _ in range(2):
                cursor.zero_()
                launch()
            torch.npu.synchronize()
            for method in ("event","wall"):
                for trial in range(3):
                    cursor.zero_()
                    torch.npu.synchronize()
                    before=clock.read()
                    if method=="wall":
                        t=time.perf_counter_ns()
                        launch()
                        torch.npu.synchronize()
                        duration=(time.perf_counter_ns()-t)/1000.
                    else:
                        start,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                        start.record()
                        launch()
                        end.record()
                        end.synchronize()
                        duration=start.elapsed_time(end)*1000.
                    after=clock.read()
                    actual=int(cursor.item())
                    count=int(counts.cpu().sum().item())
                    checksum=int(sums.cpu().sum().item())
                    fetches=actual//chunk
                    rows.append(dict(n=n,chunk=chunk,trial=trial,method=method,us=duration,
                        executed_fetches=fetches,us_per_executed_fetch=duration/fetches if fetches else None,
                        cursor=actual, claims=count, checksum=checksum, checksum_expected=sum(range(0,n,chunk)),
                        accounting_ok=(actual%chunk==0 and fetches==count+CORES and count==n//chunk
                                       and checksum==sum(range(0,n,chunk))),before=before,after=after))
                    p=Path(os.environ["A5_CASE_DIR"])/"attempts.json"
                    p.write_text(json.dumps(dict(card=clock.card,rows=rows),indent=2)+"\n")


if __name__=="__main__":
    main()
