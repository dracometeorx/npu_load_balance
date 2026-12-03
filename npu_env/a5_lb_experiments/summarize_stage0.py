"""Summarize a completed run from raw probe files. Retain the original evidence."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def summarize(run, out):
    records = {}
    rows = []
    cases = ["1a-vector", "1a-mix", "1b"] + [
        f"1c-{n}-{chunk}" for n in (256, 1024) for chunk in (1, 2, 4)]
    for case in cases:
        raw = json.loads((run / f"{case}.json").read_text())
        code = int((run / f"{case}.exit").read_text())
        card = raw["physical_card"]
        log = (run / f"{case}.log").read_text()
        if f"Launching on physical NPU {card} (logical npu:0)" not in log:
            raise ValueError(f"{case}: device identity mismatch")
        row = dict(status=raw["status"], physical_card=card, exit_code=code,
                   target=raw["target"], raw=f"{run.name}/{case}.json")
        if "counts" in raw:
            hist = Counter(raw["counts"])
            row.update(missing=hist[0], exact_once=hist[1],
                       multiple=sum(v for k, v in hist.items() if k > 1),
                       claims=sum(raw["counts"]), cursor=raw["cursor"],
                       mode=raw["kernel"]["mix_mode"])
        if "rounds" in raw:
            rounds = raw["rounds"]
            row.update(rounds=len(rounds), payload_hashes=len({r["digest"] for r in rounds}),
                       valid_tags=sum(r["tags_valid"] for r in rounds),
                       unique_orders_by_group=[len({tuple(r["tickets"][g]) for r in rounds})
                                               for g in range(4)])
        if "traceback" in raw:
            row["error"] = raw["traceback"].splitlines()[-1]
        if case.startswith("1c-"):
            _, tasks, chunk = case.split("-")
            rows.append(dict(tasks=tasks, chunk=chunk, physical_card=card, status=raw["status"],
                             median_us_per_fetch=raw.get("median_us_per_fetch"), error=row.get("error")))
        records[case] = row
    rejected = [case for case in cases[:3] if records[case]["status"] == "incorrect"]
    # Other failure modes need inspection of the actual compiler error or clocks.
    report = dict(status="route_selected" if rejected else "requires_evidence_review",
                  route="C2" if rejected else None, failed_correctness_gates=rejected,
                  run=run.name, probes=records)
    with (out / "stage0_latency.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dest = out / "stage0_atomics.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(dest)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, args.run.parent), indent=2))
