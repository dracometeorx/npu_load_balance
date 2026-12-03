"""Check the fixed-W raw samples and exported kernels for each validated arm."""
from collections import Counter
from pathlib import Path

from analyze import read
from cases import OUT, write


def check():
    root = OUT / "phase2"
    traces = read(root / "trace.json")
    counters = read(root / "pmu.json")
    rows = []
    validation_failures = []
    for experiment, decision in read(root / "decisions.json").items():
        if decision["state"] != "已触发":
            continue
        variant = decision["variant"]
        for arm in read(root / experiment / "coverage.json"):
            if arm.get("status") == "failed":
                validation_failures.append(arm["path"])
                continue
            folder = OUT / arm["path"]
            counts = {}
            for scope in ("fresh", "ready"):
                samples = []
                for seed in range(3):
                    path = folder / f"bench-{seed}-{scope}-v{variant}.json"
                    result = read(path) if path.exists() else {}
                    samples.append(sum(
                        x["seed"] == seed and x["scope"] == scope and
                        x["variant"] == variant and x["W"] == decision["W"]
                        for x in result.get("samples", []) if result.get("status") == "passed"))
                measures = [r for r in traces if r["scope"] == scope and
                            r["variant"] == variant and Path(arm["path"]) in Path(r["trace"]).parents]
                counts[scope] = dict(samples=samples, trace_repeats=sorted(
                    r["repeat"] for r in measures if all(r["kernel_us"].get(role, 0) > 0
                    for role in ("fwd", "dq", "dkdv")) and r["stage_device_us"].get("backward", 0) > 0))
            roles = Counter(r["role"] for r in counters if
                            (r["experiment"], r["arm"], r["case"]) == (experiment, arm["test"], arm["case"])
                            and r["groups"] == len(r["cores"]) and r["groups"] > 0)
            validation = read(folder / f"validate-0-fresh-v{variant}.json")
            seeds = sorted(x["spec"]["seed"] for x in validation["checks"])
            complete = (seeds == [0, 1, 2] and {"fwd", "dq", "dkdv"} <= roles.keys()
                        and all(s["samples"] == [30, 30, 30] and s["trace_repeats"] == [0, 1, 2]
                                for s in counts.values()))
            rows.append(dict(path=arm["path"], correct_seeds=seeds, scopes=counts,
                             pmu_launches=dict(roles), complete=complete))
    result = dict(arms=len(rows), complete=sum(r["complete"] for r in rows),
                  validation_failures=validation_failures, rows=rows)
    write(root / "coverage_check.json", result)
    return result


if __name__ == "__main__":
    import json
    print(json.dumps(check(), ensure_ascii=False, indent=2))
