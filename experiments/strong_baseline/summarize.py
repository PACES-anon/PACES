"""Aggregate raw JSONL runs without normalizing away the strong baselines."""
import json
import statistics
import sys
from pathlib import Path

rows=[json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
groups=sorted({(r["case"],r["derivative"]) for r in rows},key=str)
for case,derivative in groups:
    group=[r for r in rows if (r["case"],r["derivative"])==(case,derivative)]
    reference=next((r for r in group if r["method"]=="HOP"),group[0])
    print(f"Case {case}, {derivative}")
    for method in sorted({r["method"] for r in group}):
        records=[r for r in group if r["method"]==method]
        assert all("error" not in r for r in records), records
        assert all(reference["T"]==r["T"] and reference["accepted_horizons"]==r["accepted_horizons"]
                   and abs(reference["true_cost"]-r["true_cost"])<1e-7 for r in records), records
        sec=[r["seconds"] for r in records]
        cpu=[r["cpu_including_replay"] for r in records]
        print(f'{method:20s} n={len(sec)}   Wall {statistics.median(sec):7.4f}   '
              f'CPU+replay {statistics.median(cpu):7.4f}   stages {records[0]["stage_derivatives"]:4d}   '
              f'F {records[0]["dynamics_calls"]:6d}  T {records[0]["T"]:2d}   '
              f'J {records[0]["true_cost"]:.9f}')
