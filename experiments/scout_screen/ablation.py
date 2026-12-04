"""Reprice the exhaustive candidate curve with the same first pivot and frozen static floors."""

import argparse
import gzip
import json
from pathlib import Path


def solve_order(costs, floors, first):
    remaining = set(costs)
    chosen = []
    best = float("inf")
    while remaining:
        t = first if not chosen else min(remaining,key=lambda t:(floors[t],t))
        if floors[t] > best + 1e-7*max(1.,abs(best)):
            break
        chosen.append(t)
        remaining.remove(t)
        best = min(best,costs[t])
    return chosen


def replay(data):
    sums = {}
    with gzip.open(data/"paired.jsonl.gz","rt") as stream:
        for row in map(json.loads,stream):
            methods = row["methods"]
            full, static, screen = (methods[k] for k in ("full","screen_static","screen"))
            costs = {int(k):v for k,v in full["candidates"].items()}
            floors = {int(k):v for k,v in static["horizon_lowers"].items()}
            static_first = min(floors, key=lambda t:(floors[t],t))
            check = solve_order(costs,floors,static_first)
            if set(check) != set(map(int,static["candidates"])):
                raise ValueError(f"Static replay differs on {row['id']}")
            # JSON preserves insertion order from the executed Python search;
            # trace files also record qs and candidate membership for verification.
            first = int(next(iter(screen["candidates"])))
            same_pivot = solve_order(costs,floors,first)
            if min((costs[t],t) for t in same_pivot) != (full["J"],full["T"]):
                raise ValueError("Static same-pivot replay lost the optimum")
            for group in (row["group"],"all"):
                stats = sums.setdefault(group,dict(inputs=0,static_qps=0,same_pivot_static_qps=0,transfer_qps=0))
                stats["inputs"] += 1
                stats["static_qps"] += len(check)
                stats["same_pivot_static_qps"] += len(same_pivot)
                stats["transfer_qps"] += screen["qps"]
    return sums


def write_table(data, out):
    fixed = json.loads((data/"summary.json").read_text())["all"]
    names = (("full","Full scan"),("adaptive","Adaptive PACES"),
             ("screen_static","Static screening"),("screen","Transferred duals"))
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Paired Scout search on 237 inputs. QPs are total candidate solves. "
             r"P50 and P95 summarize per-input median request times over four rotations.}",
             r"\label{tab:screen-paired}",
             r"\begin{tabular}{@{}lrrr@{}}\toprule",
             r"Search & QPs & P50 (ms) & P95 (ms)\\\midrule"]
    for method, label in names:
        row = fixed[method]
        lines.append(f"{label} & {row['total_qps']:,} & {row['p50_ms']:.2f} & {row['p95_ms']:.2f}"+r"\\")
    lines.extend((r"\bottomrule\end{tabular}",r"\end{table}"))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--table",type=Path,help="Render the paired timing table")
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(replay(args.data),indent=2)+"\n")
    if args.table:
        write_table(args.data,args.table)
