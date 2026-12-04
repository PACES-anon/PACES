"""Render the manuscript's numerical table from the recorded aggregate."""

import argparse
import json
from pathlib import Path


def render(summary, output):
    lines = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Constrained scans and planning latency on an Apple M5. "
        r"$\sum K$ sums stopping stages over inputs. P50/P95 summarize "
        r"per-input median milliseconds across five rotations. Bound is the "
        r"median time spent constructing and evaluating all bounds (ms).}",
        r"\label{tab:reach}",
        r"\begin{tabular}{@{}llrrrr@{}}\toprule",
        r"Task & Search & $\sum K$ & P50 & P95 & Bound\\\midrule",
    ]
    names = {"full": "Full", "paces": "PACES", "reach": "Reach"}
    for key, title in (("flight", "Flight"), ("dock", "Scout dock"), ("moving", "Scout moving")):
        for method in names:
            stats = summary[key][method]
            bound = "---" if method == "full" else f"{stats['bound_p50_ms']:.1f}"
            row = [title if method == "full" else "", names[method], str(stats["total_stages"]),
                   f"{stats['latency_p50_ms']:.1f}", f"{stats['latency_p95_ms']:.1f}", bound]
            lines.append(" & ".join(row) + r"\\")
        if key != "moving":
            lines.append(r"\addlinespace[2pt]")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    output.write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(json.loads((args.data/"summary.json").read_text()), args.out)
