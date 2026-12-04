"""Render the Scout docking deadline table from the episode summary and strict-success audit."""

import argparse
import csv
import json
from pathlib import Path


def render(data, out):
    with (data / "summary.csv").open(newline="") as stream:
        summary = {(int(r["budget_ms"]), r["mode"]): r for r in csv.DictReader(stream)}
    audit = json.loads((data / "diagnostics.json").read_text())
    checks = {(r["budget_ms"], r["mode"]): r for r in audit["by_budget_and_method"]}
    sample_sizes = {(int(r["releases"]), int(r["episodes"])) for r in summary.values()}
    if len(sample_sizes) != 1:
        raise ValueError("All groups must share the sample sizes given in the caption")
    releases, starts = sample_sizes.pop()
    lines = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Delay-coupled Scout Mini docking. On time counts delivered plans among "
        + f"{releases} releases per method and deadline. Pos. is the median final planar error (cm) "
        + f"across {starts} starts. Succ. counts starts meeting all four terminal tolerances "
        + r"with zero planner errors.}",
        r"\label{tab:adaptive-deadlines}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrr@{\hspace{8pt}}rrr@{}}\toprule",
        r" & \multicolumn{3}{c}{50 ms} & \multicolumn{3}{c}{100 ms}\\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Search & On time & Pos. & Succ. & On time & Pos. & Succ.\\\midrule",
    ]
    methods = {"full": "Full scan", "paces": "PACES", "always": "Cached Reach", "adaptive": "Gated Reach"}
    for mode, label in methods.items():
        cells = [label]
        for deadline in (50, 100):
            row, diag = summary[deadline, mode], checks[deadline, mode]
            if (diag["requests"], diag["episodes"], diag["strict_success"]) != (
                    releases, starts, int(row["successes"])):
                raise ValueError(f"Disagreement between summary and diagnostics at {deadline} ms, {mode}")
            cells.extend([row["on_time"], f"{100 * float(row['position_m_median']):.2f}",
                          str(diag["strict_success"])])
        lines.append(" & ".join(cells) + r"\\")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.data, args.out)
