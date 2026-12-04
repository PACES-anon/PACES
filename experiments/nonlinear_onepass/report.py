"""Export the frozen nonlinear comparison; retain differing local optima."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .bench import load_rows, verify, write_json
from .runtime import initialize


def aggregate(rows):
    reference = {
        (row["case_id"], row["order"]): row for row in rows if row["method"] == "HOP"
    }
    result = []
    for task in ("quadrotor", "pendulum"):
        for method in ("HOP", "OnePass", "PACES"):
            group = [
                row for row in rows if row["task"] == task and row["method"] == method
            ]
            valid = [row for row in group if row["status"] == "ok"]
            latency = [row["seconds"] * 1000 for row in valid]
            gaps = [
                100
                * (
                    row["true_cost"]
                    / reference[row["case_id"], row["order"]]["true_cost"]
                    - 1
                )
                for row in valid
                if reference[row["case_id"], row["order"]]["status"] == "ok"
            ]
            result.append(
                {
                    "task": task,
                    "method": method,
                    "runs": len(group),
                    "unique_cases": len({row["case_id"] for row in group}),
                    "solver_errors": len(group) - len(valid),
                    "successes": sum(row["success"] for row in valid),
                    "latency_median_ms": float(np.median(latency)) if latency else None,
                    "latency_p95_ms": float(np.percentile(latency, 95))
                    if latency
                    else None,
                    "cost_median": float(np.median([row["true_cost"] for row in valid]))
                    if valid
                    else None,
                    "cost_gap_median_percent_vs_HOP": float(np.median(gaps))
                    if gaps
                    else None,
                    "cost_gap_max_percent_vs_HOP": float(max(gaps)) if gaps else None,
                    "derivative_stages_median": float(
                        np.median([row["derivative_stages"] for row in valid])
                    )
                    if valid
                    else None,
                    "terminal_error_median": float(
                        np.median([row["terminal_error_norm"] for row in valid])
                    )
                    if valid
                    else None,
                }
            )
    return result


def table(summary):
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Task & Method & Median/P95 (ms) & $\Delta J$ (\%) & Success & Errors \\",
        r"\midrule",
    ]
    for row in summary:
        if row["latency_median_ms"] is None:
            timing, gap = "--", "--"
        else:
            timing = f"{row['latency_median_ms']:.1f}/{row['latency_p95_ms']:.1f}"
            gap = (
                "--"
                if row["cost_gap_median_percent_vs_HOP"] is None
                else f"{row['cost_gap_median_percent_vs_HOP']:+.3f}"
            )
        task = "Quadrotor" if row["task"] == "quadrotor" else "Pendulum"
        lines.append(
            f"{task} & {row['method']} & {timing} & {gap} & {row['successes']}/{row['runs']} & {row['solver_errors']} "
            + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def report(folder, tutorial, output=None):
    audit = verify(folder, tutorial)
    rows = load_rows(folder)
    protocol = json.loads((folder / "protocol.json").read_text())
    summary = aggregate(rows)
    output = folder if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "protocol": protocol,
        "summary": summary,
        "by_order": {
            order: aggregate([row for row in rows if row["order"] == order])
            for order in protocol["orders"]
        },
        "verification": audit,
        "interpretation": "True nonlinear objectives, signed paired gaps relative to HOP and predeclared terminal completion. OnePass is an independent Sec. IV iLQR reproduction; different horizons/control sequences are allowed. These are unconstrained open-loop tutorial tasks, not flight safety or global nonlinear-optimality claims.",
    }
    write_json(output / "summary.json", result)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (output / "paper_table.tex").write_text(table(summary))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = report(args.data, initialize(args.hop), args.out)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
