"""Generate a compact publication table with workload and timing distributions."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.jsonl.read_text().splitlines() if line.strip()]
    methods = ["HOP", "LFT_off", "LFT_time", "LFT_prefix", "QR_off", "QR_prefix", "covariance_prefix"]
    table = csv.writer(sys.stdout, lineterminator="\n")
    table.writerow(["derivative", "method", "n", "stage_derivatives", "dynamics_calls", "T", "true_cost",
                    "wall_p25", "wall_median", "wall_p75", "cpu_and_replay_p25", "cpu_and_replay_median", "cpu_and_replay_p75"])
    for derivative in ("central", "analytic"):
        for method in methods:
            r = [row for row in rows if (row["method"], row["derivative"]) == (method, derivative)]
            if not r:
                continue
            design = {tuple(row[k] for k in ("stage_derivatives", "dynamics_calls", "T", "true_cost")) for row in r}
            assert len(design) == 1
            wall = np.percentile([row["seconds"] for row in r], [25, 50, 75])
            cpu = np.percentile([row["cpu_including_replay"] for row in r], [25, 50, 75])
            table.writerow([derivative, method, len(r), *design.pop(), *[f"{v:.6f}" for v in [*wall, *cpu]]])


if __name__ == "__main__":
    main()
