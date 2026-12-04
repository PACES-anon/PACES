"""Summarize the interleaved frozen-observation timing control as JSON."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    path = p.parse_args().raw
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    out = []
    for condition in ("nominal", "disturbed", "pooled"):
        for method in ("HOP", "full_scan", "prefix", "fixed_12", "fixed_30"):
            selected = [r for r in rows if r["method"] == method and
                        (condition == "pooled" or r["condition"] == condition)]
            if not selected:
                raise ValueError(f"no timing observations for {condition}, {method}")
            wall = np.array([r["wall_ms"] for r in selected])
            cpu = np.array([r["cpu_ms"] for r in selected])
            out.append({"condition": condition, "method": method, "n": len(selected),
                        "wall_p50": np.median(wall), "wall_p95": np.quantile(wall, 0.95),
                        "cpu_p50": np.median(cpu), "cpu_p95": np.quantile(cpu, 0.95),
                        "wall_misses": int(np.count_nonzero(wall > 200))})
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
