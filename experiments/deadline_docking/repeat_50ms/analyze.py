"""Audit the three matched batches, then write per-batch and per-seed contrasts."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from verify_and_summarize import audit, paired, summarize, write

SEEDS = tuple(range(100, 112))
METHODS = ("QR_full", "QR_prefix")
BATCHES = ("original", "repeat1", "repeat2")
GRID = set(itertools.product(SEEDS, METHODS))


def verify_batch(name, path, output):
    rows = {}
    largest = {"state": 0., "score": 0., "observation": 0.}
    releases = segments = 0
    with gzip.open(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            selected = (row["condition"] == "disturbed" and row["deadline_ms"] == 50
                        and row["method"] in METHODS)
            if name == "original" and not selected:
                continue
            assert selected and not row["instant"] and row["cycles"] == 24
            key = row["seed"], row["method"]
            assert key in GRID and key not in rows
            err = audit(row, 160)
            for metric, value in err.items():
                largest[metric] = max(largest[metric], value)
            rows[key] = row
            releases += row["cycles"]
            segments += len(row["segments"])
    assert set(rows) == GRID and releases == 576
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    assert meta["cap"] == 160 and meta["completed_seed"] == list(SEEDS)
    assert all(x == "1" for x in meta["threads"].values()) and not meta["instant"]
    assert "hostname" not in meta
    if name != "original":
        initial = METHODS if name == "repeat1" else METHODS[::-1]
        assert meta["methods"] == list(initial) and meta["budgets"] == [50]
        expected = [(seed, method) for i, seed in enumerate(SEEDS)
                    for method in (initial if i % 2 == 0 else initial[::-1])]
        assert list(rows) == expected, "Driver ran a different acquisition order"
    # Platform and average loads for all experimental cohorts. The archive contains
    # the original broader campaign's load snapshots, not release-level load records.
    host = {k: meta[k] for k in ("platform", "cpu", "python", "numpy", "threads", "commit",
                                 "utc_start", "elapsed_s", "load_start", "load_by_seed", "load_end")}
    output[name] = dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        episodes=len(rows), releases=releases, segments=segments,
                        maximum_replay_errors=largest, host=host)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE/"data",
                    help="Directory containing the two new raw datasets.")
    ap.add_argument("--out", type=Path, help="Summary output directory (default: --data).")
    ap.add_argument("--original", type=Path,
                    default=HERE.parent/"data"/"sensitivity"/"episodes.jsonl.gz")
    args = ap.parse_args()
    dest = args.out if args.out else args.data
    dest.mkdir(parents=True, exist_ok=True)
    paths = (args.original, args.data/"repeat1.jsonl.gz", args.data/"repeat2.jsonl.gz")
    details = {}
    groups = {b: verify_batch(b, p, details) for b, p in zip(BATCHES, paths)}
    bootstrap = np.random.default_rng(20261109).integers(0, 12, size=(10_000, 12))
    cells, contrasts, observations, changes = [], [], [], []
    for b, grp in groups.items():
        method_rows = {m: [grp[s, m] for s in SEEDS] for m in METHODS}
        for m in METHODS:
            cells.append(dict(batch=b, method=m, **summarize(method_rows[m])))
        contrasts.append(dict(batch=b, candidate="QR_prefix", reference="QR_full",
                              **paired(method_rows["QR_prefix"], method_rows["QR_full"], bootstrap)))
        for s in SEEDS:
            full, prefix = (grp[s, m] for m in METHODS)
            assert full["x0"] == prefix["x0"] == groups["original"][s, METHODS[0]]["x0"]
            assert full["slip_trace"] == prefix["slip_trace"] == groups["original"][s, METHODS[0]]["slip_trace"]
            a = dict(batch=b, seed=s, prefix_minus_full_cost=prefix["true_cost"]-full["true_cost"],
                     prefix_minus_full_success=int(prefix["success"])-int(full["success"]))
            for label, row in (("full", full), ("prefix", prefix)):
                for field in ("success", "true_cost", "misses", "busy_skips", "failures",
                              "pos_error", "yaw_error", "speed_error"):
                    a[label+"_"+field] = row[field]
            observations.append(a)
    for m in METHODS:
        for s in SEEDS:
            statuses = {b: int(groups[b][s, m]["success"]) for b in BATCHES}
            flips = {f"{b}_minus_{a}": statuses[b]-statuses[a] for a, b in itertools.combinations(BATCHES, 2)}
            changes.append(dict(method=m, seed=s, **statuses, **flips))
    write(dest/"batch_summary.csv", cells)
    write(dest/"batch_paired.csv", contrasts)
    write(dest/"paired_seeds.csv", observations)
    write(dest/"success_across_batches.csv", changes)
    (dest/"replay_host.json").write_text(json.dumps(details, indent=2)+"\n")
    print("All three subsets passed event, observation, state, cost and outcome replay.")
    for row in cells:
        print(row["batch"], row["method"], "late/busy/success", row["misses"], row["busy_skips"],
              row["successes"], "mean cost", round(row["mean_cost"], 4))
    for r in contrasts:
        print(r["batch"], "prefix minus full cost:", *(round(r[k], 4) for k in ("mean_delta_cost", "lo_cost", "hi_cost")))


if __name__ == "__main__":
    main()
