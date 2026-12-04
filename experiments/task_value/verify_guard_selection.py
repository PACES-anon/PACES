"""Check published Scout development and validation records without running a solver."""

import argparse
import csv
import gzip
import hashlib
import json
from itertools import product
from math import fsum, isclose
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def records(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    if not isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-11):
        raise ValueError(f"{label} differs: recomputed {actual}, archived {expected}")


def indexed(rows, keys):
    rows = list(rows)
    index = {tuple(row[k] for k in keys): row for row in rows}
    require(len(index) == len(rows), f"Duplicate records under {keys}")
    return index


def verify(out):
    protocol = read_json(HERE/"guard_protocol.json")
    result = read_json(out/"result.json")
    env = read_json(out/"environment.json")
    selection = read_json(out/"selection.json")
    fixed = ROOT/"experiments/scout_fixed_mpc/data"
    guard = ROOT/"experiments/scout_execution_guard/data"
    require(sha(HERE/"guard_protocol.json") == env["protocol_sha256"], "Protocol hash differs")
    require(sha(HERE/"guard_selection.py") == env["runner_sha256"], "Runner hash differs")
    for f, expected in protocol["source_sha256"].items():
        require(sha(ROOT/f) == expected, f"Registered source changed: {f}")
    for f, expected in result["checksums"].items():
        require(sha(out/f) == expected, f"Output changed: {f}")

    design = read_json(fixed/"inputs.json")
    original = read_json(fixed/"selection.json")
    def rank(row):
        return -row["successes"], row["mean_restricted_settle_s"], row["mean_execution_cost"], row["horizon"]
    require(min(original["frontier"], key=rank)["horizon"] == original["selected_horizon"], "Original frontier winner differs")
    require(not original["latency_used"] and not original["test_outcomes_used"], "Original selection scope changed")

    dev_ids = [c["case_id"] for c in design["cases"] if c["split"] == "development"]
    test = {c["case_id"]: c for c in design["cases"] if c["split"] == "test"}
    grid = protocol["development"]["horizons"]
    with (fixed/"development/report/per_episode.csv").open(newline="") as stream:
        old_development = indexed(csv.DictReader(stream), ("case_id","horizon"))
    require(set(old_development) == set(product(dev_ids,map(str,grid))), "Incomplete original development grid")
    for f in original["frontier"]:
        rows = [old_development[i,str(f["horizon"])] for i in dev_ids]
        require(sum(r["success"] == "True" for r in rows) == f["successes"], "Original development successes differ")
        for raw,summary in (("restricted_settle_s","mean_restricted_settle_s"),("execution_cost","mean_execution_cost")):
            close(fsum(float(r[raw]) for r in rows)/len(rows), f[summary], "Original frontier")
    dev = indexed(records(out/"development.jsonl.gz"), ("case_id", "horizon"))
    require(set(dev) == set(product(dev_ids,grid)) and len(dev) == 1392, "Incomplete development grid")
    frontier = indexed(selection["frontier"], ("horizon",))
    require(set(frontier) == {(h,) for h in grid}, "Incomplete saved frontier")
    for h in grid:
        rows = [dev[i,h] for i in dev_ids]
        for r in rows:
            require(r["completed"] and r["budget_ms"] == 0 and r["phase"] == "development" and r["physics_ticks"] == 4000,
                    f"Incomplete development episode at {r['case_id']}, horizon {h}")
            close(r["restricted_settle_s"], r["settled_s"] if r["success"] else 8, "Capped settling")
        f = frontier[h,]
        require(f["episodes"] == len(rows) and f["successes"] == sum(r["success"] for r in rows), "Development success mismatch")
        close(fsum(r["restricted_settle_s"] for r in rows)/len(rows), f["mean_restricted_settle_s"], "Development settling")
        close(fsum(r["execution_cost"] for r in rows)/len(rows), f["mean_execution_cost"], "Development cost")
    h = min(frontier.values(), key=rank)["horizon"]
    require(h == selection["selected_horizon"] == result["selected_horizon"], "Guarded selection differs")
    old = original["selected_horizon"]
    fresh = indexed(records(out/"validation.jsonl.gz"), ("case_id", "horizon"))
    require(set(fresh) == set(product(test,{h,old})), "Incomplete validation census")

    plan_fields = ("cycle", "status", "observation", "requested_x0", "T", "J", "queue", "error", "error_type")
    reference = {}
    for phase, ids, trial in (("development",dev_ids,dev), ("immediate",test,fresh)):
        path = guard/phase/"episodes.jsonl.gz"
        recorded = result["source_episodes_sha256"][phase]
        require(sha(path) == recorded == read_json(guard/phase/"protocol.json")["archive_sha256"], f"{phase} archive changed")
        reference = indexed(records(path), ("case_id","method"))
        for i in ids:
            a = reference[i,"fixed"]
            r = trial[i,old]
            for k in ("physics_trace_sha256","applied_trace_sha256","success","restricted_settle_s","execution_cost"):
                require(a[k] == r[k], f"Original fixed record differs at {i}/{k}")
            plans = [{k:p[k] for k in plan_fields if k in p} for p in a["plans"]]
            canonical = json.dumps(plans, separators=(",", ":"), allow_nan=False).encode()
            require(len(plans) == 40 and hashlib.sha256(canonical).hexdigest() == r["plan_sha256"], f"Original plans differ at {i}")

    ids = sorted(test)
    scores = {}
    for method in ("full","paces","fixed"):
        rows = [fresh[i,h] if method == "fixed" else reference[i,method] for i in ids]
        scores[method] = np.array([[r["restricted_settle_s"],r["execution_cost"]] for r in rows])
        report = result["immediate"]["methods"][method]
        require(sum(r["success"] for r in rows) == report["successes"] and report["episodes"] == len(ids), "Validation successes differ")
        for k, val in report["violation_ticks"].items():
            require(sum(r["violation_ticks"][k] for r in rows) == val, "Physical violation count differs")
        close(max(r["applied_command_excess"] for r in rows), report["max_applied_command_excess"], "Command excess")
        for j,key in enumerate(("settle_s","cost")):
            close(float(scores[method][:,j].mean()), report[key], f"{method} {key}")
    for i in ids:
        for k in ("physics_trace_sha256","applied_trace_sha256"):
            require(reference[i,"full"][k] == reference[i,"paces"][k], f"Full/PACES trajectory differs at {i}")
    # Each resampling unit is one start with both controller outcomes intact.
    strata = np.array([test[i]["stratum"] for i in ids])
    levels, sizes = np.unique(strata,return_counts=True)
    require(len(levels) == 12 and all(sizes == 4), "Validation strata changed")
    rng = np.random.default_rng(20261119)
    indices = np.column_stack([rng.choice(np.flatnonzero(strata == s),size=(2000,4)) for s in levels])
    diffs = 100*(scores["paces"].sum(axis=0)/scores["fixed"].sum(axis=0)-1)
    resampled = 100*(scores["paces"][indices].sum(axis=1)/scores["fixed"][indices].sum(axis=1)-1)
    limits = np.quantile(resampled,[.025,.975],axis=0)
    for j,key in enumerate(("settle_vs_fixed_pct_ci95","cost_vs_fixed_pct_ci95")):
        observed = [diffs[j], *limits[:,j]]
        for calc,expected in zip(observed,result["immediate"][key],strict=True):
            close(calc, expected, key)
    return dict(original_fixed=old, reselected_fixed=h, development=len(dev), validation_starts=len(ids),
                settle_change_pct=result["immediate"]["settle_vs_fixed_pct_ci95"],
                cost_change_pct=result["immediate"]["cost_vs_fixed_pct_ci95"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE/"data/guard_selection")
    print(json.dumps(verify(parser.parse_args().data), indent=2))
