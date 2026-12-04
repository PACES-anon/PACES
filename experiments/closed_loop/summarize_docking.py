"""Summarize paired episodes, with 95% percentile intervals resampling whole seeds."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def bounds(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def summarize(condition, groups):
    seeds = sorted(groups)
    n = len(seeds)
    names = tuple(name for name in ("HOP", "full_scan", "prefix", "fixed_12", "fixed_30")
                  if name in groups[seeds[0]])
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, n, size=(10000, n))
    result = {"condition": condition, "episodes_per_method": n, "methods": {},
              "paired_to_HOP": {}, "bootstrap_seed": 2026}
    profile = {}
    for name in names:
        rows = [groups[s][name] for s in seeds]
        assert all(len(row["plans"]) == 24 for row in rows)
        calls = np.array([sum(p["calls"] for p in row["plans"]) for row in rows])
        ms = np.array([[p["wall"] * 1000 for p in row["plans"]] for row in rows])
        cost = np.array([r["true_cost"] for r in rows])
        stats = {"successes": sum(r["success"] for r in rows),
                 "unsuccessful_ids": [r["seed"] for r in rows if not r["success"]],
                 "plan_failures": sum(r["plan_failures"] for r in rows),
                 "mean_final_position_m": np.mean([r["pos_error"] for r in rows]),
                 "mean_final_abs_yaw_rad": np.mean([r["yaw_error"] for r in rows]),
                 "mean_final_abs_speed_mps": np.mean([r["speed_error"] for r in rows]),
                 "mean_cost": np.mean(cost), "total_calls": int(np.sum(calls)),
                 "mean_calls_per_replan": np.mean(calls) / 24,
                 "P50_ms": np.median(ms), "P95_ms": np.quantile(ms, 0.95),
                 "max_ms": np.max(ms), "exceeding_200_ms": int(np.sum(ms > 200)),
                 "replans": ms.size}
        result["methods"][name] = stats
        profile[name] = (calls, ms, cost, rows)
    ac, at, aj, base = profile["HOP"]
    for name in names[1:]:
        bc, bt, bj, alt = profile[name]
        saved = 1 - bc.sum() / ac.sum()
        ratios = at.sum(axis=1) / bt.sum(axis=1)
        cost_delta = bj - aj
        traj_diff = [float(np.max(np.abs(np.array(a["states"]) - b["states"])))
                     for a, b in zip(alt, base)]
        ctl_diff = [float(np.max(np.abs(np.array(a["commands"]) - b["commands"])))
                    for a, b in zip(alt, base)]
        scan_same = [all(x.get("T") == y.get("T") for x, y in zip(a["plans"], b["plans"]))
                     for a, b in zip(alt, base)]
        result["paired_to_HOP"][name] = {
            "calls_reduction": saved,
            "calls_reduction_CI95": bounds(1 - bc[idx].sum(axis=1) / ac[idx].sum(axis=1)),
            "median_seed_total_time_ratio": np.median(ratios),
            "median_seed_total_time_ratio_CI95": bounds(np.median(ratios[idx], axis=1)),
            "mean_cost_delta": np.mean(cost_delta),
            "mean_cost_delta_CI95": bounds(cost_delta[idx].mean(axis=1)),
            "max_abs_cost_delta": np.max(np.abs(cost_delta)),
            "success_disagreement_count": sum(a["success"] != b["success"] for a,b in zip(alt,base)),
            "gained_success": sum(a["success"] and not b["success"] for a,b in zip(alt,base)),
            "lost_success": sum(not a["success"] and b["success"] for a,b in zip(alt,base)),
            "same_horizons_at_every_cycle_count": sum(scan_same),
            "same_executed_states_count": sum(v == 0 for v in traj_diff),
            "max_executed_state_delta": max(traj_diff),
            "max_executed_command_delta": max(ctl_diff)}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path, nargs="+")
    a = p.parse_args()
    groups = {}
    for path in a.raw:
        with gzip.open(path, "rt", encoding="utf-8") as fp:
            for line in fp:
                row = json.loads(line)
                methods = groups.setdefault(row["condition"], {}).setdefault(row["seed"], {})
                if row["method"] in methods:
                    raise ValueError("duplicate episode")
                methods[row["method"]] = row
    for condition in ("nominal", "disturbed"):
        print(json.dumps(summarize(condition, groups[condition]), allow_nan=False))


if __name__ == "__main__":
    main()
