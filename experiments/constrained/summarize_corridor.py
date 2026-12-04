"""Reconstruct all 160 policy rows from the original and tightened QP catalogue."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def read(folder, name):
    with (folder / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def replay(lookup, w, mode):
    incumbent, T, n, skipped = math.inf, None, 0, 0
    for t in range(15, 71):
        r = lookup[t]
        if mode in ("individual", "both") and float(r["relaxed_terminal"]) + w*t > incumbent + 1e-8:
            skipped += 1
        else:
            n += 1
            cost = float(r["feasible"]) + w*t
            if cost < incumbent:
                incumbent, T = cost, t
        if mode in ("time", "tail", "both"):
            lower = (t+1)*w + (0 if mode == "time" else float(r["free"]))
            if lower > incumbent + 1e-8:
                break
    return T, incumbent, n, t, skipped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    d = p.parse_args().data
    catalogue, policies, live = (read(d,name) for name in ("qp_catalogue","policies","live"))
    models, cells, results = {}, set(), {}
    max_gap = max_violation = max_relaxation_excess = 0.0
    for r in catalogue:
        model = models.setdefault((int(r["seed"]), float(r["limit"])), {})
        t = int(r["t"])
        assert t not in model
        model[t] = r
        if math.isfinite(float(r["reference"])):
            max_relaxation_excess = max(max_relaxation_excess, float(r["relaxed_terminal"])-float(r["reference"]))
        if math.isfinite(float(r["feasible"])):
            max_violation = max(max_violation, float(r["incumbent_violation"]))
    assert len(models) == 16 and all(set(m)==set(range(15,71)) for m in models.values())
    mismatch = 0
    for r in policies:
        seed, limit, w, mode = int(r["seed"]), float(r["limit"]), float(r["w"]), r["policy"]
        key = (seed, limit, w, mode)
        assert key not in cells
        cells.add(key)
        model = models[seed,limit]
        ref_J, ref_T = min((float(rr["reference"]) + w*t,t) for t,rr in model.items())
        T,J,calls,last,skips = replay(model,w,mode)
        assert (T,calls,last,skips) == tuple(int(r[k]) for k in ("T","QPs","last_stage","individual_skips"))
        assert abs(J-float(r["J"])) <= 1e-11 and ref_T == int(r["ref_T"])
        assert abs(ref_J-float(r["ref_J"])) <= 1e-11 and J >= ref_J-1e-7
        max_gap = max(max_gap, J-ref_J)
        mismatch += int(T!=ref_T)
        results[key] = calls
    assert len(cells) == 160
    for r in live:
        key = (9100, float(r["limit"]), float(r["w"]), r["mode"])
        assert results[key] == int(r["QPs"])
    assert len(live) == 8

    qps = {}
    for w in (0.01,0.1):
        for policy in ("full","time","tail","individual","both"):
            group = [v for (s,l,ww,m),v in results.items() if ww == w and m == policy]
            qps[f"{w:g}_{policy}"] = {"mean":mean(group), "total":sum(group), "cells":len(group)}
    print(json.dumps({"models":len(models),"catalogue_entries":len(catalogue),
                      "full_grid_QP_solves":2*len(catalogue),"live_qp_solves":sum(int(r["QPs"]) for r in live),
                      "policy_rows":len(policies),"mismatched_horizons_vs_original":mismatch,
                      "max_tightened_vs_original_gap":max_gap,"max_incumbent_violation":max_violation,
                      "max_relaxed_timefixed_excess":max_relaxation_excess,
                      "infeasible_reference_entries":sum(r["outer_status"]=="PrimalInfeasible" for r in catalogue),
                      "group_policy_queries":qps},indent=2))


if __name__ == "__main__":
    main()
