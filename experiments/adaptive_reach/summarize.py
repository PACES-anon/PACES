"""Summarize balanced request timings and count all recorded comparisons."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from experiments.multistep_reach import inputs
from experiments.multistep_reach.run import input_key


def read_csv(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def quant(values, percentile=50):
    return float(np.percentile(values, percentile))


def summarize(data, out):
    protocol = json.loads((data/"protocol.json").read_text())
    rows = read_csv(data/"requests.csv")
    records = defaultdict(lambda: defaultdict(list))
    for row in rows:
        records[row["case"]][row["method"]].append(row)
    methods = protocol["methods"]
    repeats = protocol["repeats"]
    bank = {c.name:c for _, c in inputs.load(data/"inputs.npz")}
    if records.keys() != bank.keys() or len(records) != protocol["inputs"]:
        raise ValueError("Reported and archived input sets differ")
    cases = []
    required_slots = sorted(list(range(1,len(methods)+1))*(repeats//len(methods)))
    for name, by_method in sorted(records.items()):
        if set(methods) != set(by_method):
            raise ValueError(f"Incomplete methods at {name}")
        entry = {"case":name,"group":by_method["full"][0]["group"]}
        expected_hash = input_key(bank[name])
        for method in methods:
            trials = by_method[method]
            if any(t["input_sha256"] != expected_hash for t in trials):
                raise ValueError(f"Timing row does not match the frozen observation at {name}")
            if (len(trials) != repeats or sorted(int(t["slot"]) for t in trials) != required_slots
                    or len({int(t["repeat"]) for t in trials}) != repeats):
                raise ValueError(f"Unbalanced timings at {name}, {method}")
            errors = np.array([[float(t[k]) for k in ("J_error","queue_max_abs","violation")]
                               for t in trials])
            if not np.isfinite(errors).all() or np.abs(errors).max() > 1e-9:
                raise ValueError(f"Solution disagreement at {name}, {method}")
            for k in ("K", "T", "enabled"):
                values = {int(t[k]) for t in trials}
                if len(values) != 1:
                    raise ValueError(f"Unstable {k} at {name}, {method}")
                entry[f"{method}_{k}"] = values.pop()
            for k in ("latency_ms","bound_ms","gate_ms"):
                entry[f"{method}_{k}"] = quant([float(t[k]) for t in trials])
            if any(float(t["cache_build_ms"])!=0 for t in trials):
                raise ValueError(f"Unexpected cold build in a warm rotation at {name}")
        if len({entry[f"{m}_T"] for m in methods}) != 1:
            raise ValueError(f"Different horizons at {name}")
        cases.append(entry)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"paired.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=cases[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    summary = {}
    for group in ("flight","dock","moving","all"):
        batch = [c for c in cases if group=="all" or c["group"]==group]
        summary[group] = stats = {"inputs":len(batch), "enabled":sum(c["adaptive_enabled"] for c in batch)}
        for m in methods:
            deltas = [c["paces_latency_ms"]-c[m+"_latency_ms"] for c in batch]
            times = [c[m+"_latency_ms"] for c in batch]
            raw = [float(t["latency_ms"]) for c in batch for t in records[c["case"]][m]]
            vals = dict(total_K=sum(c[m+"_K"] for c in batch), p50_ms=quant(times),p95_ms=quant(times,95),
                        raw_p95_ms=quant(raw,95), faster_inputs=sum(x>0 for x in deltas),
                        paired_saving_ms=quant(deltas), bound_ms=quant([c[m+"_bound_ms"] for c in batch]))
            if group in ("dock","flight") and m == "adaptive":
                clusters = defaultdict(list)
                for c,v in zip(batch,deltas):
                    clusters[bank[c["case"]].x0.tobytes()].append(v)
                pairs = np.asarray(list(clusters.values()))
                if pairs.shape != (len(batch)//2,2):
                    raise ValueError("Each physical start must have both actuator/price settings")
                rng = np.random.default_rng(1192)
                draws = pairs[rng.integers(len(pairs), size=(10000,len(pairs)))]
                lo, hi = np.percentile(np.median(draws,axis=(1,2)),[2.5,97.5])
                vals["paired_saving_ci95_ms"] = [float(lo),float(hi)]
            stats[m] = vals
        stats["cached_vs_uncached_bound_ms"] = quant([c["uncached_bound_ms"]-c["always_bound_ms"] for c in batch])
        stats["cached_vs_uncached_latency_ms"] = quant([c["uncached_latency_ms"]-c["always_latency_ms"] for c in batch])
        stats["gate_median_us"] = 1000*quant([c["adaptive_gate_ms"] for c in batch])
    cold = read_csv(data/"cold.csv")
    summary["cold"] = {state:{
        k:quant([float(v[k]) for v in cold if v["state"]==state])
        for k in ("qp_setup_ms","cache_build_ms","bound_ms","latency_ms")} for state in ("first","warm")}
    summary["checks"] = {"requests":len(rows), "max_queue_error":max(float(r["queue_max_abs"]) for r in rows),
                         "max_objective_error":max(float(r["J_error"]) for r in rows),
                         "max_violation":max(float(r["violation"]) for r in rows)}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.data, args.out)
