"""Replay candidate counts with an actuator-free LQR bound and component ablations.

Every incumbent comes from the archived constrained full scan. This comparison
uses the entire stationary model and records stage counts, without timing it.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from . import inputs
from .common import FreePrefix, ReachFloor
from .run import input_key, write_csv


def relaxed_values(case):
    """Unconstrained finite-horizon optimum for every T from zero to the cap."""
    P = np.diag(case.qf)
    Q, R = np.diag(case.q), np.diag(case.r)
    A, B, x = case.A, case.B, case.x0
    values = [.5 * x @ P @ x]
    for t in range(1, case.cap + 1):
        gain = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        closed = A - B @ gain
        P = Q + closed.T @ P @ closed + gain.T @ R @ gain
        P = (P + P.T) / 2
        values.append(.5 * x @ P @ x + case.price*t)
    return np.asarray(values)


def replay(case, platform, trace, requests):
    keys = {trace["input_sha256"], *(r["input_sha256"] for r in requests)}
    if keys != {input_key(case)}:
        raise ValueError(f"{case.name}: the archived inputs differ from this model")
    costs = {int(t): value for t, value in trace["full"].items()}
    if set(costs) != set(range(case.first, case.cap+1)):
        raise ValueError(f"{case.name}: missing constrained full-scan values")
    winner = min(sorted(costs), key=costs.get)
    if {int(r["T"]) for r in requests} != {winner}:
        raise ValueError(f"{case.name}: the archive contains different selected horizons")
    relaxed = relaxed_values(case)
    for t, cost in costs.items():
        if relaxed[t] > cost + 1e-9 * max(1., abs(cost)):
            raise ValueError(f"{case.name}: unconstrained value exceeds the constrained cost at {t}")
    suffix = np.minimum.accumulate(relaxed[::-1])[::-1]
    prefix = FreePrefix(case)
    reach = ReachFloor(case, platform.envelope, include_actuators=False)
    policies = ("paces", "boxes", "projected", "geometry", "reach", "unconstrained", "both")
    stopped = dict.fromkeys(policies, case.cap)
    request_methods = {r["method"] for r in requests}
    recorded_bounds = {method: {int(t): value for t, value in curve.items()}
                       for method, curve in trace["bounds"].items()}
    for method, curve in recorded_bounds.items():
        last, = {int(r["K"]) for r in requests if r["method"] == method}
        if set(curve) != set(range(case.first, min(last+1, case.cap))):
            raise ValueError(f"{case.name}: incomplete archived {method} bound through its stop")
    best = np.inf
    for t in range(1, case.cap):
        prefix.advance(case)
        reach.update(t, prefix.free)
        if t < case.first:
            continue
        best = min(best, costs[t])
        threshold = best + 1e-7 * max(1., abs(best))
        paces = prefix.free + (t+1)*case.price
        absolute = max(paces, reach.excess + reach.tail[t+1])
        projected = max(paces, reach.projected.lower(t, prefix.mean, prefix.root @ prefix.root.T,
                                                      prefix.free))
        geometry = max(absolute, projected)
        # The live algorithm records a bound through its own stopping stage.
        # The union always stops by then, so later empirical bounds are unnecessary.
        reported = recorded_bounds["reach"].get(t, -np.inf)
        candidates = {"paces": paces, "boxes": absolute, "projected": projected, "geometry": geometry,
                      "reach": reported, "unconstrained": suffix[t+1], "both": max(reported, suffix[t+1])}
        full_minimum = min(costs[k] for k in range(t+1, case.cap+1))
        for name, lower in candidates.items():
            if lower > full_minimum + 1e-8 * max(1., abs(full_minimum)):
                raise ValueError(f"{case.name}: {name} exceeds the full-scan suffix at {t}")
            if stopped[name] == case.cap and lower > threshold:
                stopped[name] = t
    checks = [("paces", "paces"), ("reach", "reach"),
              ("geometry" if "geometry" in request_methods else "reach", "geometry")]
    if "relaxed" in request_methods:
        checks.append(("relaxed", "unconstrained"))
    for policy, rule in checks:
        if {int(r["K"]) for r in requests if r["method"] == policy} != {stopped[rule]}:
            raise ValueError(f"{case.name}: replayed {policy} stop differs from measured stop")
    if stopped["both"] != min(stopped["reach"], stopped["unconstrained"]):
        raise ValueError(f"{case.name}: union did not stop at the first available certificate")
    if min(stopped.values()) < winner:
        raise ValueError(f"{case.name}: a replay stopped before the winning horizon")
    group, = {r["group"] for r in requests}
    return dict(case=case.name, group=group, full_T=winner, full_K=case.cap,
                **{f"{k}_K": v for k, v in stopped.items()})


def run(data, out):
    traces = json.loads((data/"traces.json").read_text())
    requests = defaultdict(list)
    with (data/"requests.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            requests[row["case"]].append(row)
    pairs = inputs.load(data/"inputs.npz") if (data/"inputs.npz").exists() else inputs.live_cases()
    by_name = {case.name: (case, platform) for platform, case in pairs}
    if requests.keys() != traces.keys() or not requests.keys() <= by_name.keys():
        raise ValueError("unmatched input keys in paired archive")
    rows = [replay(*by_name[key], traces[key], requests[key]) for key in sorted(traces)]
    summary = {}
    for group in ("all", "flight", "scout", "dock", "moving"):
        batch = [row for row in rows if group in ("all", row["group"])
                 or (group == "scout" and row["group"] in ("dock", "moving"))]
        if not batch:
            continue
        columns = sorted(k for k in batch[0] if k.endswith("_K"))
        summary[group] = dict(
            inputs=len(batch),
            stages={k.removesuffix("_K"): sum(r[k] for r in batch) for k in columns},
            reach_earlier_than_unconstrained=sum(r["reach_K"] < r["unconstrained_K"] for r in batch),
            reach_equal_to_unconstrained=sum(r["reach_K"] == r["unconstrained_K"] for r in batch),
            reach_later_than_unconstrained=sum(r["reach_K"] > r["unconstrained_K"] for r in batch),
            stages_saved_by_adding_reach=sum(r["unconstrained_K"] - r["both_K"] for r in batch),
            stages_saved_by_adding_relaxation=sum(r["reach_K"] - r["both_K"] for r in batch),
        )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"ablation.csv", rows)
    (out/"ablation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.out), indent=2))
