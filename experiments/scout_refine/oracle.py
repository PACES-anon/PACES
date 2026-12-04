"""Audit the frozen, refined screen against all 58 horizon QPs on held-out states."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from experiments.scout_turn.closed_loop import make_template  # sets thread counts
from experiments.scout_turn.results import read_episodes, write_csv
from experiments.scout_recovery.planner import RecoveryPrepared
from experiments.scout_refine.search import FastPrepared
import numpy as np


def audit(data, out):
    poses = json.loads(Path(__file__).with_name("starts.json").read_text())["heldout"]
    rows = {r["seed"]: r for r in read_episodes(data)
            if r["mode"] == "both" and r["budget_ms"] == 50 and r["cohort"] == "heldout"}
    if set(rows) != {p["seed"] for p in poses}:
        raise ValueError("Missing held-out start for the 50 ms combined controller")
    template = make_template()
    full, fast = RecoveryPrepared(template), FastPrepared(template)
    per_request, per_horizon = [], []
    domain = set(range(template.first, template.cap + 1))
    for pose in poses:
        row = rows[pose["seed"]]
        for cycle in (0, 20):
            p = row["plans"][cycle]
            key = dict(seed=row["seed"], family=row["family"], cycle=cycle)
            if p["cycle"] != cycle:
                raise ValueError("Incorrect recorded release index")
            if "queue" not in p or "requested_x0" not in p:
                per_request.append(key | dict(checked=False, matched=False, skipped=0))
                continue
            case = replace(template, x0=np.array(p["requested_x0"]))
            exhaustive = full.plan(case, "full")
            screened = fast.plan(case, "screen")
            costs = exhaustive["candidates"]
            if set(costs) != domain or not np.isfinite(list(costs.values())).all():
                raise ValueError("Incomplete exhaustive cost curve")
            solved = screened["candidates"]
            lower = screened["horizon_lowers"]
            if set(lower) != domain or not np.isfinite(list(lower.values())).all():
                raise ValueError("Incomplete screening bounds")
            order = min(domain, key=lambda t: (costs[t], t))
            matched = (p["T"] == exhaustive["T"] == screened["T"] == order
                       and p["J"] == exhaustive["J"] == screened["J"] == costs[order]
                       and np.array_equal(exhaustive["queue"], screened["queue"])
                       and np.array_equal(exhaustive["queue"], p["queue"])
                       and screened["qps"] == len(solved) and screened["T"] in solved)
            for horizon in sorted(domain):
                cost, bound = costs[horizon], lower[horizon]
                visited = horizon in solved
                bound_valid = bound <= cost + 1e-8*max(1., abs(cost))
                exclusion_valid = visited or bound > exhaustive["J"] + screened["guard"]
                candidate_matches = not visited or solved[horizon] == cost
                matched = matched and bound_valid and exclusion_valid and candidate_matches
                per_horizon.append(key | dict(horizon=horizon, exhaustive_cost=cost,
                        lower_bound=bound, visited=visited, bound_valid=bool(bound_valid),
                        exclusion_valid=bool(exclusion_valid), candidate_matches=bool(candidate_matches)))
            per_request.append(key | dict(checked=True, matched=bool(matched), skipped=len(domain-set(solved))))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"oracle_requests.csv", per_request)
    if per_horizon:
        write_csv(out/"oracle_horizons.csv", per_horizon)
    totals = dict(requests=len(per_request), checked=sum(r["checked"] for r in per_request),
                  matched=sum(r["matched"] for r in per_request), horizon_checks=len(per_horizon),
                  excluded_horizons=sum(r["skipped"] for r in per_request),
                  maximum_bound_excess=max((max(0.,r["lower_bound"]-r["exhaustive_cost"])
                                            for r in per_horizon), default=0.))
    (out/"oracle.json").write_text(json.dumps(totals, indent=2)+"\n")
    print(json.dumps(totals))
    if totals["requests"] != 64 or totals["matched"] != 64:
        raise ValueError("Held-out exhaustive audit incomplete or mismatched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.data, args.out)
