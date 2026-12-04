"""Compare all horizon floors with exhaustive solves on 128 frozen held-out requests."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

from experiments.scout_turn.closed_loop import make_template  # configure numerical threads
from experiments.scout_turn.results import read_episodes, write_csv
from experiments.scout_recovery.paired import inspect_queue
from experiments.scout_recovery.planner import RecoveryPrepared
from .affine import AffinePrepared

import numpy as np

CYCLES = (0,20)


def compare_curves(case, recorded, full, screened):
    domain = set(range(case.first,case.cap+1))
    values, bounds, visited = full["candidates"], screened["horizon_lowers"], screened["candidates"]
    if (set(values) != domain or full["qps"] != len(domain)
            or not np.isfinite(list(values.values())).all()):
        raise ValueError("Incomplete exhaustive objective curve")
    if set(bounds) != domain or not np.isfinite(list(bounds.values())).all():
        raise ValueError("Incomplete affine lower-bound curve")
    guard = screened["guard"]
    if not math.isfinite(guard) or guard < 0:
        raise ValueError("Invalid incumbent guard")
    selected = min(domain,key=lambda t:(values[t],t))
    identical = (selected == recorded["T"] == screened["T"] == full["T"]
                 and values[selected] == recorded["J"] == screened["J"] == full["J"]
                 and selected in visited and set(visited) <= domain
                 and len(visited) == screened["qps"]
                 and len(domain) - len(visited) == screened["screened"]
                 and np.array_equal(full["queue"],recorded["queue"])
                 and np.array_equal(full["queue"],screened["queue"]))
    curves = []
    for t in sorted(domain):
        cost, bound = values[t],bounds[t]
        solved = t in visited
        valid = bound <= cost + 1e-8*max(1.,abs(cost))
        excluded = solved or bound > full["J"] + guard
        agrees = not solved or visited[t] == cost
        identical = identical and valid and excluded and agrees
        curves.append(dict(horizon=t, exhaustive_cost=cost,lower_bound=bound,visited=solved,
                           bound_valid=bool(valid),exclusion_valid=bool(excluded),candidate_matches=bool(agrees)))
    return bool(identical),curves


def audit(data,out):
    poses = json.loads(Path(__file__).with_name("starts.json").read_text())["heldout"]
    selected = [r for r in read_episodes(data)
                if r["mode"]=="both" and r["budget_ms"]==50 and r["cohort"]=="heldout"]
    rows = {r["seed"]:r for r in selected}
    if len(rows)!=len(selected) or set(rows)!={s["seed"] for s in poses}:
        raise ValueError("Missing or duplicate 50 ms combined rollout")
    template = make_template()
    solver = RecoveryPrepared(template)
    search = AffinePrepared(template)
    per_request,per_horizon = [],[]
    for start in poses:
        row = rows[start["seed"]]
        if (row["family"],row["start"]) != (start["family"],start["pose"]):
            raise ValueError("Stored pose differs from the frozen start")
        for i in CYCLES:
            p = row["plans"][i]
            key = dict(seed=row["seed"],family=row["family"],cycle=i)
            if p["cycle"] != i:
                raise ValueError("Incorrect recorded release index")
            summary = key | dict(checked=False,matched=False,skipped=0,replay_cost_error=None,
                                 speed_excess=None,command_excess=None,acceleration_excess=None)
            per_request.append(summary)
            if "queue" not in p or "requested_x0" not in p:
                continue
            case = replace(template,x0=np.asarray(p["requested_x0"]))
            full, affine = solver.plan(case,"full"),search.plan(case,"screen")
            same,curves = compare_curves(case,p,full,affine)
            physical = inspect_queue(case,affine)
            for field in ("speed_excess","command_excess","acceleration_excess","replay_cost_error"):
                summary[field] = physical[field]
            queue_ok = (all(physical[k]==0. for k in ("speed_excess","command_excess","acceleration_excess"))
                        and physical["replay_cost_error"]<=1e-8)
            summary.update(checked=True,matched=bool(same and queue_ok),
                           skipped=sum(not c["visited"] for c in curves))
            per_horizon.extend(key | c for c in curves)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"oracle_requests.csv",per_request)
    if per_horizon:
        write_csv(out/"oracle_horizons.csv",per_horizon)
    totals = dict(requests=len(per_request),checked=sum(r["checked"] for r in per_request),
                  matched=sum(r["matched"] for r in per_request),horizon_checks=len(per_horizon),
                  excluded_horizons=sum(r["skipped"] for r in per_request),
                  maximum_bound_excess=max((max(0.,r["lower_bound"]-r["exhaustive_cost"])
                                            for r in per_horizon),default=0.))
    (out/"oracle.json").write_text(json.dumps(totals,indent=2)+"\n")
    print(json.dumps(totals))
    if totals["matched"]!=128 or totals["horizon_checks"]!=7424:
        raise ValueError("Missing request, changed plan, infeasible queue or invalid horizon bound")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    audit(args.data,args.out)
