"""Audit all candidate horizon costs on fixed release observations from the reference controller."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from . import run
from experiments.scout_settle.oracle import compare_curves
from experiments.scout_recovery.paired import inspect_queue
from experiments.scout_recovery.planner import RecoveryPrepared


def audit(data, out):
    manifest, rows = run.load(data)
    template = run.old.prior.make_template()
    solvers = {m:run.search(m,template) for m in run.MODES}
    full_solver = RecoveryPrepared(template)
    requests, costs = [], []
    missing = 0
    for row in rows:
        if (row["cohort"], row["budget_ms"], row["mode"]) != ("primary",50,"affine"):
            continue
        for p in row["plans"]:
            i = p["cycle"]
            if i not in (0,39) and p.get("phase") != "acquire":
                continue
            key = dict(seed=row["seed"],family=row["family"],cycle=i,phase=p.get("phase","unavailable"))
            if "requested_x0" not in p or "queue" not in p:
                requests.append(key | dict(status="missing",T=None,full=None,affine=None,tail=None,
                                           max_bound_excess=None,replay_cost_error=None))
                missing += 1
                continue
            case = replace(template,x0=run.np.array(p["requested_x0"]))
            full = full_solver.plan(case,"full")
            candidates = {}
            curves = {}
            max_cost_error = 0.
            for mode, solver in solvers.items():
                candidate = solver.plan(case,"screen")
                ok, curve = compare_curves(case,p,full,candidate)
                physical = inspect_queue(case,candidate)
                valid = all(physical[k] == 0. for k in ("speed_excess","command_excess","acceleration_excess"))
                if not (ok and valid and physical["replay_cost_error"] <= 1e-8):
                    raise ValueError(f"Exhaustive or physical mismatch {key} {mode}")
                max_cost_error = max(max_cost_error,physical["replay_cost_error"])
                candidates[mode] = candidate["qps"]
                curves[mode] = curve
            worst = 0.
            for a,t in zip(curves["affine"],curves["tail"],strict=True):
                if (a["horizon"],a["exhaustive_cost"]) != (t["horizon"],t["exhaustive_cost"]):
                    raise ValueError("Curve domains differ")
                cost = a["exhaustive_cost"]
                worst = max(worst,a["lower_bound"]-cost,t["lower_bound"]-cost)
                costs.append(key | dict(horizon=t["horizon"],exhaustive_cost=cost,
                    affine_bound=a["lower_bound"],tail_bound=t["lower_bound"],
                    affine_visited=a["visited"],tail_visited=t["visited"]))
            requests.append(key | dict(status="matched",T=full["T"],full=full["qps"],**candidates,
                                       max_bound_excess=worst,replay_cost_error=max_cost_error))
    ok = [r for r in requests if r["status"]=="matched"]
    if not ok or not costs:
        raise ValueError("Empty planned audit")
    out.mkdir(parents=True,exist_ok=True)
    run.write_csv(out/"oracle_requests.csv",requests)
    run.write_csv(out/"oracle_horizons.csv",costs)
    phases = []
    for phase in ("all","acquire","approach","align"):
        items = [r for r in ok if phase == "all" or r["phase"] == phase]
        phases.append(dict(phase=phase,requests=len(items)) |
                      {m:sum(r[m] for r in items) for m in ("full",*run.MODES)})
    run.write_csv(out/"oracle_work.csv",phases)
    result = dict(selected=len(requests),missing=missing,matched=len(ok),checked_horizons=len(costs),
                  maximum_bound_excess=max(r["max_bound_excess"] for r in ok),
                  maximum_recovered_cost_error=max(r["replay_cost_error"] for r in ok),
                  archive_sha256=manifest["archive_sha256"])
    run.json_file(out/"oracle.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    audit(args.data,args.out)
