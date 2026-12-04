"""Rebuild each executed local problem, exhaust all horizons and replay its optimizer.

This program is run separately from benchmark.py. It uses the NumPy QR
implementation for full / prefix scans and backward Riccati + forward rollout
as a second check on the selected local objective.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.solver_performance.benchmark import COMMIT, get_fixtures, write_csv


def check_model(f, X, U, result):
    from prefix_lqr import Stage, search, recover_trajectory
    from utils import _wrap, as_terminal_weight

    x, goal, ref, Q, R, qt, price, _, lo, hi = f.args
    H, C, L = (np.linalg.cholesky(a).T for a in (Q, as_terminal_weight(qt,len(x)), R))
    errors = [_wrap(row-goal, f.wrap) for row in X]
    stages = []
    for k in range(hi):
        aa, bb = f.jac(f.model, X[k:k+2], U[k:k+1])
        residual = f.model(X[k], U[k])-X[k+1]-bb[0]@(U[k]-ref)
        stages.append(Stage(aa[0],bb[0],residual,H,-H@errors[k],C,-C@errors[k+1],L))

    zero = np.zeros(len(x))
    exhaustive = search(zero, stages, lo, price, stopping="off")
    reference = search(zero, stages, lo, price)
    t, k = result.horizon, result.scanned
    if not lo <= t <= k <= hi:
        raise ValueError(f"Invalid candidate selection T={t}, K={k} outside [{lo}, {hi}]")
    at_k = reference if reference.scanned == k else search(zero, stages[:k], lo, price, stopping="off")
    states, controls = recover_trajectory(zero, stages[:t])
    value = price*t
    for stage, state, control in zip(stages[:t], states, controls):
        y, u = stage.H@state-stage.y, stage.Lr@control
        value += .5*(y@y+u@u)
    terminal = stages[t-1].C@states[-1]-stages[t-1].d
    value += .5*(terminal@terminal)
    deltas = dict(abs_full_cost=abs(exhaustive.cost-result.cost),
                  abs_riccati_cost=abs(value-result.cost),
                  abs_lower_bound=abs(at_k.future_lower_bound-result.future_lower_bound),
                  abs_prefix_cost=abs(at_k.prefix_cost-result.prefix_cost))
    scale = [exhaustive.cost, value, at_k.future_lower_bound, at_k.prefix_cost]
    tolerance_met = all(d <= 1e-8*max(1., abs(s)) for d,s in zip(deltas.values(), scale))
    guard = 1e-11*max(1., abs(result.cost), abs(result.future_lower_bound))
    verified = (exhaustive.scanned == hi and exhaustive.horizon == t and reference.scanned == k
                and tolerance_met and (k==hi or result.future_lower_bound-result.cost > guard))
    return dict(selected=t, reference_selected=exhaustive.horizon, stop=k, reference_stop=reference.scanned,
                candidates_checked=hi-lo+1, cost=result.cost, reference_full_cost=exhaustive.cost,
                riccati_rollout_cost=value, future_lower_bound=result.future_lower_bound,
                reference_bound=at_k.future_lower_bound, verified=bool(verified), **deltas)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="audit first n inputs per group (default: all)")
    args=parser.parse_args()
    if sys.flags.optimize or (args.limit is not None and args.limit < 1):
        parser.error("Use enabled assertions and a positive input count")
    hop=args.hop.resolve()
    revision=subprocess.check_output(["git","-C",hop,"rev-parse","HEAD"],text=True).strip()
    dirty=subprocess.check_output(["git","-C",hop,"status","--porcelain","--untracked-files=no"],text=True)
    if revision!=COMMIT or dirty:
        parser.error("Use a clean HOP checkout at "+COMMIT)
    sys.path[:0]=[str(hop),str(ROOT/"reproduction"),str(ROOT/"experiments/bounded_quad"),
                  str(ROOT/"experiments/closed_loop")]
    import ddp
    import bounded_quad
    import docking_mpc
    import prefix_compiled

    out=args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Select a new or empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="paces-check-") as directory:
        if not prefix_compiled.prepare_native(directory):
            raise RuntimeError("Could not prepare compiled kernels")
        results=[]
        for fixtures in get_fixtures(ddp,bounded_quad,docking_mpc):
            for f in fixtures[:args.limit]:
                local=[]
                def inspect(X,U,result,accepted):
                    local.append(dict(group=f.group, case=f.key, outer=len(local)+1, accepted=bool(accepted),
                                      **check_model(f,X,U,result)))
                with patch.object(ddp,"linearize_trajectory",f.jac):
                    plan=prefix_compiled.solve_prefix_compiled(f.model,*f.args,max_iter=f.passes-1,
                                                               wrap_idx=f.wrap,audit_pass=inspect)
                if ([r["selected"] for r in local] != plan["attempted_horizons"]
                        or [r["stop"] for r in local] != plan["scanned"]
                        or [r["selected"] for r in local if r["accepted"]] != plan["T_hist"]):
                    raise RuntimeError("Audit callbacks disagree with returned plan histories")
                results.extend(local)
            print(f"{fixtures[0].group}: exhaustive local checks complete.", flush=True)
        write_csv(out/"local_models.csv", results)
        report={}
        for group in ("flight","docking"):
            rows=[r for r in results if r["group"]==group]
            report[group]=dict(inputs=len(set(r["case"] for r in rows)),local_models=len(rows),
                               exhaustive_candidates=sum(r["candidates_checked"] for r in rows),
                               verified_models=sum(r["verified"] for r in rows),
                               **{k:max(r[k] for r in rows) for k in
                                  ("abs_full_cost","abs_riccati_cost","abs_lower_bound","abs_prefix_cost")})
        report["forward_dispatch"]=prefix_compiled.backend_counts()
        (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(json.dumps(report,indent=2))
        if not all(r["verified"] for r in results):
            raise SystemExit("Local certificate check failed; inspect local_models.csv")


if __name__=="__main__":
    main()
