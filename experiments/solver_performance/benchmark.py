"""Matched, serial end-to-end timing for the reference and accelerated prefix solvers."""
import argparse
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMIT = "6efd35e2b468b1e4e07f1c177b15129a9d56516f"
METHODS = ("reference", "fast")
THREADS = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")


@dataclass
class Fixture:
    group: str
    key: str
    model: object
    jac: object
    args: tuple
    passes: int
    wrap: list


def get_fixtures(ddp, bounded, dock):
    from systems import make_quadrotor
    from quadrotor_derivatives import quad_jacobian
    cfg = make_quadrotor()
    plant, Q, terminal = cfg[0], cfg[4], cfg[6]

    def model(x, q):
        return plant(x, bounded.MIX @ bounded.forces(q))

    def jac(f, X, U):
        AA, BB = [], []
        for x, q in zip(X, U):
            A, B = quad_jacobian(x, bounded.MIX @ bounded.forces(q), bounded.DT)
            AA.append(A)
            BB.append((B @ bounded.MIX) * (bounded.MID * (1 - np.tanh(q)**2)))
        return AA, BB

    source = ROOT/"experiments/bounded_quad/data/runs.jsonl"
    originals = {}
    for line in source.read_text().splitlines():
        row = json.loads(line)
        if row["method"] == "QR_prefix" and row["rep"] == 0:
            originals[row["case"]] = row["x0"]
    frames = []
    for key, x in bounded.cases().items():
        assert np.array_equal(originals[key], x)
        args = (x, bounded.GOAL, np.zeros(4), Q, bounded.R, terminal, bounded.PRICE,
                bounded.N, bounded.HMIN, bounded.N)
        frames.append(Fixture("flight", key, model, jac, args, bounded.PASSES, bounded.WRAP))
    assert len(frames) == len(originals) == 8
    dock_queries = []
    path = ROOT/"experiments/deadline_docking/data/sensitivity/instant.jsonl.gz"
    with gzip.open(path, "rt") as inp:
        for line in inp:
            row = json.loads(line)
            if row["method"] != "QR_full" or row["condition"] != "disturbed":
                continue
            assert row["instant"] and row["seed"] in range(100,112)
            for i in (0,6,12,18):
                obs = np.array(row["plans"][i]["observation"])
                args = (obs, dock.GOAL, dock.ZERO_INPUT, dock.Q, dock.R, dock.QF,
                        dock.TIME_COST, 160, dock.HMIN, 160)
                key = f"{row['seed']}_{i:02d}"
                dock_queries.append(Fixture("docking", key, dock.model, ddp.linearize_trajectory,
                                            args, 2, [2]))
    assert len(dock_queries) == len(set(f.key for f in dock_queries)) == 48
    return frames, sorted(dock_queries, key=lambda f:f.key)


def replay(f, plan, bounded, physical):
    from utils import as_terminal_weight
    x0, goal, uref, Q, R, qt, price, *_ = f.args
    t = int(plan["T_star"])
    X, U = np.asarray(plan["X"][:t+1]), np.asarray(plan["U"][:t])
    state = x0.copy()
    states = [state]
    if f.group == "flight":
        motor = bounded.forces(U)
        wrench = motor @ bounded.MIX.T
        within = np.all(motor>=0.) and np.all(motor<=bounded.MAX_MOTOR)
        for w in wrench:
            state = physical(state, w)
            states.append(state)
        limits = dict(min_motor_N=np.min(motor), max_motor_N=np.max(motor))
    else:
        # Independent vectorized command map and scalar integration of the Euler planner.
        drive = 2*np.tanh(U[:,0]/2)
        rate = 1.5*np.tanh(U[:,1]/1.5)
        within = np.max(abs(drive))<=2. and np.max(abs(rate))<=1.5
        for a, r in zip(drive, rate):
            x, y, yaw, v = state
            state = np.array([x+.1*v*np.cos(yaw), y+.1*v*np.sin(yaw), yaw+.1*r, v+.1*(a-.1*v)])
            states.append(state)
        limits = dict(max_abs_accel=np.max(abs(drive)), max_abs_yaw_rate=np.max(abs(rate)))
    states = np.asarray(states)
    e = states-goal
    e[:,f.wrap] = (e[:,f.wrap]+np.pi)%(2*np.pi)-np.pi
    du = U-uref
    J = .5*(np.sum((e[:-1]@Q)*e[:-1]) + np.sum((du@R)*du)
            + e[-1]@as_terminal_weight(qt,len(x0))@e[-1]) + price*t
    rx = float(np.max(np.abs(states-X)))
    return dict(T=t, scanned=list(map(int,plan["scanned"])), attempted=list(map(int,plan["attempted_horizons"])),
                accepted=list(map(int,plan["T_hist"])), cost=float(J), replay_state_error=rx,
                within_actuator_bounds=bool(within), **limits, X=X.tolist(), U=U.tolist())


def attempt(f, solver, method, rep, slot, ddp, bounded, physical):
    counted = {"calls":0,"stages":0}
    def F(x, u):
        counted["calls"] += 1
        return f.model(x, u)
    def jac(model, X, U):
        counted["stages"] += len(U)
        return f.jac(model, X, U)
    row = dict(group=f.group, case=f.key, method=method, rep=rep, slot=slot, x0=f.args[0].tolist())
    with patch.object(ddp,"linearize_trajectory",jac):
        wall, cpu = time.perf_counter_ns(), time.process_time_ns()
        try:
            plan = solver(F, *f.args, max_iter=f.passes-1, wrap_idx=f.wrap, stopping="prefix")
        except Exception as exc:
            row["solver_error"] = repr(exc)
            plan = None
        row["cpu_ns"] = time.process_time_ns()-cpu
        row["wall_ns"] = time.perf_counter_ns()-wall
    row.update(counted)
    if plan is not None:
        try:
            row.update(replay(f,plan,bounded,physical))
        except Exception as exc:
            row["validation_error"] = repr(exc)
    return row


def local_audit(fixtures, qb, fast, ddp):
    """Materialize each reference outer model only during the separate offline audit."""
    from prefix_lqr import search as reference_search
    rows = []
    for f in fixtures:
        current = []
        def checked(x0, stages, lo, price, stopping):
            z = list(stages)
            full = reference_search(x0,z,lo,price,stopping="off")
            ref = reference_search(x0,z,lo,price,stopping="prefix")
            alt = fast.search(x0,z,lo,price,stopping="prefix")
            result = dict(group=f.group,case=f.key,outer=len(current)+1,N=len(z),T_full=int(full.horizon),
                          J_full=full.cost,T_ref=int(ref.horizon),K_ref=int(ref.scanned),J_ref=ref.cost,
                          LB_ref=ref.future_lower_bound,T_fast=int(alt.horizon),K_fast=int(alt.scanned),
                          J_fast=alt.cost,LB_fast=alt.future_lower_bound)
            match = ref.horizon==alt.horizon==full.horizon and ref.scanned==alt.scanned
            for s in (ref,alt):
                margin=1e-11*max(1.,abs(s.cost),abs(s.future_lower_bound))
                match = match and (s.scanned==len(z) or s.future_lower_bound>s.cost+margin)
                match = match and abs(s.cost-full.cost)<=1e-8*max(1.,abs(full.cost))
            match = match and abs(ref.future_lower_bound-alt.future_lower_bound)<=1e-8*max(1.,abs(ref.future_lower_bound))
            result["verified"]=bool(match)
            current.append(result)
            return ref
        try:
            with patch.object(qb,"search",checked),patch.object(ddp,"linearize_trajectory",f.jac):
                qb.solve_prefix(f.model,*f.args,max_iter=f.passes-1,wrap_idx=f.wrap)
            assert len(current)==f.passes
        except Exception as exc:
            current.append(dict(group=f.group,case=f.key,error=repr(exc),verified=False))
        rows.extend(current)
    return rows


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hop", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists(): p.error("Choose a fresh output directory.")
    if any(os.environ.get(k)!="1" for k in THREADS): p.error("Set all three BLAS/OMP variables to 1 before Python starts.")
    if sys.flags.optimize: p.error("Assertions must remain enabled.")
    if subprocess.check_output(["git","-C",str(args.hop),"rev-parse","HEAD"],text=True).strip()!=COMMIT:
        p.error("The HOP checkout is not at the pinned revision.")
    sys.path[:0] = [str(args.hop.resolve()),str(ROOT/"reproduction"),
                    str(ROOT/"experiments/bounded_quad"),str(ROOT/"experiments/closed_loop")]
    import ddp
    import bounded_quad
    from summarize import physical
    import docking_mpc
    import prefix_fast
    import quadrotor_benchmark as qb
    from summarize_performance import summarize_files
    import scipy
    flight, docking = get_fixtures(ddp,bounded_quad,docking_mpc)
    methods={"reference":qb.solve_prefix,"fast":qb.solve_prefix_fast}
    args.out.mkdir(parents=True)
    start=time.monotonic()
    versions=(
        "reproduction/prefix_lqr.py","reproduction/prefix_fast.py","reproduction/forward_prefix.py","reproduction/quadrotor_benchmark.py",
        "experiments/bounded_quad/data/runs.jsonl","experiments/deadline_docking/data/sensitivity/instant.jsonl.gz",
        "experiments/solver_performance/benchmark.py")
    versions+=tuple(str(p.relative_to(ROOT)) for p in (ROOT/"reproduction").glob("*fast*.py")
                    if str(p.relative_to(ROOT)) not in versions)
    meta=dict(utc_start=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),platform=platform.platform(),python=sys.version.split()[0],
              numpy=np.__version__,scipy=scipy.__version__,threads={k:os.environ[k] for k in THREADS},HOP=COMMIT,
              load_start=os.getloadavg(),load_after_round={},sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in versions})
    def write_meta():
        (args.out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    write_meta()
    with gzip.open(args.out/"attempts.jsonl.gz","wt",compresslevel=3) as out:
        for fixtures in (flight,docking):
            group=fixtures[0].group
            for name in METHODS:
                warm=attempt(fixtures[0],methods[name],name,-1,-1,ddp,bounded_quad,physical)
                meta.setdefault("warmup",{})[group+"_"+name]=warm.get("solver_error") or warm.get("validation_error")
            for rep in range(3):
                for i,f in enumerate(fixtures):
                    order=METHODS if (i+rep)%2==0 else METHODS[::-1]
                    for slot,name in enumerate(order):
                        row=attempt(f,methods[name],name,rep,slot,ddp,bounded_quad,physical)
                        out.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
                out.flush()
                meta["load_after_round"][f"{group}_{rep}"]=os.getloadavg()
                write_meta()
                print(f"Completed {group} timing round {rep+1}/3",flush=True)
    meta["timing_elapsed_seconds"]=time.monotonic()-start
    write_meta()
    print("Timing finished; starting independent local-model checks",flush=True)
    rows=local_audit(flight+docking,qb,prefix_fast,ddp)
    write_csv(args.out/"local_audit.csv",rows)
    summarize_files(args.out)
    print("Local models and end-to-end pairs summarized",flush=True)


if __name__=="__main__":
    main()
