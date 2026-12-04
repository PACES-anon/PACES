"""Independent deadline-coupled rollouts for a sampled-data simulated dock.

Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1.
python run_deadline.py --hop /path/to/tutorial --out data/episodes.jsonl.gz
"""
import argparse
from functools import partial
import gzip
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
STEP_NS = 100_000_000
PERIOD_NS = 2*STEP_NS
COMMIT = "6efd35e2b468b1e4e07f1c177b15129a9d56516f"
METHODS = ("HOP", "QR_full", "QR_time", "QR_prefix", "Fixed12", "Fixed30")
ZERO = np.zeros(2)
STATE_WEIGHTS = np.array([3.,3.,.6,.4])
INPUT_WEIGHTS = np.array([.08,.06])
TERMINAL_WEIGHTS = np.array([45.,45.,10.,8.])


def integrate(x, u, seconds, disturbed, slip):
    """Exact held-input flow for the continuous plant; slip is fixed per 0.1 s."""
    r = 1.5*math.tanh(u[1]/1.5) * (1.08 if disturbed else 1.)
    acceleration = 2*math.tanh(u[0]/2) * (.9 if disturbed else 1.)
    drag = .23 if disturbed else .10
    slip = slip if disturbed else 0.
    eq_speed = acceleration/drag
    rot = complex(0.,r)
    angular = seconds if abs(r) < 1e-13 else np.expm1(rot*seconds)/rot
    damped = np.expm1((rot-drag)*seconds)/(rot-drag)
    move = complex(math.cos(x[2]),math.sin(x[2]))*((eq_speed+1j*slip)*angular+(x[3]-eq_speed)*damped)
    # expm1 form avoids cancellation for short segments and very large raw commands.
    velocity = x[3] + (eq_speed-x[3])*(-math.expm1(-drag*seconds))
    return np.array([x[0]+move.real,x[1]+move.imag,x[2]+r*seconds,velocity])


def query(solver, model, observation, name, args, count):
    wall_begin = time.perf_counter_ns()
    cpu_begin = time.process_time_ns()
    try:
        result = solver(model, observation, *args, max_iter=1, wrap_idx=[2])
        t = int(result["T_star"])
        u = np.array(result["U"][:t], dtype=float, copy=True)
        if u.shape != (t,2) or t < 3 or not np.isfinite(u).all():
            raise FloatingPointError("invalid candidate control queue")
        error = None
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        result, t, u, error = {}, None, None, repr(exc)
    cpu_ns = time.process_time_ns()-cpu_begin
    wall_ns = time.perf_counter_ns()-wall_begin
    scanned = result.get("scanned", [args[6],args[6]] if name=="HOP" and error is None else [])
    info = dict(wall_ns=wall_ns,wall_ms=wall_ns/1e6,cpu_ns=cpu_ns,cpu_ms=cpu_ns/1e6,
                calls=count[0],scanned=list(map(int,scanned)),T=t,
                accepted_horizons=list(map(int,result.get("T_hist",[]))),
                planned_commands=None if u is None else u.tolist(),error=error)
    return info,u


def episode(seed, disturbed, deadline_ms, name, solver, docking, cycles, instant):
    x0, slips, noise = docking.exogenous(seed)
    x = x0.copy()
    states, plans, segments = [x.tolist()], [], []
    q_cycle, queue, busy_until = None, None, 0
    solver_args = (docking.GOAL,docking.ZERO_INPUT,docking.Q,docking.R,docking.QF,
                   docking.TIME_COST,docking.N,docking.HMIN,docking.N)
    for cycle in range(cycles):
        release = cycle*PERIOD_NS
        z = x + noise[cycle] if disturbed else x.copy()
        record = dict(cycle=cycle,release_ns=release,actual=x.tolist(),observation=z.tolist())
        switch, new_u = None, None
        if release < busy_until:
            record.update(status="busy",busy_until_ns=busy_until,wall_ms=None,cpu_ms=None)
        else:
            count = [0]
            def model(state, u):
                count[0] += 1
                return docking.model(state,u)
            # An estimator sees the observation time even after a busy release.
            # Its update and the optimizer both run inside the request clock.
            timed_solver = partial(solver.solve_at, release*1e-9) if hasattr(solver, "solve_at") else solver
            raw, new_u = query(timed_solver,model,z,name,solver_args,count)
            record.update(raw)
            if getattr(solver, "last_target", None) is not None:
                # Observed diagnostics are serialized after request timing.
                record.update(estimated_slip=solver.slip_speed, planning_goal=solver.last_target)
            latency = 0 if instant else raw["wall_ns"]
            record["effective_latency_ns"] = latency
            busy_until = release+latency
            if raw["error"] is not None:
                record["status"] = "error"
            elif latency > deadline_ms*1_000_000:
                record["status"] = "late"
            else:
                switch = release+latency
                record["status"] = "accepted"
                record["installed_ns"] = switch
        plans.append(record)
        for tick in range(2*cycle,2*cycle+2):
            left, right = tick*STEP_NS,(tick+1)*STEP_NS
            cuts = [left,right]
            if switch is not None and left < switch < right:
                cuts.insert(1,switch)
            for start, end in zip(cuts,cuts[1:]):
                if switch is not None and start >= switch:
                    q_cycle, queue, switch = cycle, new_u, None
                if queue is None:
                    label, idx, u = "initial_zero", None, ZERO
                else:
                    idx = tick-2*q_cycle
                    if idx < len(queue):
                        label, u = "plan", queue[idx]
                    else:
                        label, u = "exhausted_zero", ZERO
                h = (end-start)*1e-9
                x = integrate(x,u,h,disturbed,slips[tick])
                segments.append(dict(start_ns=start,end_ns=end,tick=tick,source=label,
                                     source_cycle=q_cycle,input_index=idx,u=u.tolist(),end_state=x.tolist()))
            states.append(x.tolist())
        # A completion exactly at the release boundary becomes available at the next slot.
        if switch == release+PERIOD_NS:
            q_cycle, queue = cycle,new_u
    traj = np.asarray(states)
    errors = docking.wrapped(traj)
    state_cost = float(.5*np.sum(errors[:-1]**2*STATE_WEIGHTS))
    u_cost = float(sum(.5*np.dot(np.square(s["u"]), INPUT_WEIGHTS)*(s["end_ns"]-s["start_ns"])/STEP_NS for s in segments))
    terminal_cost = float(.5*np.dot(errors[-1]**2,TERMINAL_WEIGHTS))
    time_cost = len(errors[:-1])*docking.TIME_COST
    statuses = [p["status"] for p in plans]
    pos, yaw, vel = float(np.linalg.norm(errors[-1,:2])), float(abs(errors[-1,2])), float(abs(errors[-1,3]))
    outcome = dict(seed=seed,condition="disturbed" if disturbed else "nominal",method=name,
                   deadline_ms=deadline_ms,instant=instant,cycles=cycles,x0=x0.tolist(),
                   true_cost=state_cost+u_cost+terminal_cost+time_cost,state_cost=state_cost,
                   command_cost=u_cost,terminal_cost=terminal_cost,time_cost=time_cost,
                   pos_error=pos,yaw_error=yaw,speed_error=vel,
                   success=(pos<=.12 and yaw<=.15 and vel<=.15 and "error" not in statuses),
                   misses=statuses.count("late"),busy_skips=statuses.count("busy"),
                   failures=statuses.count("error"),accepted=statuses.count("accepted"),
                   zero_initial_s=sum((s["end_ns"]-s["start_ns"])*1e-9 for s in segments if s["source"]=="initial_zero"),
                   zero_exhausted_s=sum((s["end_ns"]-s["start_ns"])*1e-9 for s in segments if s["source"]=="exhausted_zero"),
                   slip_trace=slips[:2*cycles].tolist() if disturbed else [0.]*(2*cycles),
                   plans=plans,segments=segments,states=states)
    return outcome


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hop",type=Path,required=True)
    ap.add_argument("--paper-root",type=Path,default=HERE.parents[1])
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--seed-first",type=int,default=100)
    ap.add_argument("--seeds",type=int,default=12)
    ap.add_argument("--cycles",type=int,default=24)
    ap.add_argument("--cap",type=int,choices=(40,160),default=40)
    ap.add_argument("--budgets",type=int,nargs="+",choices=(50,100,200),default=[50,100,200])
    ap.add_argument("--methods",nargs="+",choices=(*METHODS,"QR_prefix_fast","QR_prefix_v2","QR_prefix_v3"),default=list(METHODS))
    ap.add_argument("--conditions",nargs="+",choices=("nominal","disturbed"),default=["nominal","disturbed"])
    ap.add_argument("--instant",action="store_true",help="Separate matched latency-free control campaign")
    args=ap.parse_args()
    if not (1<=args.cycles<=24) or args.seeds<1 or args.out.exists():
        ap.error("require 1–24 cycles, positive seeds and a fresh output path")
    hop=args.hop.resolve()
    commit=subprocess.check_output(["git","-C",str(hop),"rev-parse","HEAD"],text=True).strip()
    if commit!=COMMIT: raise ValueError(f"Expected HOP commit {COMMIT}, got {commit}")
    sys.path[:0]=[str(hop),str(args.paper_root/"reproduction"),str(args.paper_root/"experiments"/"closed_loop")]
    from ddp import solve_hop
    from quadrotor_benchmark import solve_prefix
    import docking_mpc as docking
    docking.N=args.cap
    from fixed_ilqr import solve_fixed
    solvers=dict(HOP=solve_hop,QR_full=partial(solve_prefix,stopping="off"),
                 QR_time=partial(solve_prefix,stopping="time"),QR_prefix=partial(solve_prefix,stopping="prefix"),
                 Fixed12=partial(solve_fixed,horizon=12),Fixed30=partial(solve_fixed,horizon=30))
    if "QR_prefix_fast" in args.methods:
        # Load the numerical kernels before starting the request clock.
        import forward_prefix
        import prefix_fast
        from quadrotor_benchmark import solve_prefix_fast
        solvers["QR_prefix_fast"] = solve_prefix_fast
    if "QR_prefix_v2" in args.methods:
        from prefix_v2 import solve_prefix_v2
        solvers["QR_prefix_v2"] = solve_prefix_v2
    if "QR_prefix_v3" in args.methods:
        from prefix_v3 import solve_prefix_v3, prepare_native
        if not prepare_native(args.paper_root / "build" / "native"):
            raise RuntimeError("The v3 timing protocol requires its prepared native kernel")
        solvers["QR_prefix_v3"] = solve_prefix_v3
    np.testing.assert_array_equal(np.diag(docking.Q),STATE_WEIGHTS)
    np.testing.assert_array_equal(np.diag(docking.R),INPUT_WEIGHTS)
    np.testing.assert_array_equal(np.diag(docking.QF),TERMINAL_WEIGHTS)
    threads={k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS")}
    if any(v!="1" for v in threads.values()): raise ValueError("Set each BLAS threading variable to 1")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    def save_meta():
        meta["load_end"]=list(os.getloadavg()); meta["elapsed_s"]=time.monotonic()-start
        args.out.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    start=time.monotonic()
    meta=dict(commit=commit,python=sys.version,numpy=np.__version__,platform=platform.platform(),
              cpu=platform.processor() or platform.machine(),
              threads=threads,utc_start=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),load_start=list(os.getloadavg()),
              cap=args.cap,seeds=args.seeds,seed_first=args.seed_first,methods=args.methods,budgets=args.budgets,cycles=args.cycles,
              instant=args.instant,conditions=args.conditions,completed_seed=[],load_by_seed={})
    if "QR_prefix_v3" in args.methods:
        meta["v3_native_prepared"] = True
    save_meta()
    # Prime imports and BLAS paths outside all recorded episodes. Warm-ups never change controllers' states.
    for name in args.methods:
        episode(999,False,200,name,solvers[name],docking,1,args.instant)
    for s in range(args.seeds):
        seed=args.seed_first+s
        conds=args.conditions if s%2==0 else args.conditions[::-1]
        for ci,cond in enumerate(conds):
            n_b=len(args.budgets)
            rot=(s+ci)%n_b
            budgets=args.budgets[rot:]+args.budgets[:rot]
            for bi,d in enumerate(budgets):
                offset=(s+ci+bi)%len(args.methods)
                for name in args.methods[offset:]+args.methods[:offset]:
                    row=episode(seed,cond=="disturbed",d,name,solvers[name],docking,args.cycles,args.instant)
                    # Each member is independently closed so completed episodes are readable after an interruption.
                    with gzip.open(args.out,"at",encoding="utf-8",compresslevel=3) as f:
                        f.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        meta["completed_seed"].append(seed)
        meta["load_by_seed"][str(seed)]=list(os.getloadavg())
        save_meta()
        print(f"seed {seed} finished, elapsed {meta['elapsed_s']:.1f} s, system load {meta['load_end']}",flush=True)
    save_meta()


if __name__=="__main__":
    main()
