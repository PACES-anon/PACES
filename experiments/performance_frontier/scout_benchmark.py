"""Measure complete Scout observation-to-command calls on one immutable reference."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
from tempfile import TemporaryDirectory
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
import mujoco

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.scout_return_course import run as course
from experiments.scout_return_course.fast_solver import CourseSolver, prepare_native

KEYS = ("py_full", "py_prefix", "native_full", "native_prefix")
FIELDS = ("x", "y", "yaw", "left_m_s", "right_m_s")


def read_observations(data):
    rows = np.genfromtxt(data / "prefix.csv", names=True, delimiter=",")
    ref_queries = np.genfromtxt(data / "prefix_queries.csv", names=True, delimiter=",")
    indices = np.searchsorted(rows["time_s"], ref_queries["time_s"])
    np.testing.assert_allclose(rows["time_s"][indices], ref_queries["time_s"], atol=1e-10, rtol=0)
    return np.column_stack([rows[name][indices] for name in FIELDS])


def check(a, b):
    ra, ua = a
    rb, ub = b
    if (ra.horizon, ra.scanned) != (rb.horizon, rb.scanned):
        raise AssertionError(f"horizon/scan mismatch: {ra} vs {rb}")
    x = np.array([getattr(ra, key)-getattr(rb, key) for key in ("cost", "prefix_cost", "future_lower_bound")])
    y = np.asarray(ua) - ub
    np.testing.assert_allclose(x, 0., atol=1e-9, rtol=0)
    np.testing.assert_allclose(y, 0., atol=1e-9, rtol=0)
    return np.array([np.max(np.abs(x)), np.max(np.abs(y))])


def dump(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def measure(args, build):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Provide an empty output directory")
    t0 = perf_counter_ns()
    if not prepare_native(build):
        raise RuntimeError("No native Scout backend")
    compile_ms = (perf_counter_ns()-t0)/1e6
    states, commands, lap = course.build_reference()
    observations = read_observations(args.observations)
    if len(observations) != lap + round(course.SETTLE_S / course.DT):
        raise ValueError("Observation count does not cover a complete course")
    # Warm code paths only. The measured instances below start with fresh caches.
    for mode in ("prefix", "full"):
        obs = observations[0]
        check(course.solve(obs, states, commands, 0, mode), CourseSolver(states, commands).solve(obs, 0, mode))
    records, setups = [], []
    fallback_calls = {arm: 0 for arm in KEYS if arm.startswith("native")}
    worst = np.zeros(2)
    for r in range(4):
        candidates = {}
        for arm in KEYS:
            if arm.startswith("native"):
                t0 = perf_counter_ns()
                candidates[arm] = CourseSolver(states, commands)
                setups.append(dict(round=r, arm=arm, setup_ms=(perf_counter_ns()-t0)/1e6))
        for k, obs in enumerate(observations):
            result = {}
            for pos in range(4):
                arm = (KEYS[::-1] if args.reverse else KEYS)[(pos+r+k)%4]
                family, mode = arm.split("_")
                if family == "native":
                    solver = candidates[arm]
                    before = solver.jacobians_formed
                    t0 = perf_counter_ns()
                    pair = solver.solve(obs, k, mode)
                    elapsed = perf_counter_ns() - t0
                    formed = solver.jacobians_formed-before
                else:
                    t0 = perf_counter_ns()
                    pair = course.solve(obs, states, commands, k, mode)
                    elapsed = perf_counter_ns() - t0
                    formed = pair[0].scanned
                result[arm] = pair
                plan, target = pair
                records.append(dict(round=r,release=k,slot=pos,arm=arm,ns=elapsed,
                           T=plan.horizon,K=plan.scanned,jacobians=formed,cost=plan.cost,
                           prefix_cost=plan.prefix_cost,bound=plan.future_lower_bound,left=target[0],right=target[1]))
            for mode in ("full", "prefix"):
                worst = np.maximum(worst, check(result["py_"+mode], result["native_"+mode]))
            f,p=result["native_full"],result["native_prefix"]
            assert f[0].horizon == p[0].horizon
            np.testing.assert_allclose(f[1],p[1],atol=1e-9,rtol=0)
        for arm, solver in candidates.items():
            fallback_calls[arm] += solver.fallback_calls
    dump(out / "calls.csv", records)
    dump(out / "setup.csv", setups)
    arms, medians = {}, {}
    for key in KEYS:
        rows = sorted((r for r in records if r["arm"]==key),key=lambda r:(r["round"],r["release"]))
        ms = np.array([r["ns"] for r in rows]).reshape(4,-1)/1e6
        medians[key] = np.median(ms,axis=0)
        arms[key] = dict(p50_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),
                         median_first_ms=float(np.median(ms[:,0])),
                         median_setup_ms=float(np.median([r["setup_ms"] for r in setups if r["arm"]==key])) if key.startswith("native") else 0.,
                         stage_visits_per_lap=sum(r["K"] for r in rows if r["round"]==0),
                         formed_per_lap=sum(r["jacobians"] for r in rows if r["round"]==0))
    comparisons = {}
    for first, second in (("py_prefix","native_prefix"),("native_full","native_prefix"),("py_full","py_prefix")):
        ratios = medians[first] / medians[second]
        comparisons[first+"__"+second] = dict(median_paired_speedup=float(np.median(ratios)),
            wins=int(np.sum(ratios>1)), total=len(ratios))
    # No path replay is timed. Test new observations in nonmonotone order and
    # release an altered observation at the same index to challenge cache reuse.
    checker = CourseSolver(states, commands)
    for k in [lap//2,3,lap-8,lap//2]:
        for delta in ([0.,0.,0.,0.,0.],[.04,-.09,.08,.01,-.01],[-.1,.2,-.15,.01,.04]):
            obs = observations[k]+delta
            for mode in ("prefix","full"):
                worst = np.maximum(worst,check(course.solve(obs,states,commands,k,mode),checker.solve(obs,k,mode)))
    closed = {}
    trajectories = {}
    for arm in ("py_prefix","native_prefix","native_full"):
        mode = arm.split("_")[1]
        candidate = CourseSolver(states,commands) if arm.startswith("native") else None
        def solve(obs, st, cmd, k, mode):
            return candidate.solve(obs,k,mode) if candidate else course.solve(obs,st,cmd,k,mode)
        poses, queries, _ = course.run_controller(args.model, mode, states, commands, lap, solve_step=solve)
        trajectories[arm] = (poses, queries)
        closed[arm] = course.metrics(poses,queries,lap)
        closed[arm]["stage_visits"] = closed[arm].pop("total_stage_jacobians")
        closed[arm]["jacobians_formed"] = candidate.jacobians_formed if candidate else closed[arm]["stage_visits"]
        closed[arm]["native_fallback_calls"] = candidate.fallback_calls if candidate else 0
        closed[arm]["command_replay_max_error"] = course.replay_commands(args.model,states[0],poses,queries)
        dump(out/(arm+"_closed_queries.csv"),queries)
    cross={}
    for arm in ("native_prefix","native_full"):
        pa,qa=trajectories["py_prefix"]; pb,qb=trajectories[arm]
        ax=lambda p: np.array([[r["x"],r["y"]] for r in p])
        cross[arm]=dict(matched_horizons=sum(a["selected_T"]==b["selected_T"] for a,b in zip(qa,qb)),
                        releases=len(qa),max_xy_difference_m=float(np.max(np.linalg.norm(ax(pa)-ax(pb),axis=1))))
    res=dict(arms=arms,comparisons=comparisons,timed_native_fallbacks=fallback_calls,max_same_input_cost_or_bound_abs=float(worst[0]),
             max_same_input_command_abs=float(worst[1]),independent_runs=closed,independent_comparisons=cross,
             fresh_build_and_load_ms=compile_ms,rounds=4,reverse=args.reverse,observations=len(observations),
             platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
             scipy=scipy.__version__,mujoco=mujoco.__version__,model_hash=course.Plant(args.model).manifest["xml_sha256"])
    (out/"summary.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"arms":arms,"comparisons":comparisons,"independent_comparisons":cross},indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--reverse", action="store_true", help="reverse the cyclic arm ordering")
    ap.add_argument("--observations",type=Path,default=ROOT/"experiments/scout_return_course/data")
    ap.add_argument("--out",type=Path,required=True)
    with TemporaryDirectory() as build:
        measure(ap.parse_args(),Path(build))
