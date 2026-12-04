"""Measure or independently verify the full-scan/prefix comparison."""
import argparse
import csv
import gzip
import hashlib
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
ROOT = HERE.parents[1]
HOP_SHA = "6efd35e2b468b1e4e07f1c177b15129a9d56516f"
CLOCKS = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
MODES = ("full", "prefix")
SEEDS = range(7300, 7324)
FAMILIES = ("straight", "left", "right", "heading")
RELEASES = 40
BUDGET_NS = 50_000_000
PERIOD_NS = 200_000_000
PLAN_STEP_NS = 100_000_000


def scenario(seed):
    rng = np.random.default_rng(np.random.SeedSequence([20261110, seed]))
    family = FAMILIES[(seed-SEEDS.start) % 4]
    if family == "straight":
        start = [-rng.uniform(1., 1.85), rng.uniform(-.04, .04), rng.uniform(-.06, .06)]
    elif family in ("left", "right"):
        side = 1 if family == "left" else -1
        start = [-rng.uniform(1.2, 1.85), -side*rng.uniform(.25, .65), side*rng.uniform(.10, .55)]
    else:
        start = [rng.uniform(-.035, .035), rng.uniform(-.035, .035),
                 (-1)**((seed-SEEDS.start)//4) * rng.uniform(.70, 1.80)]
    return family, start


def order(seed, batch):
    return MODES if (seed-SEEDS.start+batch-1) % 2 == 0 else MODES[::-1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_hashes(path):
    folder = path if path.is_dir() else path.parent
    assets = [p for p in folder.rglob("*") if p.is_file() and
              p.suffix.lower() in {".xml", ".stl", ".obj", ".dae", ".msh", ".png", ".jpg"}]
    return {str(p.relative_to(folder)):digest(p) for p in sorted(assets)}


def source_hashes(hop):
    paths = [HERE/name for name in ("run.py", "planner.py", "plant.py", "PROTOCOL.md",
                                        "model/prepare.py", "model/source_hashes.json")]
    paths += list((ROOT/"reproduction").glob("*.py"))
    local = {str(p.relative_to(ROOT)):digest(p) for p in paths}
    local.update({"upstream/"+p.name:digest(p) for p in (hop/"utils.py", hop/"ddp.py")})
    return local


def configure(hop):
    sha = subprocess.check_output(["git","-C",str(hop),"rev-parse","HEAD"],text=True).strip()
    if sha != HOP_SHA or sys.flags.optimize:
        raise ValueError("Unoptimized Python and the pinned HOP checkout are required")
    if any(os.environ.get(name)!="1" for name in CLOCKS):
        raise ValueError("Set all numerical thread counts to one before launching")
    sys.path[:0] = [str(ROOT),str(hop),str(HERE)]
    import planner
    from plant import Plant
    return planner, Plant


def request(planner, observation, mode):
    start = time.perf_counter_ns()
    try:
        result = planner.solve(observation, mode)
        horizon = int(result["T_star"])
        raw = np.array(result["U"][:horizon], dtype=float, copy=True)
        physical = np.asarray(planner.commands(raw), dtype=float)
        if not (planner.T_MIN <= horizon <= planner.N and physical.shape == raw.shape == (horizon,2)
                and np.isfinite(raw).all() and np.isfinite(physical).all()
                and (np.abs(physical) <= planner.SPEED_CAP + 1e-12).all()):
            raise ValueError("Invalid timed control queue")
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return dict(wall_ns=time.perf_counter_ns()-start,error=repr(exc))
    wall = time.perf_counter_ns()-start
    return dict(wall_ns=wall, T=horizon, attempts=list(map(int,result["attempted_horizons"])),
                accepted=list(map(int,result["T_hist"])), scanned=list(map(int,result["scanned"])),
                jacobians=int(result["jacobian_evaluations"]), hits=int(result["jacobian_cache_hits"]),
                raw=raw.tolist(), queue=physical.tolist())


def physics_tick(robot):
    tick_ns = round(robot.dt*1e9)
    assert math.isclose(robot.dt,tick_ns/1e9,rel_tol=0,abs_tol=1e-12)
    assert PERIOD_NS % tick_ns == PLAN_STEP_NS % tick_ns == 0
    return tick_ns


def endpoint(robot):
    x = robot.observe()
    pos, yaw = math.hypot(*x[:2]), abs(math.remainder(x[2],2*math.pi))
    speed, yaw_rate = float(robot.body_speed()), abs(float(robot.body_yaw_rate()))
    return dict(position_m=pos,heading_rad=yaw,speed_mps=speed,yaw_rate_radps=yaw_rate)


def successful(end, plans):
    return (end["position_m"] <= .12 and end["heading_rad"] <= .15 and
            end["speed_mps"] <= .15 and end["yaw_rate_radps"] <= .15 and
            all(p["status"] != "error" for p in plans))


def episode(robot, planner, seed, mode):
    family,start = scenario(seed)
    robot.reset(*start)
    tick_ns = physics_tick(robot)
    release_ticks, slot_ticks = PERIOD_NS//tick_ns, PLAN_STEP_NS//tick_ns
    plans, queue, source_tick, busy_until = [], None, 0, 0
    for cycle in range(RELEASES):
        release = cycle*release_ticks
        now_ns = release*tick_ns
        x = np.asarray(robot.observe())
        p = dict(cycle=cycle,observation=x.tolist())
        install = None
        if now_ns < busy_until:
            p["status"]="busy"
        else:
            p.update(request(planner,x,mode))
            busy_until = now_ns + p["wall_ns"]
            if "error" in p:
                p["status"]="error"
            elif p["wall_ns"]>BUDGET_NS:
                p["status"]="late"
            else:
                p["status"]="on_time"
                install = release+(p["wall_ns"]+tick_ns-1)//tick_ns
                p["installed_tick"]=install
        for slot in range(2):
            begin = release+slot*slot_ticks
            end = begin+slot_ticks
            cuts = [begin,end]
            if install is not None and begin < install < end:
                cuts.insert(1,install)
            for left,right in zip(cuts,cuts[1:]):
                if install is not None and left>=install:
                    queue,source_tick,install=p["queue"],release,None
                idx=(left-source_tick)//slot_ticks
                command=queue[idx] if queue is not None and idx<len(queue) else [0.,0.]
                robot.step(command,right-left)
        plans.append(p)
    end=endpoint(robot)
    return dict(seed=seed,family=family,mode=mode,start=start,plans=plans,
                last_observation=robot.observe().tolist(),ending=end,success=successful(end,plans))


def acquire(args):
    import mujoco
    import scipy
    planner, Plant = configure(args.hop)
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    raw=out/f"batch{args.batch}.jsonl.gz"
    meta_file=out/f"batch{args.batch}.meta.json"
    if raw.exists() or meta_file.exists():
        raise FileExistsError("Use a fresh batch destination")
    hashes, assets = source_hashes(args.hop), model_hashes(args.model)
    assert assets and any(name.endswith(".xml") for name in assets)
    meta=dict(batch=args.batch,hop_sha=HOP_SHA,sources=hashes,assets=assets,
              mujoco=mujoco.__version__,numpy=np.__version__,scipy=scipy.__version__,
              python=platform.python_version(),machine=platform.machine(),platform=platform.platform(),
              threads={k:os.environ[k] for k in CLOCKS}, cap=planner.N,min_horizon=planner.T_MIN,
              max_iter=planner.MAX_ITER, deadline_ns=BUDGET_NS, release_period_ns=PERIOD_NS,
              prediction_dt=planner.DT, command_limit_mps=planner.SPEED_CAP,
              complete=False,host_load_before=os.getloadavg())
    if args.batch==2:
        first=json.loads((out/"batch1.meta.json").read_text())
        assert first["complete"] and first["sources"]==hashes and first["assets"]==assets
    robot=Plant(args.model)
    meta["physics_tick_ns"]=physics_tick(robot)
    meta["model_manifest"] = robot.manifest
    meta_file.write_text(json.dumps(meta,indent=2)+"\n")
    for mode in order(SEEDS.start,args.batch):
        robot.reset(-1.,.1,.05)
        warm=request(planner,robot.observe(),mode)
        assert "error" not in warm, warm
    with gzip.open(raw,"wt",compresslevel=3) as stream:
        for seed in SEEDS:
            for mode in order(seed,args.batch):
                row=episode(robot,planner,seed,mode)
                stream.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
            stream.flush()
    assert hashes==source_hashes(args.hop) and assets==model_hashes(args.model)
    meta.update(complete=True,raw_sha=digest(raw),host_load_after=os.getloadavg())
    meta_file.write_text(json.dumps(meta,indent=2)+"\n")


def reproduce_physics(robot, row):
    """Separate event-list scheduler built from logged deliveries and releases."""
    tick=physics_tick(robot)
    slot=PLAN_STEP_NS//tick
    period=PERIOD_NS//tick
    robot.reset(*row["start"])
    steps={}
    for i in range(2*RELEASES):
        steps[i*slot]=None
    busy,installations=0,{}
    for cycle,p in enumerate(row["plans"]):
        release=cycle*PERIOD_NS
        if release<busy:
            assert p["status"]=="busy" and "wall_ns" not in p
            continue
        busy=release+p["wall_ns"]
        status="error" if "error" in p else "late" if p["wall_ns"]>BUDGET_NS else "on_time"
        assert p["status"]==status
        if status=="on_time":
            event=(busy+tick-1)//tick
            assert p["installed_tick"]==event
            installations[event]=(cycle,p["queue"])
            steps[event]=None
    boundaries=sorted(steps)+[RELEASES*period]
    active, maximum=None,0.
    for left,right in zip(boundaries,boundaries[1:]):
        if left%period==0:
            observed=np.asarray(row["plans"][left//period]["observation"])
            maximum=max(maximum,float(np.max(np.abs(observed-robot.observe()))))
        if left in installations:
            active=installations[left]
        command=(0.,0.)
        if active:
            cycle,queue=active
            idx=left//slot-2*cycle
            if idx<len(queue):
                command=queue[idx]
        robot.step(command,right-left)
    measured=endpoint(robot)
    maximum=max(maximum,float(np.max(np.abs(robot.observe()-row["last_observation"]))),
                max(abs(measured[k]-v) for k,v in row["ending"].items()))
    assert maximum<1e-8 and row["success"]==successful(measured,row["plans"])
    return maximum


def verify(args):
    import mujoco
    planner, Plant=configure(args.hop)
    raw=args.out/f"batch{args.batch}.jsonl.gz"
    meta=json.loads((args.out/f"batch{args.batch}.meta.json").read_text())
    assert (meta["complete"] and meta["raw_sha"]==digest(raw) and meta["assets"]==model_hashes(args.model)
            and meta["sources"]==source_hashes(args.hop) and meta["mujoco"]==mujoco.__version__)
    robot=Plant(args.model)
    result_path=args.out/f"matched{args.batch}.csv.gz"
    max_replay=0.
    opposite={"full":"prefix","prefix":"full"}
    rows=0
    with gzip.open(raw,"rt") as data, gzip.open(result_path,"wt",newline="") as stream:
        writer=None
        for row in map(json.loads,data):
            seed,mode=row["seed"],row["mode"]
            assert mode==order(seed,args.batch)[rows%2] and seed==SEEDS[rows//2]
            assert (row["family"],row["start"])==scenario(seed)
            max_replay=max(max_replay,reproduce_physics(robot,row))
            for cycle,online in enumerate(row["plans"]):
                assert cycle==online["cycle"]
                x=np.asarray(online["observation"])
                plans={mode:online if "raw" in online else request(planner,x,mode),
                       opposite[mode]:request(planner,x,opposite[mode])}
                a,b=plans["full"],plans["prefix"]
                valid="T" in a and "T" in b
                t_eq=valid and a["T"]==b["T"]
                difference=float(np.max(np.abs(np.asarray(a["raw"])-b["raw"]))) if t_eq else None
                phys_diff=float(np.max(np.abs(np.asarray(a["queue"])-b["queue"]))) if t_eq else None
                r=dict(batch=args.batch,seed=seed,family=row["family"],source=mode,cycle=cycle,
                       online_status=online["status"],both_valid=int(valid),horizon_equal=int(t_eq),
                       attempts_equal=int(valid and a["attempts"]==b["attempts"]),
                       accepted_equal=int(valid and a["accepted"]==b["accepted"]),
                       commands_within_tolerance=int(t_eq and max(difference,phys_diff)<=1e-8),
                       max_raw_difference=difference,max_wheel_difference=phys_diff,
                       full_jacobians=a.get("jacobians"),prefix_jacobians=b.get("jacobians"),
                       full_stages=sum(a.get("scanned",[])),prefix_stages=sum(b.get("scanned",[])),
                       full_T=a.get("T"),prefix_T=b.get("T"))
                if writer is None:
                    writer=csv.DictWriter(stream,fieldnames=r)
                    writer.writeheader()
                writer.writerow(r)
            rows+=1
    assert rows==len(SEEDS)*len(MODES)
    (args.out/f"replay{args.batch}.json").write_text(json.dumps(dict(episodes=rows,queries=rows*RELEASES,
        max_physics_error=max_replay,matched_sha=digest(result_path),raw_sha=digest(raw)),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--hop",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--batch",required=True,type=int,choices=(1,2))
    parser.add_argument("--phase",required=True,choices=("time","verify"))
    args=parser.parse_args()
    (acquire if args.phase=="time" else verify)(args)
