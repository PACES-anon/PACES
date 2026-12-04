"""Transfer fixed equality-dual cuts to the constrained hover QP and audit each horizon."""
import argparse
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter_ns
from dataclasses import replace

from experiments.adaptive_reach import closed_loop as bench  # sets numerical thread counts
from experiments.adaptive_reach.planner import _ActuatorMaps, model_key
from experiments.multistep_reach import common, flight
from experiments.scout_settle.affine_cuts import compile_witness, AffineEnvelope
from experiments.scout_turn.results import write_csv
import clarabel
import numpy as np

HERE = Path(__file__).resolve().parent
PRICES = (.05, .20)
METHODS = ("full", "paces", "actuator", "affine", "combined")
GRID_XY = (-2., -.8, 0., .8, 2.)
GRID_Z = (.4, 1.6)
RAW = "requests.jsonl.gz"


def inputs():
    starts = []
    for i in range(24):
        rng = np.random.default_rng(np.random.SeedSequence([20261111, i]))
        mild = i < 12
        lo, hi, zlo, zhi, vel, tilt, yaw = ((.2,.6,.25,.65,.1,.04,.08) if mild
                                             else (1.1,2.2,1.1,2.2,.3,.12,.12))
        x = np.zeros(12)
        x[:2] = rng.choice([-1.,1.],2) * rng.uniform(lo,hi,2)
        x[2] = rng.uniform(zlo,zhi)
        x[3:6] = rng.uniform(-vel,vel,3)
        x[6:8] = rng.uniform(-tilt,tilt,2)
        x[8] = rng.uniform(-yaw,yaw)
        starts.append(x)
    return starts


def compile_bank(cases):
    case = cases[0]
    H = np.arange(case.first, case.cap+1)
    qp = common.HorizonQPs(case)
    constants = [[] for _ in cases]
    slopes = []
    for xyz in product(GRID_XY, GRID_XY, GRID_Z):
        state = np.zeros_like(case.x0)
        state[:3] = xyz
        first = case.A @ state
        witness = []
        for h in H:
            P, q, A, b, cones = qp.tables[h]
            rhs = b.copy()
            rhs[:len(first)] = first
            sol = clarabel.DefaultSolver(P, q, A, rhs, cones, qp.options).solve()
            if str(sol.status) not in {"Solved", "AlmostSolved"}:
                raise ArithmeticError(f"Anchor {xyz}/{h} failed: {sol.status}")
            witness.append(np.asarray(sol.z[:len(first)*h]).reshape(h,-1))
        y = np.concatenate(witness)
        for k, priced in enumerate(cases):
            c, slope = compile_witness(priced, H, y)
            constants[k].append(c)
        slopes.append(slope)
    return [AffineEnvelope(np.stack(c), np.stack(slopes)) for c in constants]


def screen(case, qp, cuts, maps, method):
    hs = np.arange(case.first,case.cap+1)
    floor = .5*((case.x0**2) @ case.q) + case.price*hs
    if method in ("affine","combined"):
        floor = np.fmax(floor, cuts.lower(case))
    if method in ("actuator","combined"):
        lo, hi = flight.envelope(case)
        rotor = maps.lower(case,lo,hi)[hs]
        floor = np.fmax(floor, np.where(np.isfinite(rotor),rotor,-np.inf))
    order = np.argsort(floor, kind="stable")
    first = case.A @ case.x0
    candidates, incumbent, best = {}, np.inf, None
    for j in order:
        if best is not None and floor[j] > incumbent + 1e-7*max(1.,abs(incumbent)):
            break
        h = int(hs[j])
        val, u, x, _ = qp.solve(case,h,first)
        candidates[h] = val
        if best is None or (val,h) < (incumbent,best):
            incumbent, best, controls, states = val,h,u,x
    return dict(T=best,J=incumbent,queue=flight.command_queue(case,controls,states),
                candidates=candidates,lower=floor.tolist(),qps=len(candidates))


def schedule():
    first = []
    for i in range(24):
        for k in ((0,1) if i%2==0 else (1,0)):
            start = (2*i + k) % len(METHODS)
            first.extend((i,k,m) for m in METHODS[start:]+METHODS[:start])
    return first + first[::-1]


def sources():
    root = HERE.parents[1]
    paths = [HERE/"run.py", HERE/"protocol.md", root/"experiments/scout_settle/affine_cuts.py",
             root/"experiments/scout_screen/dual.py",root/"experiments/adaptive_reach/planner.py",
             root/"experiments/multistep_reach/actuator_floor.py",
             root/"experiments/bounded_quad/bounded_quad.py", root/"reproduction/quadrotor_derivatives.py",
             root/"experiments/multistep_reach/flight.py",root/"experiments/multistep_reach/common.py"]
    return {str(p.relative_to(root)): bench.file_hash(p) for p in paths}


def measure(out):
    out.mkdir(exist_ok=True, parents=True)
    raw = out/RAW
    if raw.exists():
        raise FileExistsError(raw)
    digests = sources()
    inputs_by_seed = inputs()
    cases = [replace(flight.cases()[0],price=p) for p in PRICES]
    hs = list(range(cases[0].first,cases[0].cap+1))
    t0 = perf_counter_ns()
    envelopes = compile_bank(cases)
    compile_ms = (perf_counter_ns()-t0)/1e6
    t0 = perf_counter_ns()
    qp = [common.HorizonQPs(c) for c in cases]
    template_ms = (perf_counter_ns()-t0)/1e6
    t0 = perf_counter_ns()
    maps = [_ActuatorMaps(c) for c in cases]
    actuator_map_ms = (perf_counter_ns()-t0)/1e6

    def request(k,x,method):
        t0 = perf_counter_ns()
        case = replace(cases[k],x0=x)
        if method in ("full","paces"):
            res = common.plan(case,qp[k],flight,method)
        else:
            res = screen(case,qp[k],envelopes[k],maps[k],method)
        ns = perf_counter_ns()-t0
        return res,ns

    warm = np.zeros(12)
    warm[:3] = (.09,-.07,.15)
    for k in range(len(cases)):
        for m in METHODS:
            request(k,warm,m)
    order = schedule()
    with gzip.open(raw,"xt",compresslevel=6) as fp:
        for j,(i,k,m) in enumerate(order):
            res,ns = request(k,inputs_by_seed[i],m)
            queue = np.ascontiguousarray(res["queue"],dtype="<f8")
            rec = dict(start=i,price=PRICES[k],mode=m,repeat=1+(j>=len(order)//2),wall_ns=ns,
                       family="mild" if i<12 else "demanding",T=res["T"],J=res["J"],qps=res["qps"],
                       queue_sha256=hashlib.sha256(queue.tobytes()).hexdigest(),
                       candidates=res["candidates"],lower=res.get("lower"),suffix_bounds=res.get("bounds"))
            if m=="full" and rec["repeat"]==1:
                rec["motor_queue"] = queue.tolist()
            fp.write(json.dumps(rec,allow_nan=False,separators=(",",":"))+"\n")
    if digests != sources():
        raise ValueError("Measurement source changed during timing")
    manifest = dict(archive_sha256=bench.file_hash(raw),sources=digests,states=[x.tolist() for x in inputs_by_seed],
                    model_keys=[model_key(c) for c in cases],horizons=hs,prices=PRICES,compile_ms=compile_ms,
                    templates_ms=template_ms,actuator_maps_ms=actuator_map_ms,
                    anchor_qps=len(GRID_XY)**2*len(GRID_Z)*len(hs),numpy=np.__version__,clarabel=clarabel.__version__)
    (out/"protocol.json").write_text(json.dumps(manifest,indent=2)+"\n")
    verify(out,out)


def verify(data,out):
    meta = json.loads((data/"protocol.json").read_text())
    if meta["sources"]!=sources() or meta["archive_sha256"]!=bench.file_hash(data/RAW):
        raise ValueError("Method source or measured archive mismatch")
    if meta["states"] != [x.tolist() for x in inputs()]:
        raise ValueError("Held-out rotor states differ from frozen generator")
    with gzip.open(data/RAW,"rt") as f:
        rows = list(map(json.loads,f))
    ordered = [(r["start"], PRICES.index(r["price"]),r["mode"]) for r in rows]
    if ordered!=schedule():
        raise ValueError("Missing paired timing or incorrect order")
    index = {(r["start"],r["price"],r["mode"],r["repeat"]):r for r in rows}
    if len(index)!=len(rows):
        raise ValueError("Duplicate timing")
    # Roll the stored four-motor command sequence through the shared physical mixer.
    case = flight.cases()[0]
    states = inputs()
    validated = 0
    for r in rows:
        if "motor_queue" not in r:
            continue
        motors = np.asarray(r["motor_queue"],dtype="<f8")
        digest = hashlib.sha256(motors.tobytes()).hexdigest()
        if motors.shape!=(r["T"],4) or digest!=r["queue_sha256"]:
            raise ValueError("Stored reference motor queue is invalid")
        u = motors - flight.flight.MID
        x = np.empty((r["T"]+1,len(case.x0)))
        x[0] = states[r["start"]]
        for k,control in enumerate(u):
            x[k+1] = case.A @ x[k] + case.B @ control
        checked = flight.command_queue(case,u,x)
        cost = .5*((x[:-1]**2).sum(axis=0)@case.q + (u**2).sum(axis=0)@case.r
                   + (x[-1]**2)@case.qf) + r["T"]*r["price"]
        if not np.allclose(checked,motors,rtol=0.,atol=1e-13) or abs(cost-r["J"])>1e-8*max(1.,abs(cost)):
            raise ValueError("Reference motor replay disagrees with its recovered objective")
        validated += 1
    if validated != len(states)*len(PRICES):
        raise ValueError("Missing physical reference queues")
    checks=0
    hs=meta["horizons"]
    for r in rows:
        ref=index[r["start"],r["price"],"full",1]
        exact={int(h):v for h,v in ref["candidates"].items()}
        if (set(exact)!=set(hs) or min(exact,key=lambda h:(exact[h],h))!=ref["T"]
                or (r["T"],r["J"],r["queue_sha256"])!=(ref["T"],ref["J"],ref["queue_sha256"])):
            raise ValueError("Horizon, cost or command differed from the exhaustive result")
        visited={int(h):v for h,v in r["candidates"].items()}
        if (r["qps"]!=len(visited) or r["T"] not in visited or visited[r["T"]]!=r["J"]
                or (r["mode"]=="full" and set(visited)!=set(hs)) or r["wall_ns"]<=0
                or any(v!=exact[h] for h,v in visited.items())):
            raise ValueError("Invalid candidate work count or cost")
        if r["lower"] is not None:
            for h,floor in zip(hs,r["lower"],strict=True):
                if (not np.isfinite(floor) or floor>exact[h]+1e-8*max(1.,abs(exact[h]))
                        or (h not in visited and floor<=r["J"]+1e-7*max(1.,abs(r["J"])))):
                    raise ValueError(f"Invalid horizon exclusion at {r['start']}/{r['price']}/{h}")
                checks+=1
        elif r["mode"]=="paces":
            for key,bound in r["suffix_bounds"].items():
                k=int(key)
                if k>=max(hs) or bound>min(exact[h] for h in hs if h>k)+1e-8:
                    raise ValueError("Invalid suffix bound")
            if r["qps"]<len(hs) and r["suffix_bounds"][str(max(visited))]<=r["J"]+1e-7*max(1.,abs(r["J"])):
                raise ValueError("Invalid prefix stop")
    report=[]
    for family in ("all","mild","demanding"):
        for mode in METHODS:
            first=[r for r in rows if r["mode"]==mode and r["repeat"]==1 and (family=="all" or r["family"]==family)]
            med=[.5e-6*(r["wall_ns"]+index[r["start"],r["price"],mode,2]["wall_ns"]) for r in first]
            report.append(dict(family=family,mode=mode,inputs=len(first),qps=sum(r["qps"] for r in first),
                               median_ms=float(np.median(med)),p95_ms=float(np.percentile(med,95))))
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/"summary.csv",report)
    stats=dict(inputs=48,timed_requests=len(rows),matching_horizon_cost_queue=len(rows),
               physical_reference_queues=validated,individual_bounds_checked=checks,offline_anchor_qps=meta["anchor_qps"])
    (out/"verification.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("measure","verify"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path)
    a=p.parse_args()
    if a.action=="measure":
        measure(a.out)
    else:
        verify(a.data or a.out,a.out)
