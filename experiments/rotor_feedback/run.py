"""Real planning delays on the pinned nonlinear HOP hover plant."""
import argparse
import csv
from dataclasses import replace
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from time import perf_counter_ns

from experiments.rotor_reuse import run as local
from experiments.inclined_flight.run import HOP_COMMIT
from reproduction.flight_plant import SYSTEMS_SHA256
from . import cohort as design

np = local.np
HERE = Path(__file__).resolve().parent
RAW = "episodes.jsonl.gz"
BOUNDED = local.flight.flight
MID = np.full(4, BOUNDED.MID)
LIMITS = np.array([.10, .15, .15, .25])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    root = HERE.parents[1]
    result = local.sources()
    for name in ("run.py", "cohort.py", "replay.py", "protocol.md"):
        path = HERE / name
        result[str(path.relative_to(root))] = digest(path)
    return result


def plant(hop):
    path = hop.resolve() / "systems.py"
    rev = subprocess.check_output(["git", "-C", str(hop), "rev-parse", "HEAD"], text=True).strip()
    if rev != HOP_COMMIT or digest(path) != SYSTEMS_SHA256:
        raise ValueError("Supply the pinned upstream HOP plant")
    spec = importlib.util.spec_from_file_location("_feedback_hop_systems", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_quadrotor(dt=design.TICK_NS/1e9)[0]


def relative(state):
    x = state - BOUNDED.GOAL
    x[6:9] = (x[6:9] + np.pi) % (2*np.pi) - np.pi
    return x


def errors(state):
    x = relative(state)
    return [float(np.linalg.norm(x[i:i+3])) for i in (0, 3, 6, 9)]


def domain(x):
    if not np.isfinite(x).all():
        return "nonfinite"
    if x[2] < 0.:
        return "ground"
    if np.linalg.norm(x) > 1e6 or abs(np.cos(x[7])) < 1e-3:
        return "euler_domain"
    return None


def checked_motors(queue):
    if queue.ndim != 2 or queue.shape[1] != 4 or not np.isfinite(queue).all():
        raise ValueError("Invalid motor array")
    if np.any(queue < 0.) or np.any(queue > BOUNDED.MAX_MOTOR):
        raise ValueError("Motor thrust outside limits")
    wrench = queue @ BOUNDED.MIX.T
    low = BOUNDED.MAX_MOTOR * np.minimum(0., BOUNDED.MIX).sum(axis=1)
    high = BOUNDED.MAX_MOTOR * np.maximum(0., BOUNDED.MIX).sum(axis=1)
    if np.any(wrench < low - 1e-12) or np.any(wrench > high + 1e-12):
        raise ValueError("Mixer wrench outside limits")


def timed_call(model, template, cuts, maps, state, mode):
    start = perf_counter_ns()
    try:
        case = replace(template, x0=relative(state))
        result = local.previous.screen(case, model, cuts, maps, "combined")
        if mode == "canonical":
            result = model.finalize(case, result)
        motors = np.asarray(result["queue"])
        checked_motors(motors)
        if motors.shape[0] != result["T"]:
            raise ValueError("Invalid horizon queue length")
    except (ArithmeticError, ValueError, RuntimeError) as exc:
        elapsed = perf_counter_ns() - start
        return dict(wall_ns=elapsed, error=f"{type(exc).__name__}: {exc}")
    elapsed = perf_counter_ns() - start
    return dict(wall_ns=elapsed, T=result["T"], J=result["J"],
                qps=result["qps"], queue=motors.tolist())


def simulate(f, request, start, budget):
    x = start.copy()
    active = []
    source = 0
    free_ns = 0
    logs = []
    failure = None
    for cycle in range(design.RELEASES):
        release = cycle*design.PERIOD
        record = dict(cycle=cycle, state=x.tolist())
        install = None
        when = release*design.TICK_NS
        if free_ns > when:
            record["status"] = "busy"
        else:
            record.update(request(x))
            free_ns = when + record["wall_ns"]
            if "error" in record:
                record["status"] = "error"
            elif record["wall_ns"] > budget*1_000_000:
                record["status"] = "late"
            else:
                record["status"] = "on_time"
                install = (free_ns + design.TICK_NS-1)//design.TICK_NS
                record["installed_tick"] = install
        logs.append(record)
        for tick in range(release, release + design.PERIOD):
            if tick == install:
                source, active = release, record["queue"]
            slot = (tick-source)//design.SLOT
            motor = active[slot] if slot < len(active) else MID
            next_state = f(x, BOUNDED.MIX @ motor)
            reason = domain(next_state)
            if reason:
                failure = dict(tick=tick+1, reason=reason)
                break
            x = next_state
        if failure:
            break
    e = None if failure else errors(x)
    success = bool(e is not None and np.all(e<=LIMITS) and all(r["status"]!="error" for r in logs))
    return dict(plans=logs, last_valid_state=x.tolist(), exit=failure, endpoint_errors=e, success=success)


def measure(hop, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    from .replay import verify
    f = plant(hop)
    pinned = sources()
    states = design.starts()
    case = replace(local.flight.cases()[0], price=.05)
    setup = []
    start = perf_counter_ns()
    cuts = local.previous.compile_bank([case])[0]
    maps = local.previous._ActuatorMaps(case)
    bounds_preparation_ns = perf_counter_ns()-start
    with tempfile.TemporaryDirectory(dir=out.parent) as stage_name:
        stage = Path(stage_name)
        raw = stage / RAW
        with gzip.open(raw, "xt", compresslevel=6) as fp:
            for group in ("primary", "reverse"):
                models = {}
                for arm in design.ARMS:
                    then = perf_counter_ns()
                    models[arm] = local.backend_type(arm)(case)
                    item = dict(cohort=group, mode=arm, setup_ns=perf_counter_ns()-then)
                    warm = BOUNDED.GOAL.copy()
                    warm[:3] += [.09, -.07, .15]
                    call = timed_call(models[arm],case,cuts,maps,warm,arm)
                    if "error" in call:
                        raise ValueError(call["error"])
                    setup.append(item | dict(warm_ns=call["wall_ns"]))
                for j,(seed, budget, arm) in enumerate(design.schedule(group)):
                    def request(x):
                        return timed_call(models[arm],case,cuts,maps,x,arm)
                    record = simulate(f, request, states[seed], budget)
                    record.update(cohort=group, start=seed, family="mild" if seed<6 else "demanding",
                                  budget_ms=budget, mode=arm)
                    fp.write(json.dumps(record, separators=(",",":"), allow_nan=False)+"\n")
                    if (j+1)%8==0:
                        print(f"{group}: {j+1}/{len(design.schedule(group))} episodes",flush=True)
        if pinned != sources():
            raise ValueError("Frozen source changed during timing")
        manifest = dict(sources=pinned, hop_revision=HOP_COMMIT, plant_sha256=SYSTEMS_SHA256,
                        archive_sha256=digest(raw), starts=[x.tolist() for x in states], setup=setup,
                        bounds_preparation_ns=bounds_preparation_ns, host=platform.platform(),
                        load_average=os.getloadavg(), model_key=local.previous.model_key(case),
                        numpy=np.__version__,clarabel=local.previous.clarabel.__version__)
        (stage/"protocol.json").write_text(json.dumps(manifest,indent=2)+"\n")
        # Keep all raw observations available even if verification identifies a failure.
        out.mkdir()
        for file in stage.iterdir():
            file.replace(out/file.name)
    verify(hop,out,out)


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("measure","verify"))
    parser.add_argument("--hop",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--data",type=Path)
    args=parser.parse_args()
    if args.action=="measure" and args.data is None:
        measure(args.hop,args.out)
    elif args.action=="verify" and args.data is not None:
        from .replay import verify
        verify(args.hop,args.data,args.out)
    else:
        parser.error("verify requires --data; measure writes only to a new --out")
