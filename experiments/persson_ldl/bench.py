"""Measure three search policies over the same ascending author LDL sweep."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import tempfile
from time import perf_counter_ns

from experiments.adaptive_reach import closed_loop as base  # select single-threaded BLAS
from experiments.adaptive_reach.planner import model_key
from . import problem

np = base.np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = "requests.jsonl.gz"
MODES = ("full", "paces", "strengthened")
SETTINGS = {
    "rotor": dict(eps_abs=1e-6, eps_rel=1e-6, max_iter=100000, rho=0.1),
    "scout": dict(eps_abs=1e-6, eps_rel=1e-6, max_iter=100000, rho=10.0),
}
GUARD = 1e-7
COST_RTOL = 1e-8
QUEUE_ATOL = 1e-6
SOURCE_FILES = (
    "experiments/multistep_reach/common.py", "experiments/multistep_reach/scout.py",
    "experiments/multistep_reach/flight.py", "experiments/multistep_reach/inputs.py",
    "experiments/rotor_reuse/cohort.py", "experiments/scout_recovery/planner.py",
    "experiments/adaptive_reach/planner.py", "experiments/scout_settle/affine.py",
    "experiments/scout_settle/affine_cuts.py", "experiments/scout_settle/planes.npz",
    "experiments/scout_tail/planner.py", "experiments/scout_tail/capture.npz",
    "experiments/multistep_reach/actuator_floor.py", "experiments/multistep_reach/projected.py",
    "experiments/bounded_quad/bounded_quad.py", "reproduction/quadrotor_derivatives.py",
    "experiments/scout_mujoco/planner.py", "experiments/scout_mujoco/data/batch1.jsonl.gz",
    "experiments/scout_return_course/data/prefix.csv",
)


def file_digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def sources():
    paths = [HERE / name for name in ("bench.py", "verify.py", "problem.py", "protocol.md")]
    paths += [ROOT / name for name in SOURCE_FILES]
    paths += [p for p in (HERE/"native").rglob("*") if p.is_file() and not p.name.startswith("test_") and
              (p.suffix in (".py", ".c", ".cpp", ".h", ".sh", ".patch", ".json") or p.name=="CMakeLists.txt")]
    result = {str(p.relative_to(ROOT)):file_digest(p) for p in paths}
    if hasattr(problem, "sources"):
        result.update(problem.sources())
    return result


def model_input(i, item):
    x = np.ascontiguousarray(item.case.x0, dtype="<f8")
    return dict(index=i, platform=item.platform, label=item.label, family=item.family,
                model_sha256=model_key(item.case), x0=x.tolist(), first=int(item.case.first),
                cap=int(item.case.cap), price=item.case.price)


def schedule(count):
    order = []
    for block in range(2):
        forward = []
        for i in range(count):
            rotation = (i+block) % len(MODES)
            triple = MODES[rotation:] + MODES[:rotation]
            if (i//len(MODES)+block) % 2:
                triple = triple[::-1]
            forward.extend((i, mode) for mode in triple)
        order.extend((i,mode,2*block+1) for i,mode in forward)
        order.extend((i,mode,2*block+2) for i,mode in reversed(forward))
    return order


def finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def request(item, mode):
    from .native import Sweep
    case = item.case
    candidates = []
    bounds = {}
    elapsed = Counter()
    best = math.inf
    T = controls = queue = None
    failed = 0
    started = perf_counter_ns()
    if mode != "full":
        tick = perf_counter_ns()
        certificate = problem.prefix(item, mode=mode)
        elapsed["certificate_ns"] += perf_counter_ns()-tick
    tick = perf_counter_ns()
    with Sweep(case, **SETTINGS[item.platform]) as solver:
        elapsed["setup_ns"] = perf_counter_ns()-tick
        for t in range(case.first, case.cap+1):
            tick = perf_counter_ns()
            result = solver.solve(t)
            elapsed["native_solve_ns"] += perf_counter_ns()-tick
            candidate = dict(T=t, status=int(result["status"]), iterations=int(result["iterations"]),
                             primal_residual=finite(result["primal_residual"]),
                             dual_residual=finite(result["dual_residual"]),
                             solver_objective=finite(result["solver_objective"]),
                             recursive_updates=int(result["recursive_updates"]), J=None, error=None)
            candidates.append(candidate)
            if candidate["status"] != 1:
                failed += 1
            else:
                tick = perf_counter_ns()
                try:
                    cost, commands = problem.recover(item, t, result["controls"])
                    if not np.isfinite(cost):
                        raise ArithmeticError("Nonfinite recovered cost")
                    candidate["J"] = float(cost)
                    if cost < best:
                        best, T = float(cost), t
                        controls = np.ascontiguousarray(result["controls"], dtype="<f8").copy()
                        queue = np.ascontiguousarray(commands, dtype="<f8").copy()
                except (ArithmeticError, ValueError) as exc:
                    candidate["error"] = str(exc)
                    failed += 1
                elapsed["recovery_ns"] += perf_counter_ns()-tick
            if mode != "full" and t < case.cap:
                tick = perf_counter_ns()
                bound = finite(certificate.lower(t))
                bounds[t] = bound
                stop = (failed == 0 and T is not None and bound is not None
                        and bound > best + GUARD*max(1., abs(best)))
                elapsed["certificate_ns"] += perf_counter_ns()-tick
                if stop:
                    break
        tick = perf_counter_ns()
    elapsed["teardown_ns"] = perf_counter_ns()-tick
    total = perf_counter_ns()-started
    component = {name:elapsed[name] for name in
                 ("setup_ns","native_solve_ns","teardown_ns","certificate_ns","recovery_ns")}
    return dict(wall_ns=total, **component, bookkeeping_ns=total-sum(component.values()),
                T=T, J=best if T is not None else None, qps=len(candidates), failed_candidates=failed,
                candidates=candidates, suffix_bounds=bounds,
                controls=None if T is None else controls.tolist(),
                queue=None if T is None else queue.tolist(),
                queue_sha256=None if T is None else hashlib.sha256(queue.tobytes()).hexdigest())


def measure(out):
    from .native import native_info
    if out.exists():
        raise FileExistsError(f"Select a fresh output directory: {out}")
    out.parent.mkdir(exist_ok=True, parents=True)
    frozen = sources()
    native = native_info()
    items = list(problem.inputs())
    declared = [model_input(i,item) for i,item in enumerate(items)]
    if Counter(x["platform"] for x in declared) != {"rotor":48, "scout":66}:
        raise ValueError("Study requires the 48 rotor and 66 Scout inputs")
    if len({(x["platform"],x["label"]) for x in declared}) != len(items):
        raise ValueError("Duplicate platform/input identifiers")
    warm = []
    prep_start = perf_counter_ns()
    prep = problem.prepare(items)
    prep_ns = perf_counter_ns()-prep_start
    warmed_platforms = set()
    for item in items:
        if item.platform in warmed_platforms:
            continue
        warmed_platforms.add(item.platform)
        training = replace(item, case=replace(item.case, x0=np.zeros_like(item.case.x0)))
        for mode in MODES:
            r = request(training,mode)
            warm.append(dict(platform=item.platform,mode=mode,wall_ns=r["wall_ns"],
                             failed=r["failed_candidates"]))
            if r["failed_candidates"]:
                raise RuntimeError(f"Failed disjoint warm-up: {warm[-1]}")
    order = schedule(len(items))
    load_start = os.getloadavg() if hasattr(os,"getloadavg") else None
    load_samples = []
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch)/"archive"
        stage.mkdir()
        with gzip.open(stage/RAW,"xt",compresslevel=6) as fp:
            for ordinal,(i,mode,rep) in enumerate(order,1):
                r = request(items[i],mode)
                record = dict(index=i,platform=items[i].platform,label=items[i].label,
                              repeat=rep,mode=mode,**r)
                fp.write(json.dumps(record,allow_nan=False,separators=(",",":"))+"\n")
                if ordinal % 100 == 0 or ordinal == len(order):
                    fp.flush()
                    if hasattr(os,"getloadavg"):
                        load_samples.append(dict(completed=ordinal,repeat=rep,load=list(os.getloadavg())))
                    print(f"{ordinal}/{len(order)} requests", flush=True)
        if frozen != sources():
            raise RuntimeError("Measured implementation changed during timing")
        meta = dict(inputs=declared, methods=MODES, repetitions=4, settings=SETTINGS, guard=GUARD,
                    sources=frozen, native=native, archive_sha256=file_digest(stage/RAW),
                    model_preparation=prep, preparation_wall_ns=prep_ns,warmup=warm,
                    python=platform.python_version(),numpy=np.__version__,system=platform.platform(),
                    logical_cpus=os.cpu_count(),load_start=load_start,load_samples=load_samples,
                    load_end=os.getloadavg() if hasattr(os,"getloadavg") else None,
                    threads={k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS",
                                                         "VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")})
        (stage/"manifest.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
        stage.rename(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action",required=True)
    commands.add_parser("measure").add_argument("--out",type=Path,required=True)
    verify_cli = commands.add_parser("verify")
    verify_cli.add_argument("--data",type=Path,required=True)
    verify_cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    from .verify import verify
    if args.action=="measure":
        measure(args.out)
        verify(args.out,args.out)
    else:
        verify(args.data,args.out)
