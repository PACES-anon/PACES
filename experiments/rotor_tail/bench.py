"""Time contiguous difficult-rotor searches and retain all inputs to adaptive certificates."""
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

from experiments.persson_ldl import bench as prior, problem
from experiments.persson_ldl.native import Sweep, native_info
from . import cohort

np = prior.np
HERE = Path(__file__).resolve().parent
RAW = prior.RAW


def sources():
    paths = [HERE/name for name in ("bench.py", "bounds.py", "cohort.py", "verify.py", "protocol.md", "window.py", "window_protocol.md")]
    paths.extend(sorted(HERE.glob("*.npz")))
    paths.append(prior.ROOT/"experiments/scout_screen/dual.py")
    return prior.sources() | {str(p.relative_to(prior.ROOT)):prior.file_digest(p) for p in paths}


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def make_certificate(item, mode):
    if mode == "full":
        return None
    if mode == "previous":
        return problem.prefix(item, mode="strengthened")
    from . import bounds
    return bounds.begin(item)


def read_bound(certificate, mode, t, controls, value, incumbent):
    if mode == "previous":
        return prior.finite(certificate.lower(t))
    return prior.finite(certificate.lower(t, controls, value, incumbent))


def dispatch_winner(item, horizon):
    if horizon is None:
        return dict(T=None, J=None, queue=None, controls=None, iterations=0, status=None,
                    error="no eligible candidate", wall_ns=0)
    tick = perf_counter_ns()
    case = item.case
    fixed = replace(case, first=horizon, cap=horizon)
    with Sweep(fixed, **prior.SETTINGS["rotor"]) as native:
        result = native.solve(horizon)
        raw = result["controls"]
        cost, commands, error = None, None, None
        if result["status"] == 1:
            try:
                cost, commands = problem.recover(item,horizon,raw)
            except (ArithmeticError,ValueError) as exc:
                error = str(exc)
    wall = perf_counter_ns()-tick
    return dict(T=horizon,J=cost,queue=None if commands is None else commands.tolist(),
                controls=raw.tolist() if np.isfinite(raw).all() else None,iterations=int(result["iterations"]),status=int(result["status"]),
                error=error,wall_ns=wall)


def request(item, mode, keep_controls=False):
    from . import window
    case = item.case
    elapsed = Counter()
    candidates, raw_arrays, floors = [], [], {}
    best = math.inf
    selected = winner = queue = None
    failures = 0
    started = perf_counter_ns()
    head = None
    if mode == "window_old":
        head = window.begin(item, mode="old")
    elif mode in ("restart_full","window"):
        head = window.begin(item)
    first = head.first if head is not None else case.first
    if not case.first <= first <= case.cap:
        raise ValueError("Bad head certificate horizon")
    starts = ([case.first,first] if mode=="restart_full" and first!=case.first else [first])
    limits = starts[1:] + [case.cap+1]
    cert_mode = {"window":"tightened","window_old":"previous"}.get(mode,mode)
    certificate = (make_certificate(item,cert_mode) if mode not in ("full","restart_full") else None)
    if head is not None or certificate is not None:
        elapsed["certificate_ns"] = perf_counter_ns()-started
    for start,limit in zip(starts,limits,strict=True):
        tick = perf_counter_ns()
        native_case = case if case.first==start else replace(case,first=start)
        with Sweep(native_case, **prior.SETTINGS["rotor"]) as native:
            elapsed["setup_ns"] += perf_counter_ns()-tick
            for t in range(start,limit):
                tick = perf_counter_ns()
                result = native.solve(t)
                elapsed["native_solve_ns"] += perf_counter_ns()-tick
                raw = result["controls"]
                raw_arrays.append(raw)
                entry = {k:result[k] for k in ("status","iterations","recursive_updates")}
                entry.update(T=t, J=None, error=None)
                for name in ("primal_residual","dual_residual","solver_objective"):
                    entry[name] = prior.finite(result[name])
                candidates.append(entry)
                if entry["status"] != 1:
                    failures += 1
                else:
                    tick = perf_counter_ns()
                    try:
                        value, commands = problem.recover(item,t,raw)
                        if not math.isfinite(value):
                            raise ArithmeticError("Nonfinite physical cost")
                        entry["J"] = float(value)
                        if value < best:
                            best, selected = float(value), t
                            winner = np.ascontiguousarray(raw, dtype="<f8").copy()
                            queue = np.ascontiguousarray(commands, dtype="<f8").copy()
                    except (ArithmeticError, ValueError) as exc:
                        entry["error"] = str(exc)
                        failures += 1
                    elapsed["recovery_ns"] += perf_counter_ns()-tick
                if certificate is not None and t < case.cap:
                    tick = perf_counter_ns()
                    floor = (None if failures else
                             read_bound(certificate,cert_mode,t,raw,entry["J"],best))
                    floors[t] = floor
                    stop = floor is not None and floor > best + prior.GUARD*max(1.,abs(best))
                    elapsed["certificate_ns"] += perf_counter_ns()-tick
                    if stop:
                        break
            tick = perf_counter_ns()
        elapsed["teardown_ns"] += perf_counter_ns()-tick
    wall = perf_counter_ns()-started
    canonical = dispatch_winner(item,selected)
    components = {key:elapsed[key] for key in
                  ("setup_ns","native_solve_ns","teardown_ns","certificate_ns","recovery_ns")}
    for entry, raw in zip(candidates,raw_arrays,strict=True):
        entry["control_sha256"] = array_digest(raw)
    trace = dict(wall_ns=wall, **components, bookkeeping_ns=wall-sum(components.values()),
                 canonical=canonical, dispatch_total_ns=wall+canonical["wall_ns"],
                 T=selected, J=best if selected is not None else None, qps=len(candidates),
                 failed_candidates=failures, candidates=candidates, suffix_bounds=floors,
                 controls=None if winner is None else winner.tolist(),
                 queue=None if queue is None else queue.tolist(),
                 queue_sha256=None if queue is None else array_digest(queue),
                 head_first=first, head_upper=None if head is None else float(head.upper),
                 head_floors={} if head is None else {int(k):prior.finite(v) for k,v in head.floors.items()},
                 anchor_controls=None if head is None else np.asarray(head.anchor_controls).tolist())
    if keep_controls:
        trace["candidate_controls"] = [a.tolist() if np.isfinite(a).all() else None for a in raw_arrays]
    return trace


def measure(out):
    from . import bounds, window
    if out.exists():
        raise FileExistsError(f"Choose a fresh directory: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    frozen = sources()
    items = cohort.inputs()
    declared = [prior.model_input(i,v) for i,v in enumerate(items)]
    if len(declared) != 48 or len({r["label"] for r in declared}) != 48:
        raise ValueError("Expected 48 paired inputs")
    library = native_info()
    tick = perf_counter_ns()
    baseline_setup = problem.prepare(items)
    new_setup = bounds.prepare(items)
    head_setup = window.prepare(items)
    prep_ns = perf_counter_ns()-tick
    warmup = []
    for item in items[:2]:
        warm = replace(item,case=replace(item.case,x0=np.zeros_like(item.case.x0)))
        for mode in cohort.METHODS:
            r = request(warm,mode)
            if r["failed_candidates"]:
                raise ArithmeticError("Warmup QP failed")
            warmup.append(dict(price=item.case.price,mode=mode,wall_ns=r["wall_ns"]))
    order = cohort.schedule(len(items))
    load = os.getloadavg if hasattr(os,"getloadavg") else lambda: None
    loads = [dict(completed=0,load=load())]
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch)/"archive"
        stage.mkdir()
        with gzip.open(stage/RAW,"xt",compresslevel=6) as fp:
            for count,(i,mode,rep) in enumerate(order,1):
                result = request(items[i],mode,keep_controls=(rep==1 and mode in ("full","restart_full")))
                record = dict(index=i,platform="rotor",label=items[i].label,mode=mode,repeat=rep,**result)
                fp.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
                if count % 48 == 0:
                    fp.flush()
                    loads.append(dict(completed=count,load=load()))
                    print(f"{count}/{len(order)} requests",flush=True)
        if frozen != sources():
            raise RuntimeError("Measured sources changed during timing")
        meta = dict(inputs=declared, methods=cohort.METHODS, repetitions=4, settings=prior.SETTINGS["rotor"],
                    guard=prior.GUARD, sources=frozen, archive_sha256=prior.file_digest(stage/RAW),
                    native=library, previous_native_commit=library["commit"], baseline_setup=baseline_setup,
                    new_setup=new_setup,head_setup=head_setup,preparation_wall_ns=prep_ns, warmup=warmup, load_samples=loads,
                    platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                    logical_cpus=os.cpu_count(), threads={k:os.environ.get(k) for k in
                    ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS")})
        (stage/"manifest.json").write_text(json.dumps(meta,allow_nan=False,indent=2)+"\n")
        stage.rename(out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    sub.add_parser("measure").add_argument("--out",type=Path,required=True)
    verify_cli=sub.add_parser("verify")
    verify_cli.add_argument("--data",type=Path,required=True)
    verify_cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    from .verify import verify
    if args.action=="measure":
        measure(args.out)
        verify(args.out,args.out)
    else:
        verify(args.data,args.out)
