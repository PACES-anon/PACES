"""Time canonical Persson motor queues on the original delayed nonlinear hover plant."""
import argparse
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from experiments.persson_ldl import bench as native_bench, problem
from experiments.persson_ldl.native import native_info
from experiments.rotor_feedback import run as physical
from experiments.rotor_tail import bench as previous
from . import cohort

np = problem.np
HERE = Path(__file__).resolve().parent
RAW = "episodes.jsonl.gz"


def sources():
    root = HERE.parents[1]
    pinned = previous.sources() | physical.sources()
    names = ("run.py", "cohort.py", "verify.py", "protocol.md")
    paths = [HERE/name for name in names]
    algo = HERE.parent/"rotor_deadline"
    paths.extend(algo/name for name in ("planner.py", "api.py"))
    paths.extend(sorted(algo.glob("*.npz")))
    return pinned | {str(f.relative_to(root)):physical.digest(f) for f in paths}


def prototype():
    case = replace(physical.local.flight.cases()[0],price=.05)
    return problem.Input("rotor","feedback","hover",case,problem.model_key(case))


def timed_call(prep,template,mode,state):
    from experiments.rotor_deadline import api
    started = perf_counter_ns()
    result = None
    try:
        obs = physical.relative(state)
        item = replace(template,case=replace(template.case,x0=obs))
        result = api.request(item,mode,prep)
        if result["status"] != 1 or result["failed_candidates"]:
            raise ArithmeticError(f'{result["failed_candidates"]} unresolved candidate(s)')
        motors = np.asarray(result["queue"])
        physical.checked_motors(motors)
        if motors.shape != (result["T"],4) or not np.isfinite(result["J"]):
            raise ArithmeticError("Invalid canonical winner")
    except (ArithmeticError,RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
        failed=dict(wall_ns=perf_counter_ns()-started,error=f"{type(exc).__name__}: {exc}")
        if result is not None:
            failed.update(qps=int(result["qps"]),failed_candidates=int(result["failed_candidates"]))
        return failed
    elapsed = perf_counter_ns()-started
    return dict(wall_ns=elapsed,T=int(result["T"]),J=float(result["J"]),
                qps=int(result["qps"]),queue=motors.tolist())


def measure(hop,out):
    from experiments.rotor_deadline import api
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    f = physical.plant(hop)
    starts = cohort.states()
    template = prototype()
    frozen = sources()
    setup, warmup, loads = {}, {}, []
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage=Path(temporary)
        raw=stage/RAW
        with gzip.open(raw,"xt",compresslevel=4) as fp:
            for phase in cohort.PHASES:
                tick=perf_counter_ns()
                prep, details=api.prepare([template])
                setup[phase]=dict(elapsed_ns=perf_counter_ns()-tick,details=details)
                warm=physical.BOUNDED.GOAL.copy()
                warm[:3]+=[.09,-.07,.15]
                warmup[phase]={}
                for mode in cohort.MODES:
                    request=timed_call(prep,template,mode,warm)
                    if "error" in request:
                        raise ArithmeticError(f"Failed warmup for {mode}: {request['error']}")
                    warmup[phase][mode]=request["wall_ns"]
                tasks=cohort.schedule(phase)
                for j,(group,index,budget,mode) in enumerate(tasks):
                    def request(state):
                        return timed_call(prep,template,mode,state)
                    record=physical.simulate(f,request,starts[group][index],budget)
                    record.update(phase=phase,cohort=group,start=index,family=cohort.family(group,index),
                                  budget_ms=budget,mode=mode)
                    fp.write(json.dumps(record,allow_nan=False,separators=(",",":"))+"\n")
                    if (j+1)%12==0 or j+1==len(tasks):
                        loads.append(dict(phase=phase,episodes=j+1,load=os.getloadavg()))
                        print(f"{phase}: {j+1}/{len(tasks)}",flush=True)
        if sources()!=frozen:
            raise RuntimeError("Planner or measured trial changed during timing")
        manifest=dict(archive_sha256=physical.digest(raw),sources=frozen,settings=native_bench.SETTINGS["rotor"],
                      source_revision=physical.HOP_COMMIT,plant_sha256=physical.SYSTEMS_SHA256,
                      model_key=template.key,source_starts={g:[x.tolist() for x in arr] for g,arr in starts.items()},
                      native=native_info(),setup=setup,warmup=warmup,load_samples=loads,
                      numpy=np.__version__,platform=platform.platform(),python=platform.python_version(),
                      logical_cpus=os.cpu_count(),threads={key:os.environ.get(key) for key in (
                          "OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")})
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
        stage.rename(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("measure","verify"))
    p.add_argument("--hop",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path)
    args=p.parse_args()
    if args.action=="measure" and args.data is None:
        measure(args.hop,args.out)
    elif args.action=="verify" and args.data is not None:
        from .verify import verify
        verify(args.hop,args.data,args.out)
    else:
        p.error("For verification pass --data; for measurement provide a new --out")
