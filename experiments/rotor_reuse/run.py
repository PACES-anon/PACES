"""Measure or verify paired horizon-search requests with independent rotor backends."""
import argparse
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from experiments.flight_affine import run as previous
from . import cohort

np = previous.np
common = previous.common
flight = previous.flight
HERE = Path(__file__).resolve().parent
RAW = "requests.jsonl.gz"


def backend_type(name):
    if name == "fresh":
        return common.HorizonQPs
    from .backend import PersistentHorizonQPs, CondensedHorizonQPs
    from .canonical import CanonicalHorizonQPs
    return {"reused": PersistentHorizonQPs, "condensed": CondensedHorizonQPs,
            "canonical": CanonicalHorizonQPs}[name]


def split_arm(arm):
    return ("full", "fresh") if arm == "full" else arm.rsplit("_", 1)


def sources():
    root = HERE.parents[1]
    hashes = previous.sources()
    paths = [HERE / name for name in ("backend.py", "canonical.py", "cohort.py", "protocol.md", "run.py", "verify.py")]
    for additional in (HERE / "condensed.py", HERE / "addendum.md"):
        if additional.is_file():
            paths.append(additional)
    hashes.update({str(p.relative_to(root)): previous.bench.file_hash(p) for p in paths})
    return hashes


def peak_rss_bytes():
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage if sys.platform == "darwin" else usage * 1024


def memory_probe(name):
    case = replace(flight.cases()[0], price=cohort.PRICES[0])
    create = backend_type(name)
    before = peak_rss_bytes()
    tick = perf_counter_ns()
    model = create(case)
    return dict(backend=name, setup_ns=perf_counter_ns()-tick, horizons=case.cap-case.first+1,
                peak_before_bytes=before, peak_after_bytes=peak_rss_bytes(),
                class_name=type(model).__name__)


def measure(stage):
    digests = sources()
    states = cohort.states()
    cases = [replace(flight.cases()[0], price=p) for p in cohort.PRICES]
    backends = {split_arm(arm)[1] for arm in cohort.METHODS}
    memory = []
    for name in sorted(backends):
        command = [sys.executable, "-B", "-m", "experiments.rotor_reuse.run", "memory", "--backend", name]
        memory.append(json.loads(subprocess.check_output(command, text=True)))
    tick = perf_counter_ns()
    cuts = previous.compile_bank(cases)
    compile_ns = perf_counter_ns() - tick
    tick = perf_counter_ns()
    maps = [previous._ActuatorMaps(c) for c in cases]
    map_ns = perf_counter_ns() - tick
    models = {}
    setup = []
    for arm in cohort.METHODS:
        search, kind = split_arm(arm)
        for j, case in enumerate(cases):
            tick = perf_counter_ns()
            models[j,arm] = backend_type(kind)(case)
            setup.append(dict(mode=arm, price=case.price, ns=perf_counter_ns()-tick,
                              search=search, backend=kind))

    def request(j, state, arm):
        search, _ = split_arm(arm)
        model = models[j,arm]
        tick = perf_counter_ns()
        case = replace(cases[j], x0=state)
        if search == "full":
            result = common.plan(case, model, flight, search)
        else:
            result = previous.screen(case, model, cuts[j], maps[j], search)
            if arm == "combined_canonical":
                result = model.finalize(case, result)
        return result, perf_counter_ns()-tick

    warm = np.zeros(12)
    warm[:3] = (0.09, -0.07, 0.15)
    for arm in cohort.METHODS:
        for j in range(len(cases)):
            request(j, warm, arm)
    order = cohort.schedule()
    with gzip.open(stage / RAW, "xt", compresslevel=6) as fp:
        for index, (i, j, arm) in enumerate(order):
            res, elapsed = request(j, states[i], arm)
            motors = np.ascontiguousarray(res["queue"], dtype="<f8")
            record = dict(start=i, price=cohort.PRICES[j], mode=arm,
                          repeat=1+int(index>=len(order)//2), wall_ns=elapsed,
                          T=res["T"], J=res["J"], search_J=res.get("search_J",res["J"]), qps=res["qps"],
                          candidates=res["candidates"], lower=res.get("lower"),
                          queue_sha256=hashlib.sha256(motors.tobytes()).hexdigest(),
                          motor_queue=motors.tolist())
            fp.write(json.dumps(record, allow_nan=False, separators=(",",":")) + "\n")
    if digests != sources():
        raise RuntimeError("A model, search or protocol changed during timing.")
    manifest = dict(sources=digests, archive_sha256=previous.bench.file_hash(stage/RAW),
                    states=[s.tolist() for s in states], modes=list(cohort.METHODS),
                    prices=list(cohort.PRICES), horizons=list(range(cases[0].first,cases[0].cap+1)),
                    model_keys=[previous.model_key(c) for c in cases], model_setup=setup,
                    single_backend_memory=memory, affine_compile_ns=compile_ns, actuator_setup_ns=map_ns,
                    numpy=np.__version__, clarabel=previous.clarabel.__version__, python=platform.python_version(),
                    system=platform.system(), machine=platform.machine(), cpu_count=os.cpu_count(),
                    threads={key:os.environ.get(key) for key in (
                        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")})
    (stage / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")


def publish(out):
    if out.exists():
        raise FileExistsError(f"Select a new output directory: {out}")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch) / "data"
        stage.mkdir()
        measure(stage)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("memory").add_argument("--backend", required=True)
    commands.add_parser("measure").add_argument("--out", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("--data", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "memory":
        print(json.dumps(memory_probe(args.backend)))
    else:
        from .verify import verify
        if args.action == "measure":
            publish(args.out)
            verify(args.out, args.out)
        else:
            verify(args.data, args.out)
