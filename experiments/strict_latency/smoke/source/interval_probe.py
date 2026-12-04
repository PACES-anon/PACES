"""Bounded local/native interval microbenchmark, separate from planner evidence.

All three evaluators receive the same frozen affine model and must return
bitwise identical endpoints and status before timing. Every arm occupies every
position twice across the six permutations. GC is observed, never modified.
"""
import argparse
import gc
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import platform
import statistics
import struct
import sys
from time import perf_counter_ns

import numpy as np

from experiments.certificate_reuse.interval_bounds import IntervalBounds as Reference
from experiments.nonlinear_screen.bounds import LocalQuadraticModel
from .interval_bounds import IntervalBounds, FIELDS


ARMS = ("reference", "neighbors", "neighbors_minmax")
HORIZONS = (30, 40, 60)
KINDS = ("lower", "upper", "floor")


def signature(value):
    return {"lower_hex": struct.pack("!d", value.lower).hex(),
            "upper_hex": struct.pack("!d", value.upper).hex(),
            "usable": value.usable, "reason": value.reason}


def case(seed=942):
    """Fixed 12-state/4-input finite development models, not robot trials."""
    rng = np.random.default_rng(seed)
    for h in HORIZONS:
        n, m = 12, 4
        A = np.repeat((np.eye(n)*.94)[None], h, axis=0)+rng.normal(0,.01,(h,n,n))
        B = rng.normal(0,.03,(h,n,m))
        model = LocalQuadraticModel(A,B,rng.normal(0,.02,(h,n)),rng.normal(size=n),
            np.zeros(n),np.ones(n),np.ones(m)*.1,np.ones(n)*3,
            np.ones(m)*-1,np.ones(m),.05)
        witness, controls = rng.normal(size=(h,n)), rng.uniform(-1,1,(h,m))
        yield model, witness, controls


def measure(generated, iterations=100, seed=942):
    if type(iterations) is not int or iterations < 1:
        raise ValueError("Positive integer iterations required")
    initial_gc = {"enabled": gc.isenabled(), "threshold": list(gc.get_threshold())}
    if not initial_gc["enabled"]:
        raise ValueError("Leave normal garbage collection enabled")
    engines = {"reference": Reference(generated),
               "neighbors": IntervalBounds(generated, variant="neighbors"),
               "neighbors_minmax": IntervalBounds(generated, variant="neighbors_minmax")}
    rows, identities = [], []
    for model, witness, controls in case(seed):
        h = model.cap
        input_digest = hashlib.sha256()
        for array in (*[getattr(model,k) for k in FIELDS], witness, controls):
            input_digest.update(np.ascontiguousarray(array,dtype="<f8").tobytes())
        input_digest.update(struct.pack("!d", model.price))
        bindings = {arm: engine.bind(model) for arm,engine in engines.items()}
        for kind in KINDS:
            args = {"lower":(model,witness),"upper":(model,controls),
                    "floor":(model,h)}[kind]
            values = {arm: signature(getattr(bound,kind)(*args))
                      for arm,bound in bindings.items()}
            if not all(v == values["reference"] for v in values.values()):
                raise ValueError("Interval endpoint/status disagreement before timing")
            identities.append({"horizon":h,"kind":kind,
                               "input_sha256":input_digest.hexdigest(),"returns":values})
            for pass_id,order in enumerate(permutations(ARMS)):
                for position,arm in enumerate(order):
                    function = getattr(bindings[arm],kind)
                    tick = perf_counter_ns()
                    for _ in range(iterations):
                        value = function(*args)
                    elapsed = perf_counter_ns()-tick
                    if signature(value) != values["reference"]:
                        raise ValueError("Interval changed after timed repeated evaluation")
                    rows.append({"horizon":h,"kind":kind,"pass_id":pass_id,
                        "position":position,"arm":arm,"iterations":iterations,
                        "total_ns":elapsed,"mean_ns":elapsed/iterations})
    final_gc = {"enabled":gc.isenabled(),"threshold":list(gc.get_threshold())}
    if final_gc != initial_gc:
        raise ValueError("Garbage collection settings changed")
    summary = []
    for h in HORIZONS:
        for kind in KINDS:
            values = {arm:statistics.median(r["mean_ns"] for r in rows
                       if r["horizon"] == h and r["kind"] == kind and r["arm"] == arm)
                      for arm in ARMS}
            summary.append({"horizon":h,"kind":kind,
                "median_us":{k:v/1000 for k,v in values.items()},
                "speedup_vs_reference":{k:values["reference"]/v for k,v in values.items()}})
    return {"schema":1,"role":"interval_microbenchmark_not_formal_planner_evidence",
        "platform":platform.platform(),"python":sys.version,"numpy":np.__version__,
        "affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        "gc_before":initial_gc,"gc_after":final_gc,"seed":seed,
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol":{"n":12,"m":4,"horizons":list(HORIZONS),"iterations":iterations,
                    "passes":6,"order":"all six permutations, no discarded pass",
                    "timing":"bound evaluator call including Python validation; binding/build excluded"},
        "metadata":{k:v.metadata for k,v in engines.items()},
        "identities":identities,"rows":rows,"summary":summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=942)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Use a new output path; do not overwrite measured evidence")
    result = measure(args.generated,args.iterations,args.seed)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["summary"],indent=2))


if __name__ == "__main__":
    main()
