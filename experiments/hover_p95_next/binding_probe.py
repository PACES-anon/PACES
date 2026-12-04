"""Check the reusable binding against the previous interval backend and time paired calls."""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from experiments.hover_p95.kernel_probe import interval_inputs, signature
from experiments.hover_p95.backend import FourBounds
from experiments.strict_runtime.certificate import PairedBounds
from experiments.strict_latency.interval_bounds import IntervalBounds
from .binding import ReusableEngine


def probe(generated):
    old = FourBounds(PairedBounds(IntervalBounds(generated, variant="neighbors"), generated), generated)
    new = ReusableEngine(old)
    checks = []
    for label, model, witness, controls in interval_inputs():
        a, b = old.bind(model), new.bind(model)
        for kind, value in (("upper", controls), ("lower", witness), ("floor", 1)):
            expected = signature(getattr(a,kind)(model,value))
            actual = signature(getattr(b,kind)(model,value))
            assert actual == expected, (label, kind, actual, expected)
            checks.append(dict(label=label, kind=kind, signature=actual))
        for args in ((replace(model),witness,1,"lower"), (model,witness,True,"lower"),
                     (model,witness,model.cap+1,"lower"),(model,witness[:0],1,"lower")):
            errors = []
            for bound in (a,b):
                try:
                    bound._evaluate(*args)
                except ValueError as exc:
                    errors.append(str(exc))
            assert len(errors)==2 and errors[0]==errors[1]
    model, witness, controls = next((m,y,u) for label,m,y,u in interval_inputs() if label.startswith("dense_0_"))
    # A failed evaluation cannot leave a usable stale interval in the reused buffer.
    checks_after_failure = 0
    a, b = old.bind(model), new.bind(model)
    bad = witness.copy()
    bad[0,0] = np.nan
    outside = controls.copy()
    outside[-1,-1] = np.nextafter(model.umax[-1], np.inf)
    for kind, values in (("lower",bad), ("lower",witness),
                         ("upper",outside), ("upper",controls),
                         ("lower",np.asfortranarray(witness)),
                         ("upper",np.asfortranarray(controls))):
        assert signature(getattr(a,kind)(model,values)) == signature(getattr(b,kind)(model,values))
        checks_after_failure += 1
    timers = defaultdict(list)
    a,b = old.bind(model),new.bind(model)
    for i in range(1000):
        for name,bound in (("previous",a),("reusable",b)) if i%2 else (("reusable",b),("previous",a)):
            began=perf_counter_ns()
            bound.floor(model,1)
            bound.upper(model,controls)
            for _ in range(6):
                bound.lower(model,witness)
            timers[name].append(perf_counter_ns()-began)
    return dict(passed=True,checks=checks,validation_checks=len(checks),
                batch="One floor, one upper and six lower evaluations on the same immutable model",
                failure_recovery_checks=checks_after_failure, paired_batches=len(timers["previous"]),median_ns={k:median(v) for k,v in timers.items()},
                timing_ns=dict(timers),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                binding_sha256=new.metadata["output_binding_sha256"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(probe(args.generated),indent=2,allow_nan=False)+"\n")
