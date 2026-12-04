"""Exercise proposal batches, generic fallback and deterministic development timings."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from experiments.certificate_reuse.controller import RequestVerifier
from experiments.first_tick.native_forward import ForwardBounds
from experiments.hover_p95 import backend as previous
from experiments.hover_p95_next import backend as attempted
import weakref
from experiments.hover_p95.kernel_probe import proposal_model, interval_inputs, digest_forward
from experiments.strict_latency.interval_bounds import IntervalBounds
from experiments.strict_runtime.certificate import PairedBounds
from . import backend


def engine(generated, implementation):
    forward = ForwardBounds(generated)
    if implementation is None:
        return forward, {}
    certificate = PairedBounds(IntervalBounds(generated, variant="neighbors"), generated)
    controller = SimpleNamespace(metadata={}, verifier=RequestVerifier(certificate),
                                 bounder=SimpleNamespace(forward=SimpleNamespace(engine=forward)))
    implementation.install(controller, generated)
    return forward, controller.metadata


def compare(left, right, exact=False):
    np.testing.assert_array_equal(left["status"], right["status"])
    for key in ("raw_free_lower", "raw_box_dual", "packed_controls", "packed_multipliers"):
        if exact:
            np.testing.assert_array_equal(left[key], right[key])
        else:
            np.testing.assert_allclose(left[key], right[key], rtol=1e-10, atol=1e-11)


def probe(generated):
    before, _ = engine(generated, previous)
    attempt, _ = engine(generated, attempted)
    after, metadata = engine(generated, backend)
    generic, _ = engine(generated, None)
    timings = []
    for seed in range(8):
        model = proposal_model(seed, bool(seed % 2))
        for count in range(1,10):
            horizons=list(range(60-5*(count-1),61,5))
            for repeat in range(3):
                outputs={}
                arms=(("accepted",before),("attempted",attempt),("corrected",after))
                shift=(seed+count+repeat)%3
                arms=arms[shift:]+arms[:shift]
                for name,bounder in arms:
                    tick=perf_counter_ns()
                    result=bounder.evaluate(model,horizons)
                    elapsed=perf_counter_ns()-tick
                    outputs[name]=result
                    timings.append(dict(seed=seed,sparse=bool(seed%2),count=count,repeat=repeat,
                                        arm=name,elapsed_ns=elapsed,output_sha256=digest_forward(result)))
                compare(outputs["accepted"],outputs["corrected"])
                compare(outputs["attempted"],outputs["corrected"],exact=True)
    model = proposal_model(0, True)
    edge = []
    for label, horizons in (("one_target",[30]), ("eight_targets",[1,5,10,20,30,40,50,60]),
                            ("nine_targets",[1,5,10,15,20,30,40,50,60]),
                            ("unsorted",[50,30,60,35]), ("duplicates",[30,30,40,30,60,40,40,30])):
        left = generic if len(horizons)>8 else before
        a, b = left.evaluate(model,horizons), after.evaluate(model,horizons)
        compare(a,b,exact=len(horizons)>8)
        edge.append(dict(case=label, horizons=horizons, status=b["status"].tolist(),
                         generic_fallback_exact=len(horizons)>8, output_sha256=digest_forward(b)))
    for label, local, _, _ in interval_inputs():
        if label not in ("dimension_fallback","least_subnormal","tiny","signed_zero"):
            continue
        horizons = [1,local.cap]
        a,b=generic.evaluate(local,horizons),after.evaluate(local,horizons)
        exact = label=="dimension_fallback"
        compare(a,b,exact=exact)
        edge.append(dict(case=label,status=b["status"].tolist(),generic_fallback_exact=exact,
                         output_sha256=digest_forward(b)))
    huge = replace(model, A=np.full_like(model.A, 1.e150))
    a,b=generic.evaluate(huge,[30,60]),after.evaluate(huge,[30,60])
    compare(a,b,exact=True)
    edge.append(dict(case="overflow_fallback", status=b["status"].tolist(), generic_fallback_exact=True,
                     output_sha256=digest_forward(b)))
    for horizons in ([],[0],[61],[1.5]):
        errors=[]
        for bounder in (before,after):
            try:
                bounder.evaluate(model,horizons)
            except (ArithmeticError,ValueError,TypeError) as exc:
                errors.append(type(exc).__name__)
            else:
                raise AssertionError("Expected invalid horizon rejection")
        if errors[0]!=errors[1]:
            raise AssertionError(errors)
        edge.append(dict(case="invalid_targets",horizons=horizons,error=errors[0]))
    base=PairedBounds(IntervalBounds(generated,variant="neighbors"),generated)
    four=previous.FourBounds(base,generated)
    from .binding import ReusableEngine
    reusable=ReusableEngine(four)
    releases=[]
    for _ in range(64):
        bound=reusable.bind(model)
        output=weakref.ref(bound._output)
        bound.floor(model,1)
        del bound
        releases.append(output() is None)
    if not all(releases):
        raise AssertionError("Output storage survived request binding release")
    return dict(passed=True,output_buffers_released_without_collection=len(releases),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope="Proposal engineering test on CPU 5; complete measured controller outcomes audited separately",
                paired_development_calls=len(timings)//3,development_calls=timings,edge_checks=edge,
                optimized_metadata=metadata)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=probe(args.generated)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Verified",result["paired_development_calls"],"paired batches and",len(result["edge_checks"]),"edge checks")
