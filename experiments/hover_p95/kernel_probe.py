"""Compare registered and accelerated arithmetic on deterministic CPU inputs."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from experiments.dispatch_latency.engineering.column_micro import model as proposal_model
from experiments.first_tick.native_forward import ForwardBounds
from experiments.nonlinear_screen.bounds import LocalQuadraticModel
from experiments.strict_latency.interval_bounds import IntervalBounds
from experiments.strict_latency.interval_probe import case, signature
from experiments.strict_runtime.certificate import PairedBounds
from .backend import FourBounds, install_proposals


def interval_inputs():
    for seed in range(10):
        for model, witness, controls in case(seed):
            yield f"dense_{seed}_{model.cap}", model, witness, controls
    initial, witness, controls = next(case())
    for label, tiny in (("signed_zero", -0.), ("least_subnormal", np.nextafter(0., 1.)),
                        ("tiny", 2.**-520)):
        model = replace(initial, A=np.full_like(initial.A, tiny), B=np.full_like(initial.B, -tiny),
                        d=np.full_like(initial.d, tiny), x0=np.full(12, -tiny),
                        goal=np.zeros(12), price=0.)
        yield label, model, np.full_like(witness, tiny), np.full_like(controls, -tiny)
    oversized = np.array(initial.A)
    oversized[0, 0, 0] = 2.**21
    yield "magnitude_fallback", replace(initial, A=oversized), witness, controls
    short = LocalQuadraticModel(initial.A[:, :3, :3], initial.B[:, :3, :2], initial.d[:, :3],
                                initial.x0[:3], initial.goal[:3], initial.q[:3], initial.r[:2],
                                initial.qf[:3], initial.umin[:2], initial.umax[:2], initial.price)
    yield "dimension_fallback", short, witness[:, :3], controls[:, :2]
    outside = controls.copy()
    outside[-1, -1] = np.nextafter(initial.umax[-1], np.inf)
    yield "outside_motor_box", initial, witness, outside
    nonfinite = witness.copy()
    nonfinite[0, 2] = np.nan
    yield "nonfinite_witness", initial, nonfinite, controls


def digest_forward(result):
    digest = hashlib.sha256()
    for key in ("status", "raw_free_lower", "raw_box_dual", "packed_controls", "packed_multipliers"):
        digest.update(np.ascontiguousarray(result[key]).tobytes())
    return digest.hexdigest()


def native_tests(generated):
    baseline = PairedBounds(IntervalBounds(generated, variant="neighbors"), generated)
    fast = FourBounds(baseline, generated)
    intervals = []
    for label, model, witness, controls in interval_inputs():
        previous, revised = baseline.bind(model), fast.bind(model)
        for kind, values in (("upper", controls), ("lower", witness)):
            expected = signature(getattr(previous, kind)(model, values))
            actual = signature(getattr(revised, kind)(model, values))
            if actual != expected:
                raise AssertionError((label, kind, expected, actual))
            intervals.append(dict(input=label, kind=kind, **actual))
    reference_forward = ForwardBounds(generated)
    revised_forward = ForwardBounds(generated)
    controller = SimpleNamespace(metadata={}, bounder=SimpleNamespace(forward=SimpleNamespace(engine=revised_forward)))
    install_proposals(controller, generated, fast)
    timings = []
    for seed in range(16):
        model = proposal_model(seed, bool(seed % 2))
        for repeat in range(3):
            results = {}
            for name in (("previous", "revised") if (seed+repeat) % 2 == 0 else ("revised", "previous")):
                engine = reference_forward if name == "previous" else revised_forward
                t = perf_counter_ns()
                result = engine.evaluate(model, range(30, 61, 5))
                ns = perf_counter_ns()-t
                results[name] = result
                timings.append(dict(seed=seed, repeat=repeat, sparse=bool(seed % 2),
                                    arm=name, elapsed_ns=ns, sha256=digest_forward(result)))
            for key in ("raw_free_lower", "raw_box_dual", "packed_controls", "packed_multipliers"):
                np.testing.assert_allclose(results["revised"][key], results["previous"][key],
                                           rtol=1e-10, atol=1e-11)
            np.testing.assert_array_equal(results["revised"]["status"], results["previous"]["status"])
    short_model = next(m for label, m, _, _ in interval_inputs() if label == "dimension_fallback")
    previous = reference_forward.evaluate(short_model, [5, 10])
    revised = revised_forward.evaluate(short_model, [5, 10])
    if digest_forward(previous) != digest_forward(revised):
        raise AssertionError("Generic proposal fallback changed")
    return {"scope": "Development CPU arithmetic and forward-only timings; independent of closed-loop outcomes",
            "interval_pairs": len(intervals), "interval_results": intervals,
            "generic_proposal_sha256": digest_forward(previous), "paired_forward_calls": len(timings)//2,
            "forward_development_calls": timings, "interval_engine": fast.metadata,
            "proposal_engine": controller.metadata["hover_p95_proposal"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = native_tests(args.generated)
    with args.out.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
    print(f"Verified {data['interval_pairs']} interval pairs and {data['paired_forward_calls']} proposal pairs.")
