"""Native preflight for endpoint preservation, proposal fallback and buffer ownership.

These development calls are outside all reported controller timing campaigns.
Proposal closeness is diagnostic only; every online exclusion still requires the
original verified interval and every controller return must match Full bitwise.
"""
import argparse
import json
from pathlib import Path

from experiments.hover_p95.kernel_probe import native_tests, interval_inputs, signature
from experiments.hover_p95_acyclic.kernel_probe import probe
from experiments.hover_p95_acyclic.binding import ReusableEngine
from experiments.hover_p95.backend import FourBounds
from experiments.strict_latency.interval_bounds import IntervalBounds
from experiments.strict_runtime.certificate import PairedBounds


def run(generated):
    endpoint = native_tests(generated / "endpoint")
    proposal = probe(generated / "proposal")
    original = PairedBounds(IntervalBounds(generated / "binding", variant="neighbors"), generated / "binding")
    revised = ReusableEngine(FourBounds(original, generated / "binding"))
    binding_checks = []
    for label, model, witness, controls in interval_inputs():
        a, b = original.bind(model), revised.bind(model)
        for kind, values in (("floor", 1), ("lower", witness), ("upper", controls)):
            expected = signature(getattr(a, kind)(model, values))
            actual = signature(getattr(b, kind)(model, values))
            if actual != expected:
                raise AssertionError((label, kind, expected, actual))
            binding_checks.append({"case": label, "kind": kind, "signature": actual})
    return {"passed": True, "scope": __doc__, "endpoints": endpoint,
            "proposal": proposal, "binding_checks": binding_checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = run(args.generated)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Native interval, proposal and ownership preflight passed", flush=True)
