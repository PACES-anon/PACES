"""PACES only: certify a suffix from the first canonical QP's multipliers.

For a witness whose last row is exactly zero, the dual endpoint term vanishes.
Extending this witness with zeros leaves every earlier term in the affine
dual unchanged. Extra input-box and state costs have nonnegative minima.
Consequently D_h(y) + price*(T-h) is a lower bound for every T >= h.
The existing binary64 interval verifier supplies the lower endpoint at h.
The taper only proposes a witness; every exclusion uses the strict comparator.
"""
from functools import lru_cache
from math import inf, isfinite, nextafter

import numpy as np


@lru_cache(maxsize=7)
def taper(horizon):
    weights = np.minimum(1.0, np.arange(horizon-1, -1, -1, dtype=float)/15.0)
    weights.flags.writeable = False
    return weights[:, None]


def witness_for(answer, horizon, nstate):
    multipliers = np.asarray(answer.get("multipliers"))
    if multipliers.shape != (horizon, nstate) or multipliers.dtype != np.float64:
        raise ValueError("No canonical QP multipliers for the current model")
    witness = multipliers*taper(horizon)
    # Explicitly require the exact zero endpoint. Non-finite arithmetic
    # elsewhere is rejected by the interval engine before its C call.
    if not np.all(witness[-1] == 0.0):
        raise ValueError("Prefix witness has a nonzero or nonfinite endpoint")
    return witness


def extended_lower(lower, price, steps):
    if not isfinite(lower) or not isfinite(price) or price < 0 or not 0 < steps <= 2**53:
        return -inf
    extra = nextafter(price*float(steps), -inf)
    value = nextafter(lower+extra, -inf)
    return value if isfinite(value) else -inf


ANCHOR = """        exclude()
        prepare_free()
        certify_free()
"""

SEARCH = """        exclude()
        if (len(order) == 1 and sum(target > n for target in pending) >= 2
                and affordable()):
            from optimizer import prefix_cert
            try:
                prefix_y = measured("witness_generation_ns", lambda:
                    prefix_cert.witness_for(answer, n, len(model.q)))
                witness_count += 1
                if affordable():
                    lower_calls += 1
                    admitted += 1
                    prefix = measured("dual_validation_ns", lambda:
                        verifier.lower(model, prefix_y, horizon=n))
                    if _finite_interval(prefix):
                        suffix_floors = {}
                        for target in sorted(pending):
                            if target > n:
                                value = prefix_cert.extended_lower(
                                    float(prefix.lower), float(model.price), target-n)
                                if np.isfinite(value):
                                    floors[target] = max(floors[target], value)
                                    suffix_floors[target] = value
                        evaluations.append({"kind":"verified_zero_terminal_prefix",
                            "horizon":n, "lower":float(prefix.lower),
                            "upper":float(prefix.upper), "suffix_floors":suffix_floors})
                        exclude()
                    else:
                        failures.append("prefix interval: "+str(prefix.reason))
            except (ArithmeticError, ValueError, TypeError, RuntimeError) as exc:
                failures.append(f"prefix witness {type(exc).__name__}: {exc}")
        prepare_free()
        certify_free()
"""


def specialize(source):
    if source.count(ANCHOR) != 1:
        raise ValueError("Unrecognized strict search insertion point")
    return source.replace(ANCHOR, SEARCH)
