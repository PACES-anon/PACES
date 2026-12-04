"""Independent PACES audit: recompute precisely the original verifier's compared fields.

The common solver-side validator still produces all diagnostic fields, including
the nominal trajectory defect. In the historical independent audit that diagnostic
was recomputed with a separate sweep, discarded, and had no delivery predicate.
"""
import functools
import hashlib
from pathlib import Path
from types import FunctionType, SimpleNamespace
import numpy as np
from experiments.fixed_nmpc import run as reference
from experiments.dispatch_latency import audit_policy

backend = reference.backend
case_for_audit = functools.lru_cache(maxsize=55)(backend.case_for)
CANONICAL_SOURCES = (
    (reference, "27bdb18fbd27e1bcbc55805e4b10ce569052df79cb1944f727415eeb1d6d6c24"),
    (backend, "769bc61a3738036da4409a5d46fc296adaf61b12f14f4da4525fcfdc145b3374"),
    (audit_policy, "27a7a371801dc1157c60ad2af221f22a409d6e38e67eeb3e2b751ff63061a2eb"),
)


def checked_fields(state, record):
    horizon = record["T"]
    if not isinstance(horizon, (int, np.integer)) or not 6 <= horizon <= 60:
        raise ValueError("Invalid candidate horizon")
    raw = np.asarray(record.get("raw_queue", record["queue"]), dtype=float)
    if raw.shape != (horizon, 4) or not np.isfinite(raw).all():
        raise ArithmeticError("Invalid full raw motor queue")
    violation = float(max(0., np.max(-raw), np.max(raw-backend.MAX_MOTOR)))
    if violation > reference.design.MAX_CORRECTION:
        raise ArithmeticError(f"Raw motor excursion {violation} exceeds repair cap")
    queue = np.clip(raw, 0., backend.MAX_MOTOR)
    reference.physical.checked_motors(queue)
    observed = reference.physical.relative(np.asarray(state)) + backend.GOAL
    states = backend.rollout(observed, queue-backend.MID)
    nominal = np.asarray(record.get("nominal_states", states), dtype=float)
    if nominal.shape != states.shape or not np.isfinite(nominal).all():
        raise ArithmeticError("Invalid nominal prediction array")
    cost = backend.objective(case_for_audit(horizon), states, queue-backend.MID)
    if not np.isfinite(record["J"]) or not np.isfinite(cost):
        raise ArithmeticError("Nonfinite predicted cost")
    return dict(queue=queue, raw_queue=raw, states=states, common_rollout_J=cost,
                correction=float(np.max(np.abs(queue-raw))), raw_box_violation=violation,
                raw_violating_motor_samples=int(np.count_nonzero((raw<0.) | (raw>backend.MAX_MOTOR))),
                material_raw_violating_motor_samples=int(np.count_nonzero(
                    (raw < -1e-6) | (raw > backend.MAX_MOTOR + 1e-6))))


def make_verifier():
    for module, expected in CANONICAL_SOURCES:
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Canonical queue audit source changed: {module.__name__}")
    original = audit_policy.verify_nonlinear_queue
    bound = dict(original.__globals__,
                 reference=SimpleNamespace(validate_queue=checked_fields, design=reference.design))
    return FunctionType(original.__code__, bound, original.__name__)


def install():
    audit_policy.verify_nonlinear_queue = make_verifier()
