"""Use the incumbent's active motor limits to propose one original-box dual batch.

The common active pattern costs no free relaxation to obtain. Eligibility
requires one active motor within the prefix common to every proposed horizon.
The ordinary free path handles inactive, unsupported and failed cases.
Only the existing per-horizon strict interval check can exclude a candidate.
"""
import numpy as np


def active_prefix(seed, targets, model, tol):
    common = np.asarray(seed)[:min(targets)]
    return np.any(common >= model.umax-tol) or np.any(common <= model.umin+tol)


def propose(kernel, model, targets, seed, tol):
    # The shared-face kernel reads seed wherever present. Any extension is
    # proposed interior and gets no active bound. These synthetic seeds are
    # discarded after this call and never serve as free witnesses or QP seeds.
    neutral = np.broadcast_to(np.clip(0.0, model.umin, model.umax),
                              (max(targets), len(model.r)))
    cache = {h: (None, None, neutral[:h]) for h in targets}
    shared = kernel.evaluate(model, targets, seed, cache, passes=1,
                             face_tolerance=tol, cutoff=np.inf, diagnostics=True)
    status = shared["shared_status"]
    scores = shared["raw_face_dual"]
    multipliers = shared["multipliers"]
    if (len(status) != len(targets) or len(scores) != len(targets)
            or len(multipliers) != len(targets) or not np.all(status == 1)
            or not np.isfinite(scores).all()):
        raise ValueError("Incomplete incumbent-face proposal")
    return {h:(float(score), witness)
            for h, score, witness in zip(targets, scores, multipliers)}, shared["counters"]


INIT = "    fallback_horizon = pilot if pilot is not None else seed"
CALLS = """        prepare_free()
        certify_free()
        prepare_face()
        certify_face()
"""
NEW_CALLS = """        if (not free_attempts and not face_attempts
                and len(order) == 1 and 0 < len(pending) <= (len(horizons)-1 if cold_start else 3)
                and getattr(bounder, "shared_face", None) is not None):
            from optimizer import direct_face
            direct_targets = sorted(pending)
            midpoint = max(1, unit_cost//2)
            prior_lower = times["dual_validation_ns"]//max(1,admitted)
            if (affordable(midpoint + len(direct_targets)*prior_lower)
                    and direct_face.active_prefix(answer["controls"], direct_targets,
                                                  model, bounder.face_tolerance)):
                face_attempts += 1
                try:
                    direct, counters = measured("face_generation_ns", lambda:
                        direct_face.propose(bounder.shared_face, model, direct_targets,
                                            answer["controls"], bounder.face_tolerance))
                    face_proposals.update(direct)
                    proposals.update({target:entry[0] for target,entry in direct.items()})
                    direct_ready = True
                    face_diagnostics.append({"targets":direct_targets, "passes":1,
                        "source":"incumbent_motor_faces", "kernel_counters":counters,
                        "legacy_bounds_used":False})
                except (ArithmeticError, ValueError, RuntimeError, TypeError, KeyError,
                        np.linalg.LinAlgError) as exc:
                    failures.append(f"direct face {type(exc).__name__}: {exc}")
        if not direct_ready:
            prepare_free()
            certify_free()
            prepare_face()
        certify_face()
"""


def specialize(source):
    if source.count(INIT) != 1 or source.count(CALLS) != 1:
        raise ValueError("Unrecognized certified search for direct-face admission")
    return source.replace(INIT, "    direct_ready = False\n"+INIT).replace(CALLS, NEW_CALLS)
