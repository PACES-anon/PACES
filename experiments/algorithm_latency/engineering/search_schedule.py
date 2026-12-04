"""Narrow-pending certificate scheduling for the unchanged canonical QP family.

Explicit copy of the frozen search. Only the free/face scheduling thresholds
are parameterized; strict guards, ordering, canonical solves and failure paths
are unchanged. Full mode never invokes a bounder.
"""
from time import perf_counter_ns
import numpy as np
from experiments.nonlinear_screen.controller import MARGIN, SearchResult


def search(model, pool, horizons, seed, mode, gain, bounder=None, *,
           cheap_bounder=None, policy="adjoint", free_min=3, face_min=3):
    """Exact finite-family selection; scheduling alone changes between modes.

    ``lazy`` uses an objective-scale gate and the inexpensive fixed-initial-cost
    floor before deciding when to run the established expensive certificate.
    ``adjoint`` inserts one native witness transfer in the lazy branch.  Neither policy changes
    the QP, horizon grid, objective order, or numerical acceptance thresholds.
    """
    if type(free_min) is not int or type(face_min) is not int or min(free_min, face_min) < 1:
        raise ValueError("Certificate scheduling thresholds must be positive integers")
    if mode not in ("full", "paces") or policy not in ("lazy", "adjoint"):
        raise ValueError("Unknown horizon-screening mode or policy")
    horizons = tuple(sorted({int(n) for n in horizons}))
    if not horizons or min(horizons) < 1 or max(horizons) > model.cap:
        raise ValueError("Invalid local horizon domain")
    seed = min(horizons, key=lambda n: (abs(n-seed), n))
    initial = .5*np.sum((model.x0-model.goal)**2*model.q)
    floors = {n: float(initial+model.price*n) for n in horizons}
    pending, solved, rejected = set(horizons), {}, {}
    selected, upper, next_horizon = None, np.inf, seed
    certificate_ns = 0
    order, certificate_failures, evaluations = [], [], []
    cheap_attempts, tight_attempts, free_attempts, face_attempts = 0, 0, 0, 0
    # Spending one unnecessary seed QP is costly away from the target.  Use the
    # unavoidable initial-state charge relative to the ENTIRE grid time-price
    # spread to choose between eager and lazy scheduling.  This dimensionless
    # objective comparison never excludes a horizon and has no fitted threshold.
    frontloaded = bool(mode == "paces" and bounder is not None
                      and initial >= model.price*(max(horizons)-min(horizons)))
    if mode == "paces" and not frontloaded:
        # The lazy region is selected by current objective scales, so prioritize
        # the smallest current floor, not a stale previous-horizon incumbent.
        next_horizon = min(pending, key=lambda n: (floors[n], n))

    def exclude():
        guard = MARGIN*max(1., abs(upper))
        for n in sorted(pending):
            if floors[n] > upper+guard:
                rejected[n] = {"lower": floors[n], "upper": upper, "guard": guard}
        pending.difference_update(rejected)

    def accept(evaluated, targets):
        values = np.asarray(evaluated["values"], dtype=float)
        if values.shape != (len(targets),):
            raise ValueError("Certificate does not cover requested targets")
        evaluations.append(evaluated)
        for n, value in zip(targets, values, strict=True):
            # NaN/+inf are failed evidence, never numerical infeasibility proofs.
            if np.isfinite(value):
                floors[n] = max(floors[n], float(value))
        exclude()

    if frontloaded:
        began = perf_counter_ns()
        free_attempts += 1
        tight_attempts += 1
        try:
            evaluated = bounder.evaluate(model, horizons, face_passes=0)
            accept(evaluated | {"kind": "forward"}, horizons)
            next_horizon = min(pending, key=lambda n: (floors[n], n))
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            certificate_failures.append(f"free {type(exc).__name__}: {exc}")
        certificate_ns += perf_counter_ns()-began

    while pending:
        N = next_horizon
        answer = pool.solve(model, N)
        if answer.get("error") or answer["status"] != 0:
            raise ArithmeticError(f"Unresolved local horizon {N}: {answer.get('error', answer['status'])}")
        J = float(answer["J"])
        if not np.isfinite(J):
            raise ArithmeticError("Nonfinite local-QP objective")
        solved[N] = answer
        order.append(N)
        pending.remove(N)
        if selected is None or (J, N) < (upper, selected):
            selected, upper = N, J
        began = perf_counter_ns()
        if mode == "paces":
            exclude()
            if (pending and not frontloaded and policy == "adjoint"
                    and cheap_bounder is not None and cheap_attempts < 1):
                targets = sorted(pending)
                cheap_attempts += 1
                try:
                    accept(cheap_bounder.evaluate(model, targets, answer["states"], gain), targets)
                except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    certificate_failures.append(f"adjoint {type(exc).__name__}: {exc}")
            # Schedule existing evidence independently for the first free and
            # optional face callbacks. This threshold never excludes a target.
            if (len(pending) >= (free_min if free_attempts == 0 else face_min)
                    and bounder is not None and face_attempts < 1):
                targets = sorted(pending)
                tight_attempts += 1
                try:
                    if free_attempts == 0:
                        free_attempts += 1
                        evaluated = bounder.evaluate(model, targets, face_passes=0)
                        accept(evaluated | {"kind": "forward"}, targets)
                    else:
                        face_attempts += 1
                        evaluated = bounder.evaluate(model, targets, answer["controls"], incumbent=upper)
                        accept(evaluated | {"kind": "face"}, targets)
                except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    certificate_failures.append(f"tight {type(exc).__name__}: {exc}")
        certificate_ns += perf_counter_ns()-began
        if pending:
            next_horizon = (min(pending, key=lambda n: (floors[n], n))
                            if mode == "paces" else min(pending))
    trace = {"horizons": horizons, "selected_horizon": selected, "local_QP_J": upper,
             "order": order, "candidate_solves": len(solved), "excluded": rejected,
             "certificate_ns": certificate_ns, "certificate_failures": certificate_failures,
             "bound_evaluations": evaluations, "screening_policy": policy,
             "certificate_schedule": {"free_min": free_min, "face_min": face_min},
             "adjoint_attempts": cheap_attempts, "tight_attempts": tight_attempts,
             "frontloaded_free_pass": frontloaded, "free_attempts": free_attempts,
             "face_attempts": face_attempts,
             "native_qp_ns": sum(v.get("wall_ns", 0) for v in solved.values()),
             "solved": [{"N": n, "J": solved[n]["J"], "iterations": solved[n]["iterations"],
                         "residuals": solved[n]["residuals"],
                         "raw_controls": np.asarray(solved[n]["raw_controls"]),
                         "controls": np.asarray(solved[n]["controls"])} for n in order]}
    return SearchResult(selected, solved[selected], trace)
