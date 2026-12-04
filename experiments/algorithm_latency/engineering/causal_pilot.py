"""Causal remaining-horizon pilot with one immediate narrow face certificate.

Independent development prototype, not an admitted implementation. The explicit
search copy changes only lazy PACES candidate order and certificate timing.
Canonical QPs, witnesses, objective ordering and exclusion guards are unchanged.
"""
from time import perf_counter_ns
import numpy as np
from experiments.nonlinear_screen.controller import MARGIN, SearchResult


def causal_lookahead_seed(previous_horizon, elapsed_stages, horizons):
    """Nearest grid point to the remaining causal queue; ties choose smaller N.

    Supply None for a cold request. Only the prior queue length and the actual
    elapsed shift enter this scheduling hint; no future state/outcome is read.
    The search ignores a minimum-grid hint and retains its original cold path.
    """
    grid=tuple(sorted({int(n) for n in horizons}))
    if not grid or min(grid)<1:
        raise ValueError('Expected a nonempty positive horizon grid')
    if isinstance(elapsed_stages,(bool,np.bool_)) or not isinstance(elapsed_stages,(int,np.integer)) or elapsed_stages<0:
        raise ValueError('Expected the actual nonnegative elapsed stage count')
    if previous_horizon is None:return None
    if isinstance(previous_horizon,(bool,np.bool_)) or not isinstance(previous_horizon,(int,np.integer)) or previous_horizon<1:
        raise ValueError('Expected the complete previous control-queue length')
    remaining=max(grid[0],int(previous_horizon)-int(elapsed_stages))
    return min(grid,key=lambda n:(abs(n-remaining),n))


def search(model, pool, horizons, seed, mode, gain, bounder=None, *,
           cheap_bounder=None, policy="adjoint", free_min=3, face_min=3,
           lookahead_seed=None):
    """Original search plus an optional warm lazy scheduling hint.

    ``lookahead_seed`` should be computed by ``causal_lookahead_seed`` from the
    same request's previous queue. None, grid minimum, Full, frontloaded and
    adjoint paths retain the original order. After an active pilot's successful
    free pass, one or two remaining targets may receive the original face
    certificate immediately, seeded by that already solved pilot's controls.
    """
    if type(free_min) is not int or type(face_min) is not int or min(free_min, face_min) < 1:
        raise ValueError("Certificate scheduling thresholds must be positive integers")
    if mode not in ("full", "paces") or policy not in ("lazy", "adjoint"):
        raise ValueError("Unknown horizon-screening mode or policy")
    if (lookahead_seed is not None and (isinstance(lookahead_seed,(bool,np.bool_))
            or not isinstance(lookahead_seed,(int,np.integer)) or lookahead_seed<1)):
        raise ValueError('Expected a positive integer causal pilot or None')
    horizons = tuple(sorted({int(n) for n in horizons}))
    if not horizons or min(horizons) < 1 or max(horizons) > model.cap:
        raise ValueError("Invalid local horizon domain")
    seed = min(horizons, key=lambda n: (abs(n-seed), n))
    pilot=(None if lookahead_seed is None else min(horizons,key=lambda n:(abs(n-lookahead_seed),n)))
    initial = .5*np.sum((model.x0-model.goal)**2*model.q)
    floors = {n: float(initial+model.price*n) for n in horizons}
    pending, solved, rejected = set(horizons), {}, {}
    selected, upper, next_horizon = None, np.inf, seed
    certificate_ns = 0
    order, certificate_failures, evaluations = [], [], []
    cheap_attempts, tight_attempts, free_attempts, face_attempts = 0, 0, 0, 0
    pilot_face_attempts=0
    frontloaded = bool(mode == "paces" and bounder is not None
                      and initial >= model.price*(max(horizons)-min(horizons)))
    pilot_active=bool(mode=='paces' and policy=='lazy' and bounder is not None
                      and not frontloaded and pilot is not None and pilot>min(horizons))
    if mode == "paces" and not frontloaded:
        next_horizon = (pilot if pilot_active else min(pending, key=lambda n: (floors[n], n)))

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
        free_succeeded=False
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
            if (len(pending) >= (free_min if free_attempts == 0 else face_min)
                    and bounder is not None and face_attempts < 1):
                targets = sorted(pending)
                tight_attempts += 1
                try:
                    if free_attempts == 0:
                        free_attempts += 1
                        evaluated = bounder.evaluate(model, targets, face_passes=0)
                        accept(evaluated | {"kind": "forward"}, targets)
                        free_succeeded=True
                    else:
                        face_attempts += 1
                        evaluated = bounder.evaluate(model, targets, answer["controls"], incumbent=upper)
                        accept(evaluated | {"kind": "face"}, targets)
                except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    certificate_failures.append(f"tight {type(exc).__name__}: {exc}")
            # A successful pilot free pass may leave only the cheaper horizon.
            # Reprice the original-box face witness now, before another QP.
            if (pilot_active and len(order)==1 and free_succeeded and 1<=len(pending)<=2
                    and face_attempts==0):
                targets=sorted(pending)
                tight_attempts+=1;face_attempts+=1;pilot_face_attempts+=1
                try:
                    evaluated=bounder.evaluate(model,targets,answer["controls"],incumbent=upper)
                    accept(evaluated | {"kind":"face"},targets)
                except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                    certificate_failures.append(f"pilot-face {type(exc).__name__}: {exc}")
        certificate_ns += perf_counter_ns()-began
        if pending:
            next_horizon = (min(pending, key=lambda n: (floors[n], n))
                            if mode == "paces" else min(pending))
    trace = {"horizons": horizons, "selected_horizon": selected, "local_QP_J": upper,
             "order": order, "candidate_solves": len(solved), "excluded": rejected,
             "certificate_ns": certificate_ns, "certificate_failures": certificate_failures,
             "bound_evaluations": evaluations, "screening_policy": policy,
             "certificate_schedule": {"free_min": free_min, "face_min": face_min},
             "causal_pilot":{"requested_seed":None if lookahead_seed is None else int(lookahead_seed),
                             "grid_seed":pilot,"active":pilot_active,"early_face_attempts":pilot_face_attempts},
             "adjoint_attempts": cheap_attempts, "tight_attempts": tight_attempts,
             "frontloaded_free_pass": frontloaded, "free_attempts": free_attempts,
             "face_attempts": face_attempts,
             "native_qp_ns": sum(v.get("wall_ns", 0) for v in solved.values()),
             "solved": [{"N": n, "J": solved[n]["J"], "iterations": solved[n]["iterations"],
                         "residuals": solved[n]["residuals"],
                         "raw_controls": np.asarray(solved[n]["raw_controls"]),
                         "controls": np.asarray(solved[n]["controls"])} for n in order]}
    return SearchResult(selected, solved[selected], trace)
