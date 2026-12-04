"""Three horizon policies over the unchanged, recovered Scout wheel QP.

The fixed policy selects one original candidate, rather than changing the
problem's horizon domain or introducing a different solver/control recovery.
Template construction is offline; every observation-dependent solve and
recovery stays inside ``plan``.  Historical Scout screening uses numerical
guards, not the separate strict motor-box interval verifier.
"""

from operator import index
from time import perf_counter_ns

import numpy as np

from experiments.adaptive_reach.planner import model_key
from experiments.multistep_reach import scout
from experiments.scout_recovery.paired import inspect_queue
from experiments.scout_recovery.planner import RecoveryPrepared, _Stats, _first_step
from experiments.scout_tail.planner import TailPrepared


METHODS = ("full", "paces", "fixed")
ERRORS = (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)


def make_template():
    """The same template selected by scout_turn.closed_loop.make_template."""
    return next(case for case in scout.cases() if case.umax[0] == 1.)


def _horizon(template, value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("A fixed horizon must be an integer candidate, not a flag")
    try:
        t = index(value)
    except TypeError as exc:
        raise ValueError("A fixed horizon must be an integer candidate") from exc
    if not template.first <= t <= template.cap:
        raise ValueError("Fixed horizon lies outside the unchanged candidate domain")
    return t


def _candidate(prepared, case, horizon):
    """Recover a single canonical candidate using the full search's templates."""
    started = perf_counter_ns()
    prepared._check(case)
    if not np.isfinite(case.x0).all():
        raise ValueError("Nonfinite Scout observation")
    _first_step(case)
    stats = _Stats()
    token = prepared.templates.stats.set(stats)
    try:
        cost, controls, states, violation = prepared.templates.solve(
            case, horizon, case.A @ case.x0)
        queue = np.ascontiguousarray(
            prepared.platform.command_queue(case, controls, states)).copy()
    finally:
        prepared.templates.stats.reset(token)
    wheels = case.x0[2:4]
    return dict(
        T=horizon, K=horizon, J=cost, qps=1, screened=0,
        candidates={horizon: cost}, bounds={}, horizon_lowers={}, queue=queue,
        controls=controls.copy(), states=states.copy(), violation=violation,
        bound_ms=0., gate_ms=0., cache_build_ms=0., reach_enabled=False,
        dual_transfers=0, overspeed_mps=float(max(
            0., np.max(case.xmin[2:4]-wheels), np.max(wheels-case.xmax[2:4]))),
        repaired_candidates=len(stats.repaired),
        selected_repaired=horizon in stats.repaired,
        max_control_correction=stats.max_control_correction,
        max_repaired_cost_change=stats.max_repaired_cost_change,
        latency_ms=(perf_counter_ns()-started)/1e6,
    )


class Controller:
    """A serial controller with one frozen horizon policy and original settings.

    ``method_unused`` and ``gate`` permit the common observation recorder's
    call signature. They never change this instance's frozen method.
    """

    def __init__(self, template, method, horizon=None, *, prepared=None):
        if method not in METHODS:
            raise ValueError(f"Unknown Scout horizon policy {method}")
        if method == "fixed":
            horizon = _horizon(template, horizon)
        elif horizon is not None:
            raise ValueError("Only the fixed policy accepts a selected horizon")
        started = perf_counter_ns()
        self.method = method
        self.horizon = horizon
        self.key = model_key(template)
        if prepared is not None:
            if method != "fixed" or type(prepared) is not RecoveryPrepared or prepared.key != self.key:
                raise ValueError("Only fixed policies can share matching canonical recovery templates")
            # Development may share observation-independent sparse tables across
            # its horizon grid. raw_solution creates a fresh native solver on
            # every candidate call: no numerical warm state crosses policies.
            self.prepared = prepared
        else:
            self.prepared = TailPrepared(template) if method == "paces" else RecoveryPrepared(template)
        self.setup_ms = (perf_counter_ns()-started)/1e6

    def plan(self, case, method_unused=None, gate=None):
        if self.method == "fixed":
            return _candidate(self.prepared, case, self.horizon)
        return self.prepared.plan(case, "screen" if self.method == "paces" else "full")


def _same_queue(first, second):
    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape:
        return False, None
    return bool(np.array_equal(a, b)), float(np.max(np.abs(a-b), initial=0.))


def _record(result):
    return {"T": int(result["T"]), "J": float(result["J"]),
            "qps": int(result["qps"]), "queue": result["queue"].tolist()}


def audit_input(case, fixed_horizon, controllers=None):
    """Audit one frozen QP input outside performance timing.

    Full/PACES must preserve the whole winning queue. Fixed N is compared to
    the canonical full-search candidate at N, not to the variable-horizon
    winner. Full enumeration records every candidate score; an independent
    candidate call recovers the complete N-step reference queue. The original
    Scout exhaustive-score oracle also checks every lower bound and exclusion
    with its historical numerical allowance; this is not interval certification.
    """
    t = _horizon(case, fixed_horizon)
    if controllers is None:
        controllers = {m: Controller(case, m, t if m == "fixed" else None) for m in METHODS}
    if set(controllers) != set(METHODS) or any(
        ctl.method != m or ctl.key != model_key(case) or
        (m == "fixed" and ctl.horizon != t) for m, ctl in controllers.items()
    ):
        raise ValueError("Audit controllers differ from the requested model or policies")
    # A failed call must not prevent independent calls from exposing a status
    # mismatch. Matching failure diagnostics are a separate audit outcome:
    # they assert neither feasible-output equality nor infeasibility.
    results, failures = {}, {}
    calls = {m: (lambda mode=m: controllers[mode].plan(case)) for m in METHODS}
    calls["fixed_reference"] = lambda: _candidate(controllers["full"].prepared, case, t)
    for name, call in calls.items():
        try:
            results[name] = call()
        except ERRORS as exc:
            failures[name] = dict(
                error=repr(exc), error_type=f"{type(exc).__module__}.{type(exc).__qualname__}")
    if failures:
        all_failed = len(failures) == len(calls)
        same_error = all_failed and len({(r["error_type"], r["error"])
                                        for r in failures.values()}) == 1
        return dict(
            passed=bool(same_error), status="matching_unresolved" if same_error else "status_mismatch",
            identity_scope="Failure diagnostics only; no feasible queue, optimum or infeasibility claim",
            checks=dict(all_calls_unresolved=all_failed, failure_status_identity=bool(same_error)),
            model_key=model_key(case), x0=case.x0.tolist(), fixed_horizon=t,
            **{name: failures[name] if name in failures else _record(results[name]) for name in calls},
        )
    full, paces, fixed = (results[m] for m in METHODS)
    canonical = results["fixed_reference"]
    curve = {int(n): float(j) for n, j in full["candidates"].items()}
    domains = sorted(curve) == list(range(case.first, case.cap+1))
    winner = min(curve, key=lambda n: (curve[n], n))
    variable_queue, variable_error = _same_queue(full["queue"], paces["queue"])
    fixed_queue, fixed_error = _same_queue(fixed["queue"], canonical["queue"])
    # Reuse the independently recovered exhaustive-curve audit, including its
    # exact historical allowance: lower <= cost + 1e-8*max(1, abs(cost)). Every
    # skipped horizon must additionally satisfy lower > incumbent + guard.
    # This diagnostic compares against recovered numerical scores, not unknown
    # exact optima, and must not be labelled as a strict numerical certificate.
    from experiments.scout_settle.oracle import compare_curves
    screen_valid, screen_rows = compare_curves(case, full, full, paces)
    physical = {m: inspect_queue(case, result) for m, result in results.items()}
    physically_valid = all(
        all(p[name] == 0. for name in ("speed_excess", "command_excess", "acceleration_excess"))
        and p["replay_cost_error"] <= 1e-8 for p in physical.values())
    checks = dict(
        full_candidate_domain=domains,
        full_earliest_winner=(winner == full["T"] and curve[winner] == full["J"]),
        full_paces_horizon=(full["T"] == paces["T"]),
        full_paces_objective=(full["J"] == paces["J"]),
        full_paces_complete_queue=variable_queue,
        paces_numerical_screen_audit=screen_valid,
        paces_lower_scores_within_allowance=all(r["bound_valid"] for r in screen_rows),
        paces_skipped_candidates_excluded=all(r["exclusion_valid"] for r in screen_rows),
        paces_visited_candidate_costs=all(r["candidate_matches"] for r in screen_rows),
        fixed_horizon=(fixed["T"] == t),
        fixed_one_candidate=(fixed["qps"] == 1),
        fixed_reference_cost=(fixed["J"] == canonical["J"] == curve[t]),
        fixed_reference_complete_queue=fixed_queue,
        physical_queue_checks=physically_valid,
    )
    return dict(
        passed=bool(all(checks.values())), checks=checks,
        status="matched_plans" if all(checks.values()) else "plan_mismatch",
        identity_scope="Complete recovered plans and the recorded numerical screening diagnostics",
        model_key=model_key(case), x0=case.x0.tolist(), fixed_horizon=t,
        full=_record(full), paces=_record(paces), fixed=_record(fixed),
        fixed_reference=_record(canonical),
        full_candidate_costs={str(n): j for n, j in curve.items()},
        screen_audit=dict(
            scope="Exhaustive recovered-score diagnostic; not strict interval certification",
            relative_score_allowance=1e-8, incumbent_guard=float(paces["guard"]),
            lower_scores_checked=len(screen_rows),
            evaluated_candidates=sum(r["visited"] for r in screen_rows),
            skipped_candidates=sum(not r["visited"] for r in screen_rows),
            maximum_positive_bound_excess=max(
                [0.] + [r["lower_bound"]-r["exhaustive_cost"] for r in screen_rows]),
            maximum_positive_scaled_bound_excess=max(
                [0.] + [(r["lower_bound"]-r["exhaustive_cost"])/max(1.,abs(r["exhaustive_cost"]))
                        for r in screen_rows]),
            horizons=screen_rows,
        ),
        full_paces_queue_max_error=variable_error,
        fixed_reference_queue_max_error=fixed_error,
        fixed_minus_full_objective=float(fixed["J"]-full["J"]),
        physical=physical,
    )
