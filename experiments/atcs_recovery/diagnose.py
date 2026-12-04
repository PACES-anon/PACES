"""Reconstruct each infeasible return and command-envelope crossing in the original ATCS study."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.atcs_quad.atcs import AltitudeATCS, InfeasiblePlan
from experiments.atcs_quad.plant import (
    COMMAND_MIN_N,
    COMMAND_MAX_N,
    DT,
    G,
    MASS_KG,
    Plant,
    cases,
    reference,
)
from experiments.atcs_quad.run import FORCE_TOL, MODEL, PERIOD, motor_command

ZERO = np.empty((2, 0))


def extended_generators(controller, previous):
    extra = controller.disturbance_generators[previous.horizon - 1]
    gen = np.column_stack((previous.terminal_generators, extra))
    return gen[:, np.any(gen != 0.0, axis=0)]


def query_history(installed, query_slot):
    if installed is None or installed.slot != query_slot - 1 or installed.horizon == 1:
        return None
    return installed


def reference_window(case, slot):
    return reference(
        case, slot * PERIOD * DT + np.arange(MODEL["horizon_cap"] + 1) * MODEL["dt"]
    )


def zonotope_gap(controller, state, target, n, gens):
    """Necessary endpoint reachability in 2D, relaxing intermediate state boxes.

    The columns are the propagated tightened thrust segments and the symmetric
    terminal set generators. Their facet normals give the exact 2D support
    test for endpoint reachability. The sign is meaningful in weighted state
    coordinates; it is not a physical distance in metres.
    """
    center = np.linalg.matrix_power(controller.A, n) @ state - target
    columns = []
    for j, (lo, hi) in enumerate(controller.input_boxes[:n]):
        col = np.linalg.matrix_power(controller.A, n - j - 1) @ controller.B
        center += col * (hi + lo) / 2
        columns.append(col * (hi - lo) / 2)
    g = np.column_stack((*columns, *gens.T))
    valid = np.linalg.norm(g, axis=0) > 1e-14
    g = g[:, valid]
    norms = np.stack((-g[1], g[0]), axis=1)
    # Include the strip normal and its span for a degenerate single line.
    norms = np.vstack((norms, g.T))
    norms /= np.linalg.norm(norms, axis=1)[:, None]
    return float(np.max(abs(norms @ center) - abs(norms @ g).sum(axis=1)))


def failure_query(controller, other, x, ref, previous, prior, snapshot, case, slot):
    assert previous is not None
    cap = previous.horizon - 1
    allowed = previous.objective - controller.decrement
    controller.reset()
    unconstrained_history = controller.plan(x, ref)
    assert unconstrained_history.objective > allowed
    gens = extended_generators(controller, previous)
    for n in range(1, cap + 1):
        assert controller.problems[n - 1].solve(x, ref, gens) is None
    gaps = [zonotope_gap(controller, x, ref[n], n, gens) for n in range(1, cap + 1)]
    # Independent cross-product of search rule and identical terminal memory.
    other._previous = previous
    try:
        other.plan(x, ref)
    except InfeasiblePlan:
        pass
    else:
        raise AssertionError("Other search recovered a feasible original plan")
    # Hold the prior winner from the observation tick, independently of the
    # archived delay. Keep its measured initial motor state and the same gust.
    instant = Plant(case)
    instant.tick = (slot - 1) * PERIOD
    instant.state = snapshot[0].copy()
    instant.motor_n = snapshot[1].copy()
    for _ in range(PERIOD):
        instant.step(np.full(4, prior["thrusts"][0] / 4))
    e = x - np.array(prior["states"][1])
    ei = instant.state - np.array(prior["states"][1])
    wi = np.asarray(MODEL["disturbance"])
    igaps = [
        zonotope_gap(controller, instant.state, ref[n], n, gens)
        for n in range(1, cap + 1)
    ]
    instant_c2 = any(
        controller.problems[n - 1].solve(instant.state, ref, gens) is not None
        for n in range(1, cap + 1)
        if igaps[n - 1] < 1e-7
    )
    controller._previous = previous
    try:
        instant_branch = controller.plan(instant.state, ref).branch
    except InfeasiblePlan:
        instant_branch = "infeasible"
    # One-step thrust cannot change z - dt*v/2 relative to its zero-input value.
    null_b = np.array([1.0, -MODEL["dt"] / 2])
    rank_gap = (
        (abs(null_b @ (ref[1] - controller.A @ x)) - np.abs(null_b @ gens).sum())
        if cap == 1
        else None
    )
    return dict(
        previous_horizon=previous.horizon,
        previous_branch=prior["branch"],
        c2_cap=cap,
        c2_terminal_generators=gens.shape[1],
        c1_horizon=unconstrained_history.horizon,
        c1_cost=unconstrained_history.objective,
        required_cost_ceiling=allowed,
        c1_decrement_shortfall=unconstrained_history.objective - allowed,
        c2_support_gap_per_horizon=gaps,
        min_endpoint_support_gap=min(gaps),
        rank_one_gap_m=float(rank_gap) if rank_gap is not None else None,
        previous_install_delay_ms=(prior["install_tick"] - (slot - 1) * PERIOD)
        * DT
        * 1000,
        previous_step_position_residual_m=float(e[0]),
        previous_step_velocity_residual_mps=float(e[1]),
        outside_design_box=bool(np.any(abs(e) > wi + 1e-8)),
        immediate_prior_position_residual_m=float(ei[0]),
        immediate_prior_velocity_residual_mps=float(ei[1]),
        immediate_prior_outside_box=bool(np.any(abs(ei) > wi + 1e-8)),
        immediate_prior_c2_feasible=instant_c2,
        immediate_prior_full_algorithm=instant_branch,
        other_search_infeasible=True,
    )


def verify_source(other, query, ref, archived):
    other._previous = query
    plan = other.plan(np.asarray(archived["states"][0]), ref)
    error = (
        float(np.max(abs(plan.thrusts - np.asarray(archived["thrusts"])))) / 4
        if plan.horizon == archived["horizon"]
        else float("inf")
    )
    if (
        error > 1e-8
        or plan.branch != archived["branch"]
        or abs(plan.objective - archived["objective"]) > 1e-8
    ):
        raise AssertionError("Origin queue changed when the search rule was swapped")
    return error


def archived_ticks(ep, case, controller):
    """Yield each original decision-clock state before its 5 ms physics step.

    The recorded installation timestamps (including missed releases) set the
    terminal memory. Completing the iterator checks the original physics digest.
    Consumers must copy plant state if they retain it after the yield.
    """
    origins = {}
    installed = queue = None
    installs = {q["install_tick"]: q for q in ep["logs"] if q["delivered"]}
    force = MASS_KG * G
    plant = Plant(case)
    digest = hashlib.sha256()
    for tick in range(ep["steps"]):
        fresh = tick in installs
        if fresh:
            queue = installs[tick]
            source = queue["slot"]
            gens = (
                ZERO
                if queue["branch"] == "C1"
                else extended_generators(controller, origins[source])
            )
            installed = SimpleNamespace(
                slot=source,
                horizon=queue["horizon"],
                objective=queue["objective"],
                terminal_generators=gens,
            )
        slot = tick // PERIOD
        if tick % PERIOD == 0:
            origins[slot] = query_history(installed, slot)
        if fresh or tick % PERIOD == 0:
            force = motor_command(queue, tick, plant.state)
        yield tick, plant, queue, origins, fresh, force
        plant.step(np.full(4, force / 4))
        digest.update(
            np.array(
                (
                    *plant.state,
                    force,
                    plant.accepted_motor_n.sum(),
                    plant.motor_n.sum(),
                    plant.external_acceleration,
                ),
                dtype="<f8",
            ).tobytes()
        )
    if digest.hexdigest() != ep["trace_sha256"]:
        raise AssertionError("Complete archive physics digest differs")


def walked_requests(ep, case, controller):
    """Yield (ep, case, slot, state, references, prior_memory, archived_entry) for every submitted query."""
    for tick, plant, _, origins, _, _ in archived_ticks(ep, case, controller):
        if tick % PERIOD == 0:
            slot = tick // PERIOD
            entry = ep["logs"][slot]
            if entry["status"] != "busy":
                yield (
                    ep,
                    case,
                    slot,
                    plant.state.copy(),
                    reference_window(case, slot),
                    origins[slot],
                    entry,
                )


def audit_episode(ep, case, controllers):
    mode = ep["method"]
    ctl = controllers[mode]
    other = controllers["paces" if mode == "atcs" else "atcs"]
    identity = {k: ep[k] for k in ("order", "task", "case_id", "method", "budget_ms")}
    obs = {}
    failures, events = [], []
    opportunities = Counter()
    seen_queues = {}
    active = None
    for tick, plant, queue, origins, fresh, force in archived_ticks(ep, case, ctl):
        if tick % PERIOD == 0:
            slot = tick // PERIOD
            obs[slot] = (plant.state.copy(), plant.motor_n.copy())
            prev = origins[slot]
            rec = ep["logs"][slot]
            if rec["status"] == "failed":
                row = failure_query(
                    ctl,
                    other,
                    plant.state,
                    reference_window(case, slot),
                    prev,
                    queue,
                    obs[slot - 1],
                    case,
                    slot,
                )
                failures.append(dict(**identity, slot=slot, **row))
        if tick % PERIOD == 0 or fresh:
            age = tick - queue["slot"] * PERIOD if queue else 0
            j = age // PERIOD
            has_plan = queue is not None and j < queue["horizon"]
            if has_plan:
                where = "install" if fresh else "continuation"
                nominal = queue["thrusts"][j] / 4
                near = (
                    min(nominal - COMMAND_MIN_N, COMMAND_MAX_N - nominal) <= FORCE_TOL
                )
                opportunities["active_command_updates"] += 1
                opportunities[where + "_updates"] += 1
                if near:
                    opportunities["updates_at_nominal_bound"] += 1
                    opportunities[where + "_updates_at_nominal_bound"] += 1
            raw = force / 4
            excess = max(COMMAND_MIN_N - raw, raw - COMMAND_MAX_N, 0.0)
            if excess > FORCE_TOL and active is None:
                assert (
                    has_plan
                    and COMMAND_MIN_N - FORCE_TOL
                    <= nominal
                    <= COMMAND_MAX_N + FORCE_TOL
                )
                source = queue["slot"]
                if source not in seen_queues:
                    seen_queues[source] = verify_source(
                        other, origins[source], reference_window(case, source), queue
                    )
                sign = 1 if raw > COMMAND_MAX_N else -1
                ii = tick % PERIOD
                t = ii * DT
                z, v = queue["states"][j]
                acc = queue["thrusts"][j] / MASS_KG - G
                nominal_state = np.array((z + t * v + 0.5 * t * t * acc, v + t * acc))
                correction = np.array(MODEL["gain"]) * (plant.state - nominal_state) / 4
                active = dict(
                    **identity,
                    tick=tick,
                    source_slot=source,
                    source_horizon=queue["horizon"],
                    source_branch=queue["branch"],
                    stage=j,
                    trigger=where,
                    previous_slot_install_delay_ms=(
                        queue["install_tick"] - source * PERIOD
                    )
                    * DT
                    * 1000,
                    side="upper" if sign > 0 else "lower",
                    nominal_motor_n=nominal,
                    nominal_at_bound=bool(near),
                    raw_onset_n=raw,
                    feedback_position_n=float(correction[0]),
                    feedback_velocity_n=float(correction[1]),
                    available_headroom_n=(
                        COMMAND_MAX_N - nominal if sign > 0 else nominal - COMMAND_MIN_N
                    ),
                    origin_other_search_motor_error_n=seen_queues[source],
                    duration_ticks=0,
                    peak_excess_n=0.0,
                )
                assert abs(nominal + correction.sum() - raw) < 1e-12
                events.append(active)
            elif excess <= FORCE_TOL:
                active = None
            if active is not None:
                active["peak_excess_n"] = max(excess, active["peak_excess_n"])
        if active is not None:
            active["duration_ticks"] += 1
    if len(events) != ep["actuator_violations"]["raw"]:
        raise AssertionError("Archived event count differs")
    opportunities["installed_queues"] = sum(q["delivered"] for q in ep["logs"])
    opportunities["solved_queries"] = sum("thrusts" in q for q in ep["logs"])
    opportunities["logged_failures"] = len(failures)
    opportunities["raw_events"] = len(events)
    opportunities["raw_event_ticks"] = sum(e["duration_ticks"] for e in events)
    opportunities["distinct_origins_with_events"] = len(seen_queues)
    return failures, events, opportunities


def counts(rows, field):
    return dict(sorted(Counter(str(r[field]) for r in rows).items()))


def measure(data, out):
    out.mkdir(exist_ok=True, parents=True)
    controllers = {m: AltitudeATCS(search=m, **MODEL) for m in ("atcs", "paces")}
    pool = {c.case_id: c for c in cases()}
    failures, events = [], []
    exposure = {m: Counter() for m in controllers}
    with gzip.open(data / "episodes.jsonl.gz", "rt") as stream:
        records = list(map(json.loads, stream))
    for ep in records:
        f, e, op = audit_episode(ep, pool[ep["case_id"]], controllers)
        failures.extend(f)
        events.extend(e)
        exposure[ep["method"]].update(op)
    if len(records) != 96 or len(failures) != 212 or len(events) != 106:
        raise AssertionError("Historical diagnostic archive incomplete")
    summary = {
        "source_sha256": hashlib.sha256(
            (data / "episodes.jsonl.gz").read_bytes()
        ).hexdigest(),
        "episodes": len(records),
        "failures": len(failures),
        "raw_events": len(events),
        "failure_previous_horizons": counts(failures, "previous_horizon"),
        "failure_c1_all_feasible": all(
            f["c1_decrement_shortfall"] > 0 for f in failures
        ),
        "failure_c2_all_infeasible": True,
        "failure_all_c2_candidates_unreachable_even_without_intermediate_state_constraints": sum(
            f["min_endpoint_support_gap"] > 1e-7 for f in failures
        ),
        "failure_rank_one_unreachable_even_without_thrust_limits": sum(
            f["rank_one_gap_m"] is not None and f["rank_one_gap_m"] > 1e-7
            for f in failures
        ),
        "failure_outside_design_box": sum(f["outside_design_box"] for f in failures),
        "same_prior_queue_immediate_outside_box": sum(
            f["immediate_prior_outside_box"] for f in failures
        ),
        "same_prior_queue_immediate_c2_feasible": sum(
            f["immediate_prior_c2_feasible"] for f in failures
        ),
        "same_prior_queue_immediate_full_algorithm": counts(
            failures, "immediate_prior_full_algorithm"
        ),
        "exposure": exposure,
        "events": {},
    }
    for m in exposure:
        ev = [r for r in events if r["method"] == m]
        summary["events"][m] = dict(
            trigger=counts(ev, "trigger"),
            side=counts(ev, "side"),
            nominal_at_bound=sum(e["nominal_at_bound"] for e in ev),
            stage=counts(ev, "stage"),
            velocity_feedback_dominates_outward=sum(
                abs(e["feedback_velocity_n"]) > abs(e["feedback_position_n"])
                and e["feedback_velocity_n"] * (1 if e["side"] == "upper" else -1) > 0
                for e in ev
            ),
            install_onsets_per_install=sum(e["trigger"] == "install" for e in ev)
            / exposure[m]["installed_queues"],
            onsets_per_active_update=len(ev) / exposure[m]["active_command_updates"],
            max_onset_queue_difference_n=max(
                e["origin_other_search_motor_error_n"] for e in ev
            ),
        )
    for name, rows in (("failures", failures), ("events", events)):
        serialized = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
            for row in rows
        )
        (out / f"diagnosis_{name}.jsonl.gz").write_bytes(
            gzip.compress(serialized.encode(), mtime=0)
        )
    (out / "diagnosis.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "atcs_quad/data",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    measure(args.data, args.out)
