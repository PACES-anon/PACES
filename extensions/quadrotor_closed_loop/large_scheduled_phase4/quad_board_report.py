"""Report timing and four-second hover capture separately for each board trace."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.fixed_nmpc import backend, design
from experiments.rotor_feedback import run as model


def distribution(values_ns):
    if not values_ns:
        return {"n": 0, "p50_ms": None, "p95_ms": None}
    p50, p95 = np.percentile(np.asarray(values_ns) / 1e6, [50, 95])
    return {"n": len(values_ns), "p50_ms": float(p50), "p95_ms": float(p95)}


def request_summary(plans, first_use, last_tick, observed_until_ns):
    returned = [p for p in plans if "reply_received_ns" in p]
    valid = [p for p in returned if p["record"].get("independent_queue_check")
             and "error" not in p["record"]]
    consumed = [p for p in plans if p["id"] in first_use]
    first_tick_hits = wall_hits = tick_observed = wall_observed = 0
    for p in plans:
        event = first_use.get(p["id"])
        tick_hit = event is not None and event["tick"] <= p["tick"] + 1
        wall_hit = event is not None and event["consumed_ns"] <= p["release_ns"] + design.TICK_NS
        tick_observed += int(tick_hit or last_tick >= p["tick"] + 1)
        wall_observed += int(wall_hit or observed_until_ns >= p["release_ns"] + design.TICK_NS)
        first_tick_hits += int(tick_hit)
        wall_hits += int(wall_hit)

    def rate(hits, observed):
        return {"hits": hits, "observable": observed, "censored": len(plans) - observed,
                "fraction": hits / observed if observed else None}

    def arrival(p):
        return p["reply_received_ns"] - p["release_ns"]

    return {
        "submitted": len(plans), "returned": len(returned), "valid_returned": len(valid),
        "dispositions": dict(Counter(p["status"] for p in plans)),
        "release_to_reply_all": distribution([arrival(p) for p in returned]),
        "release_to_reply_valid": distribution([arrival(p) for p in valid]),
        "release_to_first_use_consumed_only": distribution([
            first_use[p["id"]]["consumed_ns"] - p["release_ns"] for p in consumed]),
        "used_by_first_control_tick": rate(first_tick_hits, tick_observed),
        "used_within_5ms_wall": rate(wall_hits, wall_observed),
    }


def report(trace, plant):
    if trace["tick_ns"] != design.TICK_NS or trace["total_ticks"] != design.TICKS:
        raise ValueError("Trace does not match the four-second hover protocol")
    rows = {row["tick"]: row for row in trace["ticks"]}
    skipped = set(trace["skipped_control_ticks"])
    observed = rows.keys() | skipped
    last_tick = max(observed, default=-1)
    if (last_tick >= design.TICKS or rows.keys() & skipped
            or len(rows) != len(trace["ticks"]) or len(skipped) != len(trace["skipped_control_ticks"])
            or observed != set(range(last_tick + 1))):
        raise ValueError("Invalid observed tick census")

    plans = trace["plans"]
    by_id = {p["id"]: p for p in plans}
    if len(by_id) != len(plans):
        raise ValueError("Duplicate request ID")
    first_use = {}
    state = np.asarray(trace["initial_state"])
    motor = model.MID
    domain_exit = model.domain(state)
    violations = 0
    for tick in range(last_tick + 1):
        row = rows.get(tick)
        if row is not None:
            np.testing.assert_allclose(state, row["state"], rtol=0, atol=1e-12)
            state, motor = np.asarray(row["state"]), np.asarray(row["motor"])
            if row["plan_id"] is not None:
                p = by_id[row["plan_id"]]
                if row["consumed_ns"] < p["reply_received_ns"] or tick < p["tick"]:
                    raise ValueError("Use precedes reply or release")
                first_use.setdefault(p["id"], row)
        if motor.shape != (4,):
            raise ValueError("Expected four motor references")
        violations += int(np.count_nonzero(~np.isfinite(motor) | (motor < 0.) | (motor > backend.MAX_MOTOR)))
        state = plant(state, backend.MIX @ motor)
        if row is not None:
            np.testing.assert_allclose(state, row["next_state"], rtol=0, atol=1e-12)
            state = np.asarray(row["next_state"])
        domain_exit = domain_exit or model.domain(state)

    if set(first_use) != {p["id"] for p in plans if p["status"] == "consumed"}:
        raise ValueError("Consumed plans disagree with the motor trace")
    if "final_state" in trace:
        np.testing.assert_allclose(state, trace["final_state"], rtol=0, atol=1e-12)
    completed = (last_tick == design.TICKS - 1 and "final_state" in trace
                 and not trace.get("execution_error") and domain_exit is None)
    errors = model.errors(state) if completed else None
    capture = bool(completed and np.all(np.asarray(errors) <= design.LIMITS))
    status = Counter(p["status"] for p in plans)
    submitted = [p for p in plans if "history" in p]
    feedback_requests = []
    for p in submitted[1:]:
        feedback_row = rows.get(p["last_consumed_tick"])
        if ("reply_received_ns" in p and feedback_row is not None and feedback_row["plan_id"] is not None
                and feedback_row["feedback_ns"] <= p["release_ns"]):
            feedback_requests.append(p["id"])
    groups = {
        "first_request": submitted[:1],
        "history_restored": [p for p in submitted[1:] if p["history"] is not None],
        "subsequent_without_history": [p for p in submitted[1:] if p["history"] is None],
    }
    # An elapsed empty output interval also proves that a wall-time deadline passed.
    observed_until_ns = max([trace["target_ns"] + last_tick * design.TICK_NS]
                            + [r["feedback_ns"] for r in rows.values()])
    task_success = bool(capture and not status["invalid"] and not violations)
    if task_success and status["pending"]:
        task_success = None
    return {
        "queue_timing": trace.get("queue_timing", "release_age"),
        "deadline_ms": trace["deadline_ms"], "model_steps_observed": len(observed),
        "emitted_ticks": len(rows), "skipped_control_ticks": sorted(skipped),
        "scheduled_releases": design.RELEASES, "observed_release_rows": len(plans),
        "unrecorded_releases": design.RELEASES - len(plans), "dispositions": dict(status),
        "requests": {name: request_summary(group, first_use, last_tick, observed_until_ns)
                     for name, group in groups.items()},
        "activation_delay_ticks_declared": sorted({
            p["activation_tick"] - p["tick"] for p in submitted if "activation_tick" in p}),
        "completed_4s": completed, "endpoint_errors": errors, "endpoint_capture": capture,
        "applied_violating_motor_samples": violations,
        "task_success": task_success, "returned_requests_after_consumed_plan_feedback": feedback_requests,
        "first_domain_exit": domain_exit, "execution_error": trace.get("execution_error"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--hop", required=True, type=Path)
    args = parser.parse_args()
    plant = model.plant(args.hop)
    runs = []
    for path in args.traces:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            summary = report(json.load(stream), plant)
        runs.append({"trace": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **summary})
    print(json.dumps({
        "scope": "Orange Pi online planning with a software plant and an in-memory four-motor sink.",
        "timing": "Elapsed board monotonic time from actual release. Reply includes RPC and queue checks. "
                  "Use is the first emitted tick carrying that request's motor vector. "
                  "First control tick is release tick + 1 (5 ms nominal); the wall metric uses exactly 5 ms. "
                  "Rates include invalid, late or unused submissions with observable deadlines. "
                  "Deliberately delayed activation counts as elapsed time.",
        "groups": "The first submitted request per episode, later submissions with restored raw controls, "
                  "and later submissions without usable history. Busy and missed releases are not submissions.",
        "capture_definition": "experiments/fixed_nmpc/run.py::simulate and experiments/fixed_nmpc/design.py::LIMITS. "
                              "Complete 800 model steps in-domain. Endpoint norms of position, velocity, wrapped "
                              "Euler angle and angular velocity must meet the limits. Task success also requires "
                              "zero invalid requests and zero applied motor violations.",
        "limits_m_mps_rad_radps": list(design.LIMITS), "runs": runs,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
