"""Independently audit a full or ground-terminated quad board trace without a planner."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.fixed_nmpc import backend, design
from experiments.rotor_feedback import run as model


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def distribution(values):
    if not values:
        return None
    return dict(n=len(values), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), maximum=float(max(values)))


def audit(trace, plant):
    ticks = {r["tick"]: r for r in trace["ticks"]}
    plans = {r["id"]: r for r in trace["plans"]}
    skipped = set(trace["skipped_control_ticks"])
    end = max(ticks.keys() | skipped)
    fixed = trace.get("queue_timing", "release_age") == "fixed_activation"
    require(trace.get("queue_timing", "release_age") in ("release_age", "fixed_activation"), "unknown timing")
    require(trace["tick_ns"] == design.TICK_NS and trace["total_ticks"] == design.TICKS, "clock protocol")
    complete = "final_state" in trace
    require(0 <= end < design.TICKS and (not complete or end == design.TICKS - 1), "run length")
    lead, rem = divmod(trace["deadline_ms"] * 1_000_000, design.TICK_NS)
    if fixed:
        require(rem == 0 and trace["deadline_ms"] in (50, 100) and 0 < lead < design.PERIOD, "activation period")
    require(ticks.keys() | skipped == set(range(end + 1)) and not ticks.keys() & skipped, "tick census")
    require(len(ticks) == len(trace["ticks"]) and len(plans) == len(trace["plans"]), "duplicate rows")
    require(len(skipped) == len(trace["skipped_control_ticks"]), "duplicate skipped ticks")
    require(list(plans) == list(range(end // design.PERIOD + 1)), "release census")
    last_submitted = max((i for i, p in plans.items() if "history" in p), default=None)
    previous, last_request = None, None
    for i, p in plans.items():
        require(p["tick"] == i * design.PERIOD, "release schedule")
        if "history" not in p:
            require(p["status"] == ("missed_release" if p["tick"] in skipped else "busy"), "unreleased disposition")
            continue
        if fixed:
            target = p["tick"] + lead
            require(p["activation_tick"] == target and
                    p["activation_ns"] == trace["target_ns"] + target * design.TICK_NS, "registered switch")
            require(p["release_ns"] <= p["projection_end_ns"], "projection excluded from end-to-end time")
        shift = 0 if last_request is None else (p["tick"] - last_request) // design.SLOT
        require(p["elapsed_stages"] == shift and p["history"] == previous, "planner history")
        last_request = p["tick"]
        if p["status"] == "pending":
            require(i == last_submitted and "execution_error" in trace, "unexplained pending status")
            continue
        require(p["release_ns"] <= p["rpc_start_ns"] <= p["reply_received_ns"], "RPC chronology")
        if fixed:
            require(p["projection_end_ns"] <= p["rpc_start_ns"], "projection chronology")
        r = p["record"]
        if "error" in r or not r.get("independent_queue_check"):
            require(p["status"] == "invalid", "invalid solver return")
            previous = None
        else:
            queue = np.asarray(r["queue"], dtype="<f8")
            model.checked_motors(queue)
            require(queue.shape == (r["T"], 4), "queue dimensions")
            require(hashlib.sha256(queue.tobytes()).hexdigest() == p["queue_sha256_le_f64"], "queue hash")
            if fixed:
                require(np.allclose(r["states"][0], p["planner_state"], rtol=0, atol=1e-12), "solver initial state")
            cutoff = p["activation_ns"] if fixed else p["release_ns"] + trace["deadline_ms"] * 1_000_000
            late = p["reply_received_ns"] > cutoff
            require(late == (p["status"] == "late"), "deadline classification")
            if fixed and not late:
                require(p["reply_received_ns"] <= p["first_observed_ns"], "response polling")
                at = ticks.get(p["activation_tick"])
                if p["status"] == "consumed":
                    require(at is not None and p["first_consumed_tick"] == p["activation_tick"]
                            and p["first_observed_ns"] <= at["consumed_ns"], "scheduled switch")
                elif p["status"] == "missed_activation":
                    require(at is None or p["first_observed_ns"] >= at["consumed_ns"], "missing eligible switch")
                else:
                    require(p["status"] == "available" and not complete and end < p["activation_tick"],
                            "unexplained undelivered response")
            previous = np.clip(r["raw_controls"], -backend.MID, backend.MID).tolist()

    x, motor = np.asarray(trace["initial_state"]), model.MID.copy()
    previous_tick, feedback_ns = None, 0
    peak = 0.
    first_use = {}
    fed_back = []
    active = None
    switch = {p["activation_tick"]: p for p in plans.values() if fixed and p["status"] == "consumed"}
    for i in range(end + 1):
        if i in skipped:
            x = plant(x, backend.MIX @ motor)
            continue
        row = ticks[i]
        if i in switch:
            active = switch[i]
        require(np.allclose(row["state"], x, rtol=0, atol=1e-12), "pre-state after held output")
        require(row["scheduled_ns"] == trace["target_ns"] + i * design.TICK_NS, "control schedule")
        require(feedback_ns <= row["wake_ns"] <= row["consumed_ns"] <= row["feedback_ns"], "motor chronology")
        if i % design.PERIOD == 0:
            p = plans[i // design.PERIOD]
            require(p["state"] == row["state"] and p["last_consumed_tick"] == previous_tick, "request input")
            require(feedback_ns <= p["release_ns"], "feedback chronology")
            if fixed and "planner_state" in p:
                require(p["projection_source_id"] == (active["id"] if active else None), "projection source")
                forecast = np.asarray(row["state"])
                for j in range(i, p["activation_tick"]):
                    projected_motor = model.MID
                    if active is not None:
                        age = (j - active["activation_tick"]) // design.SLOT
                        if 0 <= age < len(active["record"]["queue"]):
                            projected_motor = np.asarray(active["record"]["queue"][age])
                    forecast = plant(forecast, backend.MIX @ projected_motor)
                require(np.allclose(forecast, p["planner_state"], rtol=0, atol=1e-12), "projected planner input")
            if "rpc_start_ns" in p and previous_tick is not None and ticks[previous_tick]["plan_id"] is not None:
                fed_back.append(p["id"])
        source = row["plan_id"]
        if fixed:
            active_slot = None if active is None else (i - active["activation_tick"]) // design.SLOT
            has_command = active is not None and 0 <= active_slot < len(active["record"]["queue"])
            require(source == (active["id"] if has_command else None), "incumbent queue")
            require(row["slot"] == (active_slot if has_command else None), "incumbent slot")
        expected = model.MID
        if source is not None:
            p = plans[source]
            index = (i - (p["activation_tick"] if fixed else p["tick"])) // design.SLOT
            require(p["status"] == "consumed" and p["reply_received_ns"] <= row["consumed_ns"]
                    and row["slot"] == index, "queue age or plan disposition")
            expected = p["record"]["queue"][index]
            if source not in first_use:
                require(p["first_consumed_tick"] == i and p["first_consumed_ns"] == row["consumed_ns"],
                        "first consumption")
                first_use[source] = (row["consumed_ns"] - p["release_ns"]) / 1e6
        require(np.array_equal(expected, row["motor"]), "motor vector differs from queue")
        motor = np.asarray(expected)
        nxt = plant(np.asarray(row["state"]), backend.MIX @ motor)
        diff = float(np.max(np.abs(nxt - row["next_state"])))
        require(diff <= 1e-12, "independent software dynamics recheck")
        peak = max(peak, diff)
        x = np.asarray(row["next_state"])
        previous_tick, feedback_ns = i, row["feedback_ns"]
    require(set(first_use) == {p["id"] for p in plans.values() if p["status"] == "consumed"}, "use census")
    if complete:
        require(np.allclose(x, trace["final_state"], rtol=0, atol=1e-12) and not model.domain(x), "final state")
    status = Counter(p["status"] for p in plans.values())
    timers = [p["planner_wall_ns"]/1e6 for p in plans.values() if "record" in p]
    consumed_ns = [row["consumed_ns"] for row in ticks.values()]
    return dict(verified_observed_prefix=True, completed_nominal_4s="final_state" in trace,
                expected_ticks=design.TICKS, emitted_ticks=len(ticks), skipped_ticks=sorted(skipped),
                last_tick=end, nominal_model_elapsed_s=(end+1)*design.TICK_NS/1e9,
                observed_wall_duration_s=(consumed_ns[-1]-trace["target_ns"])/1e9,
                releases_observed=len(plans), release_status=dict(status), emitted_from_plan=sum(
                    r["plan_id"] is not None for r in ticks.values()),
                later_returned_requests_with_prior_consumed_plan_feedback=fed_back,
                causal_feedback_observed=bool(fed_back), planner_service_ms_all_returned=distribution(timers),
                release_to_first_consumption_ms=distribution(list(first_use.values())),
                longest_consumption_gap_ms=float(max(np.diff(consumed_ns),default=0)/1e6),
                independent_model_max_abs_error=peak, model_recheck_tolerance=1e-12,
                final_software_altitude_m=float(x[2]), domain_exit=model.domain(x),
                execution_error=trace.get("execution_error"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--hop", required=True, type=Path)
    args = ap.parse_args()
    with gzip.open(args.trace, "rt") as f:
        report = audit(json.load(f), model.plant(args.hop))
    report["trace_sha256"] = hashlib.sha256(args.trace.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))
