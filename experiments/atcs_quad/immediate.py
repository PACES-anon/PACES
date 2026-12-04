"""Counterfactual zero-latency closed loops on the same lagged physical simulation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .atcs import AltitudeATCS, InfeasiblePlan
from .oracle import MOTOR_TOL_N, OBJ_TOL, max_error, motor_queue
from .plant import (COMMAND_MAX_N, COMMAND_MIN_N, MOTOR_MAX_N, MOTOR_MIN_N, Plant,
                    cases, reference, wrench)
from .run import (FINAL_HOLD, FORCE_TOL, METRE_LIMIT, METHODS, MODEL, PERIOD,
                  SPEED_LIMIT, TICKS, TORQUE_LIMITS, motor_command, validate_queue)


def plan_signature(plan):
    digest = hashlib.sha256()
    digest.update(plan.branch.encode())
    for data in (plan.objective, plan.states, plan.thrusts, plan.terminal_generators):
        array = np.asarray(data, dtype="<f8")
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def excess(motors, low, high):
    return max(0., float(np.max(motors) - high), float(low - np.min(motors)))


def one_episode(case, method, controller):
    """Execute each arm separately. A failed request retains the existing command."""
    sim = Plant(case)
    controller.reset()
    logs = []
    marks = []
    history = None
    queue = None
    events = dict.fromkeys(("raw", "applied", "actual", "torque"), 0)
    peaks = dict.fromkeys(events, 0.)
    active = dict.fromkeys(events, False)
    errors = []
    terminal = "finished"
    for tick in range(TICKS):
        if tick % PERIOD == 0:
            slot = tick // PERIOD
            if queue is None or queue["slot"] != slot - 1 or queue["horizon"] == 1:
                controller.reset()
                history = None
            request_state = sim.state.copy()
            preview = reference(case, sim.time + np.arange(MODEL["horizon_cap"] + 1) * MODEL["dt"])
            entry = dict(slot=slot, observation=request_state.tolist(), history=history)
            try:
                plan = controller.plan(request_state, preview)
            except InfeasiblePlan as exc:
                entry.update(status="failed", solved_lps=exc.solved_lps, reason=str(exc))
            else:
                validate_queue(plan, request_state)
                queue = dict(slot=slot, horizon=plan.horizon, thrusts=plan.thrusts, states=plan.states)
                controller.commit(plan)
                history = plan_signature(plan)
                entry.update(status="installed", solved_lps=plan.solved_lps, branch=plan.branch,
                             horizon=plan.horizon, objective=plan.objective,
                             per_motor_N=motor_queue(plan)[:, 0].tolist(), installed=history)
            logs.append(entry)
            force = motor_command(queue, tick, sim.state)
        sim.step(np.full(4, force / 4))
        amounts = dict(raw=excess(sim.raw_motor_n, COMMAND_MIN_N, COMMAND_MAX_N),
                       applied=excess(sim.accepted_motor_n, COMMAND_MIN_N, COMMAND_MAX_N),
                       actual=excess(sim.motor_n, MOTOR_MIN_N, MOTOR_MAX_N),
                       torque=max(0., float(np.max(np.abs(wrench(sim.motor_n)[1:]) - TORQUE_LIMITS))))
        for key, magnitude in amounts.items():
            violated = magnitude > FORCE_TOL
            events[key] += int(violated and not active[key])
            peaks[key] = max(peaks[key], magnitude)
            active[key] = violated
        marks.append([*sim.state, force, *sim.motor_n])
        errors.append(abs(sim.state - reference(case, sim.time)))
        if sim.state[0] <= 0.:
            terminal = "ground"
            break
        if any(not low <= val <= high for val, (low, high) in zip(sim.state, MODEL["state_bounds"])):
            terminal = "envelope"
            break
    tail = np.max(errors[-FINAL_HOLD:], axis=0)
    digest = hashlib.sha256(np.asarray(marks, dtype="<f8").tobytes()).hexdigest()
    return dict(case_id=case.case_id, task=case.task, method=method, success=bool(
                    terminal == "finished" and tail[0] <= METRE_LIMIT and tail[1] <= SPEED_LIMIT),
                terminal=terminal, steps=sim.tick, hold_max_position_m=float(tail[0]),
                hold_max_speed_mps=float(tail[1]), actuator_violations=events, violation_peaks=peaks,
                requests=len(logs), plan_failures=sum(r["status"] == "failed" for r in logs),
                trace_sha256=digest, logs=logs)


def compare_episodes(episodes):
    ref, trial = episodes
    rows = []
    if ref["case_id"] != trial["case_id"] or [ref["method"], trial["method"]] != list(METHODS):
        raise ValueError("Unpaired immediate-delivery episodes")
    for a, b in zip(ref["logs"], trial["logs"]):
        if a["slot"] != b["slot"]:
            raise ValueError("The release slots are not paired")
        common = a["observation"] == b["observation"] and a["history"] == b["history"]
        status = a["status"] == b["status"]
        feasible = a["status"] == b["status"] == "installed"
        obj = abs(a["objective"] - b["objective"]) if feasible else None
        # The vertical actuator interface repeats this entire per-motor
        # series across four channels (checked by the physical plant).
        queue_error = max_error(np.asarray(a["per_motor_N"]), np.asarray(b["per_motor_N"])) if feasible else None
        same = bool(common and status and (not feasible or (
            a["branch"] == b["branch"] and a["horizon"] == b["horizon"]
            and obj <= OBJ_TOL and queue_error is not None and queue_error <= MOTOR_TOL_N)))
        rows.append(dict(slot=a["slot"], common_input=common, common_status=status,
                         both_installed=feasible, objective_error=obj, control_error_N=queue_error, match=same))
    return dict(case_id=ref["case_id"], task=ref["task"], decisions=rows,
                same_trace=ref["trace_sha256"] == trial["trace_sha256"],
                same_release_count=len(ref["logs"]) == len(trial["logs"]))


def measure(out):
    controllers = {m: AltitudeATCS(**MODEL, search=m) for m in METHODS}
    episodes, pairs = [], []
    for case in cases():
        paired = [one_episode(case, method, controllers[method]) for method in METHODS]
        pairs.append(compare_episodes(paired))
        episodes.extend(paired)
    records = [r for p in pairs for r in p["decisions"]]
    by_method = {}
    for method in METHODS:
        group = [e for e in episodes if e["method"] == method]
        by_method[method] = dict(
            episodes=len(group), success=sum(e["success"] for e in group),
            requests=sum(e["requests"] for e in group), plan_failures=sum(e["plan_failures"] for e in group),
            ground=sum(e["terminal"] == "ground" for e in group),
            envelope=sum(e["terminal"] == "envelope" for e in group),
            actuator_violations={k:sum(e["actuator_violations"][k] for e in group)
                                 for k in group[0]["actuator_violations"]})
    summary = dict(independent_episode_pairs=len(pairs),
                   identical_trajectories=sum(p["same_trace"] for p in pairs),
                   paired_slots=len(records), common_inputs=sum(r["common_input"] for r in records),
                   matching_decisions=sum(r["match"] for r in records),
                   matched_installed_queues=sum(r["match"] and r["both_installed"] for r in records),
                   max_motor_error_N=max((r["control_error_N"] for r in records if r["control_error_N"] is not None), default=None),
                   max_objective_error=max((r["objective_error"] for r in records if r["objective_error"] is not None), default=None),
                   by_method=by_method)
    data = dict(protocol=dict(delivery_delay_s=0., simulated_seconds=6., plant="lagged_drag",
                              control_period_s=MODEL["dt"], motor_queue_encoding="N values repeated across four equal channels"),
                summary=summary, episodes=episodes, pairs=pairs)
    out.mkdir(parents=True, exist_ok=True)
    target = out/"immediate.json"
    tmp = out/".immediate.json.tmp"
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(target)
    if any(not p["same_release_count"] for p in pairs) or any(not r["match"] for r in records):
        raise RuntimeError(f"Immediate paired decisions differed; see {target}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(measure(parser.parse_args().out), sort_keys=True))
