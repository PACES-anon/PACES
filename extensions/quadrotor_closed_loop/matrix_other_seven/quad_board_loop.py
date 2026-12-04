"""Paced quadrotor PACES and queue consumer with an in-memory motor sink.

Run with the registered Orange Pi native Python, activated runtime and PYTHONPATH
pointing at its repository. Only the initial state comes from the frozen set.
Each consumed four-motor reference advances the HOP software plant and its
updated state supplies the next request. The only output sink is the local log.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from experiments.fixed_nmpc import backend, design
from experiments.onboard_hover_replay import replay, runtime
from experiments.rotor_feedback import run as model


def digest(data):
    return hashlib.sha256(data).hexdigest()


def call(worker, payload):
    started = time.monotonic_ns()
    reply = worker.request(payload)
    return started, time.monotonic_ns(), reply


def distributions(values):
    if not values:
        return None
    return dict(count=len(values), p50=float(np.percentile(values, 50)),
                p95=float(np.percentile(values, 95)), maximum=float(max(values)))


def queue_motor(plan, tick, slot_len):
    if plan is not None:
        origin = plan.get("activation_tick", plan["tick"])
        slot = (tick - origin) // slot_len
        if 0 <= slot < len(plan["record"]["queue"]):
            return np.asarray(plan["record"]["queue"][slot]), plan["id"], slot
    return model.MID.copy(), None, None


def episode(worker, plant, sample, executor, deadline_ms, trace=None, queue_timing="release_age"):
    tick_ns, count, period, slot_len = design.TICK_NS, design.TICKS, design.PERIOD, design.SLOT
    state = np.asarray(sample["state"], dtype=float)
    ticks, plans = [], []
    pending = active = last_request = history = None
    staged = None
    fixed = queue_timing == "fixed_activation"
    lead_ticks, remainder = divmod(deadline_ms * 1_000_000, tick_ns)
    if queue_timing not in ("fixed_activation", "release_age") or (fixed and (remainder or not 0 < lead_ticks < period)):
        raise ValueError("invalid queue timing or activation offset")
    previous_motor = model.MID.copy()
    target = time.monotonic_ns() + 100_000_000
    next_tick = 0
    release_id = 0
    missing = []
    start_state = state.tolist()
    trace = {} if trace is None else trace
    trace.update(initial_state=start_state, target_ns=target, tick_ns=tick_ns, total_ticks=count,
                 deadline_ms=deadline_ms, plans=plans, ticks=ticks, skipped_control_ticks=missing,
                 queue_timing=queue_timing)

    def receive(pending):
        future, plan = pending
        begin, received, reply = future.result()
        record = reply["record"]
        plan.update(rpc_start_ns=begin, reply_received_ns=received,
                    planner_wall_ns=record["wall_ns"], record=record, rpc_ns=reply["rpc_roundtrip_ns"])
        if "error" in record or not record.get("independent_queue_check"):
            plan["status"] = "invalid"
            return None, None
        motors = np.asarray(record["queue"], dtype="<f8")
        model.checked_motors(motors)
        if motors.shape != (record["T"], 4):
            raise ValueError("invalid motor queue shape")
        plan["queue_sha256_le_f64"] = digest(motors.tobytes())
        warm = np.clip(np.asarray(record["raw_controls"]), -backend.MID, backend.MID).tolist()
        cutoff = plan.get("activation_ns", plan["release_ns"] + deadline_ms * 1_000_000)
        if received > cutoff:
            plan["status"] = "late"
            return warm, None
        plan.update(status="available", first_observed_ns=time.monotonic_ns())
        return warm, plan

    while next_tick < count:
        scheduled = target + next_tick * tick_ns
        delay_ns = scheduled - time.monotonic_ns()
        if delay_ns > 0:
            time.sleep(delay_ns / 1e9)
        wake = time.monotonic_ns()
        current = min(count, max(next_tick, (wake - target) // tick_ns))
        for missed in range(next_tick, current):
            missing.append(missed)
            state = plant(state, backend.MIX @ previous_motor)
        if current == count:
            break
        if pending is not None and pending[0].done():
            history, accepted = receive(pending)
            if accepted is not None:
                if fixed:
                    staged = accepted
                else:
                    active = accepted
            pending = None
        if staged is not None and current >= staged["activation_tick"]:
            if current == staged["activation_tick"]:
                active = staged
            else:
                staged["status"] = "missed_activation"
            staged = None

        # A delayed collector may skip release boundaries. Every missed release
        # gets its own disposition; do not manufacture back-to-back requests.
        while release_id * period < current:
            plans.append(dict(id=release_id, tick=release_id * period, status="missed_release"))
            release_id += 1
        if release_id * period == current:
            plan = dict(id=release_id, tick=current, state=state.tolist(),
                        last_consumed_tick=ticks[-1]["tick"] if ticks else None,
                        release_ns=time.monotonic_ns())
            release_id += 1
            plans.append(plan)
            if pending is not None:
                plan["status"] = "busy"
            else:
                elapsed = 0 if last_request is None else (current - last_request) // slot_len
                solver_state = plan["state"]
                if fixed:
                    # A plan becoming available earlier stays staged. The incumbent
                    # therefore defines the causal input until this fixed switch.
                    activation = current + lead_ticks
                    projected = state.copy()
                    for future_tick in range(current, activation):
                        command, _, _ = queue_motor(active, future_tick, slot_len)
                        projected = plant(projected, backend.MIX @ command)
                    solver_state = projected.tolist()
                    plan.update(activation_tick=activation, activation_ns=target + activation * tick_ns,
                                projection_source_id=None if active is None else active["id"],
                                planner_state=solver_state, projection_end_ns=time.monotonic_ns())
                payload = dict(state=solver_state, previous_controls=history, elapsed_stages=elapsed)
                plan.update(status="pending", elapsed_stages=elapsed, history=history)
                last_request = current
                pending = executor.submit(call, worker, payload), plan

        motor, source, slot = queue_motor(active, current, slot_len)
        consumed = time.monotonic_ns()
        if source is not None and "first_consumed_ns" not in active:
            active.update(first_consumed_ns=consumed, first_consumed_tick=current, status="consumed")
        after = plant(state, backend.MIX @ motor)
        ticks.append(dict(tick=current, scheduled_ns=target + current * tick_ns,
                          wake_ns=wake, consumed_ns=consumed, feedback_ns=time.monotonic_ns(),
                          plan_id=source, slot=slot, motor=motor.tolist(), state=state.tolist(),
                          next_state=after.tolist()))
        previous_motor, state = motor, after
        reason = model.domain(state)
        if reason:
            raise ValueError(f"software plant left supported domain at tick {current}: {reason}")
        next_tick = current + 1

    while release_id < design.RELEASES:
        plans.append(dict(id=release_id, tick=release_id * period, status="missed_release"))
        release_id += 1
    if pending is not None:
        _, accepted = receive(pending)
        if accepted is not None:
            accepted["status"] = "missed_activation" if fixed else "unconsumed_at_end"
    if staged is not None:
        staged["status"] = "missed_activation"
    trace["final_state"] = state.tolist()
    return trace


def verify(episode, plant):
    if episode.get("queue_timing") == "fixed_activation":
        if __package__:
            from .quad_prefix_audit import audit
        else:
            from quad_prefix_audit import audit
        checked = audit(episode, plant)
        if not checked["completed_nominal_4s"]:
            raise ValueError("incomplete fixed-activation episode")
        return dict(verified=True, online_loop_observed=checked["causal_feedback_observed"],
                    final_errors=model.errors(np.asarray(episode["final_state"])), **checked)
    ticks = {row["tick"]: row for row in episode["ticks"]}
    skipped = set(episode["skipped_control_ticks"])
    if len(ticks) + len(skipped) != design.TICKS or set(ticks) & skipped:
        raise ValueError("control tick accounting differs")
    plans = episode["plans"]
    if [p["tick"] for p in plans] != list(range(0, design.TICKS, design.PERIOD)):
        raise ValueError("release accounting differs")
    last_attempt, history = None, None
    for plan in plans:
        if "rpc_start_ns" not in plan:
            continue
        expected_elapsed = 0 if last_attempt is None else (plan["tick"] - last_attempt) // design.SLOT
        if (plan["history"] != history or plan["elapsed_stages"] != expected_elapsed
                or not plan["release_ns"] <= plan["rpc_start_ns"] <= plan["reply_received_ns"]):
            raise ValueError("planner history, stage shift or RPC chronology differs")
        last_attempt = plan["tick"]
        record = plan["record"]
        if "error" in record or not record.get("independent_queue_check"):
            history = None
            if plan["status"] != "invalid":
                raise ValueError("invalid plan was accepted")
        else:
            history = np.clip(np.asarray(record["raw_controls"]), -backend.MID, backend.MID).tolist()
            late = plan["reply_received_ns"] - plan["release_ns"] > episode["deadline_ms"] * 1_000_000
            if late != (plan["status"] == "late"):
                raise ValueError("delivery deadline classification differs")
    x, motor = np.array(episode["initial_state"]), model.MID.copy()
    used = set()
    previous_feedback_ns = 0
    previous_consumed_tick = None
    for i in range(design.TICKS):
        if i in skipped:
            x = plant(x, backend.MIX @ motor)
            continue
        tick = ticks[i]
        if not np.array_equal(x, tick["state"]):
            raise ValueError("plant state replay differs")
        if not previous_feedback_ns <= tick["wake_ns"] <= tick["consumed_ns"] <= tick["feedback_ns"]:
            raise ValueError("control loop timestamps out of order")
        if i % design.PERIOD == 0:
            plan = plans[i // design.PERIOD]
            if (not np.array_equal(x, plan["state"]) or plan["release_ns"] < previous_feedback_ns
                    or plan["last_consumed_tick"] != previous_consumed_tick):
                raise ValueError("planner did not receive the current feedback")
        expected = model.MID
        if tick["plan_id"] is not None:
            plan = plans[tick["plan_id"]]
            if (plan["status"] != "consumed" or plan["reply_received_ns"] > tick["consumed_ns"]
                    or (i - plan["tick"]) // design.SLOT != tick["slot"]):
                raise ValueError("invalid causal queue consumption")
            queue = np.asarray(plan["record"]["queue"], dtype="<f8")
            if digest(queue.tobytes()) != plan["queue_sha256_le_f64"]:
                raise ValueError("queue digest differs")
            expected = queue[tick["slot"]]
            used.add(plan["id"])
        if not np.array_equal(expected, tick["motor"]):
            raise ValueError("consumed motor reference differs from selected queue")
        motor = np.asarray(expected)
        x = plant(x, backend.MIX @ motor)
        if not np.array_equal(x, tick["next_state"]):
            raise ValueError("independent feedback replay differs")
        previous_feedback_ns, previous_consumed_tick = tick["feedback_ns"], i
    if not np.array_equal(x, episode["final_state"]):
        raise ValueError("final state differs")
    timing = [p["planner_wall_ns"]/1e6 for p in plans if "planner_wall_ns" in p]
    first = [(p["first_consumed_ns"]-p["release_ns"])/1e6 for p in plans if "first_consumed_ns" in p]
    tick_lag = [(r["consumed_ns"]-r["scheduled_ns"])/1e6 for r in ticks.values()]
    fed_back = [p["id"] for p in plans if "rpc_start_ns" in p
                and p["last_consumed_tick"] is not None
                and ticks[p["last_consumed_tick"]]["plan_id"] is not None]
    from collections import Counter
    return dict(verified=True, online_loop_observed=bool(fed_back), requests_using_planned_output_feedback=fed_back,
                requested=design.RELEASES, dispositions=dict(Counter(p["status"] for p in plans)),
                distinct_plans_consumed=len(used), control_rows=len(ticks), missed_ticks=len(skipped),
                motor_samples_from_plans=sum(r["plan_id"] is not None for r in ticks.values()),
                planner_ms=distributions(timing), release_to_first_consume_ms=distributions(first),
                control_lateness_ms=distributions(tick_lag), final_errors=model.errors(x))


def main():
    if sys.argv[1:2] == ["verify"]:
        parser = argparse.ArgumentParser(description="Recheck a stored board trace against the pinned HOP dynamics")
        parser.add_argument("trace", type=Path)
        parser.add_argument("--hop", type=Path, required=True)
        args = parser.parse_args(sys.argv[2:])
        with gzip.open(args.trace, "rt") as f:
            result = verify(json.load(f), model.plant(args.hop))
        print(json.dumps(result))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--planner-cpu", type=int, default=4)
    parser.add_argument("--control-cpu", type=int, default=5)
    parser.add_argument("--deadline-ms", type=int, choices=(50,100), default=100)
    parser.add_argument("--queue-timing", choices=("release_age", "fixed_activation"), default="release_age",
                        help="optionally predict to a scheduled switch and begin its new queue at slot zero")
    parser.add_argument("--initial", choices=("registered", "near_hover"), default="registered",
                        help="use the first archived start, or 2 percent of its displacement from hover")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    specs = args.runtime / "worker_runtimes.json"
    hop = args.runtime / "hop"
    samples, historical, hashes = replay.archive()
    sample = next(s for s in samples if s["previous_controls"] is None)
    original_state = np.array(sample["state"], dtype=float)
    if args.initial == "near_hover":
        sample = dict(sample, state=(backend.GOAL + .02 * (original_state - backend.GOAL)).tolist())
    protocol = dict(state_source="online pinned HOP software plant", terminal_output="in-memory log only",
                    initial_condition=args.initial, source_fixture_sha256=sample["input_sha256"],
                    origin_state=original_state.tolist(), initial_state=sample["state"],
                    deadline_ms=args.deadline_ms, nominal_tick_ns=design.TICK_NS, queue_timing=args.queue_timing,
                    planner_cpu=args.planner_cpu, control_cpu=args.control_cpu)
    replay.write(args.out/"protocol.json", protocol)
    plant = model.plant(hop)
    os.sched_setaffinity(0, {args.planner_cpu})
    spec = runtime.runtime_provenance(specs)["specification"]["current"]
    worker = replay.Worker(spec, "paces", historical["provenance"]["config"],
                           args.out / "generated", hop, specs)
    try:
        replay.write(args.out/"setup.json", worker.metadata)
        os.sched_setaffinity(0, {args.control_cpu})
        result = {}
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                episode(worker, plant, sample, executor, args.deadline_ms, result, args.queue_timing)
        except Exception as exc:
            result["execution_error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            with gzip.open(args.out/"trace.json.gz", "xt") as f:
                json.dump(result, f, separators=(",",":"), allow_nan=False)
        summary = verify(result, plant)
        summary.update(scope="board-timed online hover planner, virtual HOP feedback, in-memory four-motor sink",
                       host=platform.node(), machine=platform.machine(), kernel=platform.release(),
                       clock="time.monotonic_ns", planner_cpu=args.planner_cpu, consumer_cpu=args.control_cpu,
                       initial_fixture=sample["input_sha256"], initial_condition=args.initial, archive=hashes,
                       trace_sha256=digest((args.out/"trace.json.gz").read_bytes()),
                       script_sha256=digest(Path(__file__).read_bytes()), deadline_ms=args.deadline_ms)
        replay.write(args.out/"summary.json", summary)
        print(json.dumps(summary, allow_nan=False))
        if not summary["online_loop_observed"]:
            raise SystemExit("No later request consumed feedback from a planned motor output")
    finally:
        replay.write(args.out/"close.json", worker.close())


if __name__ == "__main__":
    main()
