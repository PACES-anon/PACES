"""Measured-delay MuJoCo replay for the Fig. 1 PiPER-L gripper transfer."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from . import planner
from .plant import PHYSICS_DT, Plant
from .run import CONTROL_DT, EPISODE_DURATION, FLAGS, ROOT, digest, freeze_input, protocol, save_json, summarize

TICK_NS = round(PHYSICS_DT * 1e9)
STRIDE = round(CONTROL_DT / PHYSICS_DT)
TICKS = round(EPISODE_DURATION / PHYSICS_DT)
METHODS = ("full", "time", "paces", "fixed")
BUDGETS_MS = (50, 100)
STATUSES = ("installed", "busy", "over_budget", "expired", "after_episode", "invalid")


def stage_costs(plant, physics, pre_step_bias):
    """Evaluate the running objective on all physical steps, including fallback."""
    q = np.asarray(physics["q_rad"])[:-1]
    dq = np.asarray(physics["dq_rad_s"])[:-1]
    applied = np.asarray(physics["applied_torque_nm"])[1:]
    bias = np.asarray(pre_step_bias)
    if not (bias.shape == applied.shape == q.shape == dq.shape):
        raise ValueError("One six-axis bias and applied torque per physical step required")
    qref, dqref = plant.reference(np.arange(len(q)) * PHYSICS_DT)
    return PHYSICS_DT * (
        planner.POSITION_WEIGHT * np.sum((q - qref)**2, axis=1)
        + planner.VELOCITY_WEIGHT * np.sum((dq - dqref)**2, axis=1)
        + planner.TORQUE_WEIGHT * np.sum((applied - bias)**2, axis=1)
    )


def task_cost(plant, physics, pre_step_bias):
    return float(stage_costs(plant, physics, pre_step_bias).sum())


def as_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def complete_at(tick, elapsed_ns):
    return tick + (elapsed_ns + TICK_NS - 1) // TICK_NS


def disposition(tick, elapsed_ns, budget_ms, horizon, valid):
    ready = complete_at(tick, elapsed_ns)
    if not valid:
        return "invalid"
    if elapsed_ns > budget_ms * 1_000_000:
        return "over_budget"
    if ready >= TICKS:
        return "after_episode"
    if (ready - tick) // STRIDE >= horizon:
        return "expired"
    return "installed"


def measured_request(plant, tick, method, fixed_horizon, budget_ms, solve, check_queue):
    """The stopwatch includes observation, dynamics, reference, solve, queue copy and check."""
    start_ns = perf_counter_ns()
    inputs = freeze_input(plant, tick, STRIDE)
    plan = None
    diagnostics = {}
    error = None
    commands = None
    try:
        plan, diagnostics = solve(method, inputs, fixed_horizon=fixed_horizon if method == "fixed" else None)
        check_queue(plan, inputs)
        commands = plan.commands.copy()
    except (RuntimeError, ValueError) as e:
        error = str(e)
    elapsed = perf_counter_ns() - start_ns
    horizon = plan.horizon if plan is not None else None
    status = disposition(tick, elapsed, budget_ms, horizon, error is None)
    return dict(tick=tick, status=status, latency_ns=elapsed, ready_tick=complete_at(tick, elapsed),
                input=inputs, horizon=horizon, objective=plan.objective if plan is not None else None,
                commands=commands if commands is not None else (plan.commands if plan is not None else None),
                candidate_solves=len(plan.candidates) if plan is not None else 0,
                certificate_ns=diagnostics.get("certificate_ns", 0),
                stop_before=diagnostics.get("stop_before"), error=error)


def episode(method, budget_ms, fixed_horizon, solve, check_queue):
    plant = Plant()
    records = []
    samples = [plant.sample()]
    bias = np.empty((TICKS, planner.JOINTS))
    source = np.full(TICKS, -1, dtype=np.int32)
    rows = np.full(TICKS, -1, dtype=np.int16)
    pending = active = None
    for tick in range(TICKS):
        if pending is not None and pending["ready_tick"] <= tick:
            if pending["status"] == "installed":
                active = pending
            pending = None
        if tick % STRIDE == 0:
            if pending is None:
                pending = measured_request(plant, tick, method, fixed_horizon, budget_ms, solve, check_queue)
                records.append(pending)
                if pending["ready_tick"] == tick:  # A zero measurement could be supplied by a test clock.
                    if pending["status"] == "installed":
                        active = pending
                    pending = None
            else:
                records.append(dict(tick=tick, status="busy"))
        bias[tick] = plant.data.qfrc_bias[plant.dof_ids]
        command = bias[tick]
        if active is not None:
            row = (tick - active["tick"]) // STRIDE
            if row < active["horizon"]:
                source[tick] = active["tick"] // STRIDE
                rows[tick] = row
                command = active["commands"][row]
        samples.append(plant.step(command))
    physics = {k: np.asarray([sample[k] for sample in samples]) for k in samples[0]}
    physics["tick"] = np.arange(TICKS+1)
    physics.update(pre_step_bias=bias, source_release=source, queue_row=rows)
    return records, physics, episode_summary(plant, records, physics)


def percentiles(values):
    return {f"p{p}": float(np.percentile(values, p)) for p in (50, 95)} if len(values) else {}


def episode_summary(plant, requests, physics):
    solved = [r for r in requests if r["status"] != "busy"]
    hist = Counter(r["horizon"] for r in solved if r["horizon"] is not None)
    result = summarize(physics, hist, sum(r["candidate_solves"] for r in solved))
    statuses = Counter(r["status"] for r in requests)
    first = next((r for r in requests if r["status"] == "installed"), None)
    costs = stage_costs(plant, physics, physics["pre_step_bias"])
    hold = physics["source_release"] < 0
    result.update(
        scheduled=len(requests), launched=len(solved), statuses={key: statuses[key] for key in STATUSES},
        latency_ms=percentiles([r["latency_ns"] / 1e6 for r in solved]),
        effective_delivery_fraction=statuses["installed"] / len(requests),
        first_completion_ms=solved[0]["latency_ns"] / 1e6,
        first_installed_ms=first["ready_tick"] * PHYSICS_DT * 1000 if first else None,
        first_installed_row=(first["ready_tick"]-first["tick"]) // STRIDE if first else None,
        hold_physics_ticks=int(hold.sum()), first_row_physics_ticks=int(np.count_nonzero(physics["queue_row"] == 0)),
        later_row_physics_ticks=int(np.count_nonzero(physics["queue_row"] > 0)),
        execution_cost=float(costs.sum()), hold_execution_cost=float(costs[hold].sum()),
        installed_queue_execution_cost=float(costs[~hold].sum()),
        any_violation_ticks=int(np.count_nonzero(np.logical_or.reduce([physics[k][1:] for k in FLAGS]))))
    return result


def store_episode(folder, records, physics, result):
    folder.mkdir()
    with (folder / "replans.jsonl.gz").open("wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0) as log:
        for r in records:
            log.write((json.dumps(r, default=as_json, separators=(",", ":"), allow_nan=False) + "\n").encode())
    np.savez_compressed(folder / "physics.npz", **physics)
    save_json(folder / "summary.json", result)
    save_json(folder / "sha256.json", {k: digest(folder / k) for k in ("replans.jsonl.gz","physics.npz","summary.json")})


def order(round_index):
    # Four-sequence Williams square; each method occupies each position at each budget.
    methods = [METHODS[(i + round_index) % 4] for i in (0, 1, 3, 2)]
    budgets = BUDGETS_MS if round_index % 2 == 0 else tuple(reversed(BUDGETS_MS))
    return [(method, budget) for budget in budgets for method in methods]


def load_log(folder):
    with gzip.open(folder / "replans.jsonl.gz", mode="rt") as log:
        return [json.loads(line) for line in log]


def groups(folder, schedule):
    result = []
    for budget_ms in BUDGETS_MS:
        for method in METHODS:
            paths = [folder / r["directory"] for r in schedule if r["method"] == method and r["budget_ms"] == budget_ms]
            summaries = [json.loads((p / "summary.json").read_text()) for p in paths]
            records = [r for p in paths for r in load_log(p)]
            counts = Counter(r["status"] for r in records)
            latencies = [r["latency_ns"] / 1e6 for r in records if r["status"] != "busy"]
            def values(key):
                return [s[key] for s in summaries if s[key] is not None]
            def median(key):
                available = values(key)
                return float(np.median(available)) if available else None
            result.append(dict(method=method, budget_ms=budget_ms, episodes=len(paths),
                successes=sum(s["success"] for s in summaries), scheduled=len(records), launched=len(latencies),
                statuses={k:counts[k] for k in STATUSES}, latency_ms=percentiles(latencies),
                effective_delivery_fraction=counts["installed"]/len(records),
                completed_within_budget=sum(x <= budget_ms for x in latencies),
                settle_confirmed_s_median=median("settle_confirmed_s"),
                final_goal_error_m_median=median("final_goal_error_m"),
                final_orientation_error_rad_median=median("final_orientation_error_rad"),
                tracking_rms_m_median=median("tracking_rms_m"), execution_cost_median=median("execution_cost"),
                hold_execution_cost_median=median("hold_execution_cost"),
                installed_queue_execution_cost_median=median("installed_queue_execution_cost"),
                candidate_solves=sum(values("candidate_solves")),
                certificate_ms=percentiles([r["certificate_ns"]/1e6 for r in records if r["status"] != "busy"]),
                first_completion_ms=percentiles(values("first_completion_ms")),
                first_installed_ms=percentiles(values("first_installed_ms")),
                hold_physics_ticks=sum(values("hold_physics_ticks")),
                any_violation_ticks=sum(values("any_violation_ticks")),
                violation_ticks={k:sum(s["violation_ticks"][k] for s in summaries) for k in FLAGS},
                per_episode_p95_ms=[s["latency_ms"].get("p95") for s in summaries]))
    return result


def run(folder, fixed_horizon, rounds, cpu):
    from experiments.piper_screening.benchmark_env import resources, check_queue
    from .screening import solve
    metadata = resources(cpu)
    base = protocol()
    for name in ("experiments/piper_transfer/delayed.py", "experiments/piper_transfer/screening.py",
                 "experiments/piper_screening/benchmark_env.py"):
        base["source_sha256"][name] = digest(ROOT / name)
    base.update(protocol_version=2, selection="shared backend with full, time-only, PACES, development-fixed horizon",
        fixed_horizon=fixed_horizon, budgets_ms=list(BUDGETS_MS), interleaved_rounds=rounds,
        environment={**base["environment"], **metadata},
        delivery="One nonpreemptive worker, drop busy releases. Measure freeze_input through validated queue copy. "
                 "Availability is rounded up to a 2 ms actuator tick. A completed queue within the wall-time "
                 "budget installs only before episode end with at least one live row. Index every installed "
                 "queue relative to its observation tick at 20 ms per row. Use current bias torque with no live row.",
        execution_cost="Sum the planner's three running terms over actual 2 ms physical steps, using true "
                       "pre-step q, dq, reference and bias, and actual applied torque. Includes hold steps.",
        population="Repeated runs from the same registered initial state. Wall time is injected into simulator time. "
                   "Import, plant setup and one warm-up solve per method occur before recording.")
    save_json(folder / "protocol.json", base)
    warmup_plant = Plant()
    inputs = freeze_input(warmup_plant, 0, STRIDE)
    for method in METHODS:
        plan, _ = solve(method, inputs, fixed_horizon=fixed_horizon if method == "fixed" else None)
        check_queue(plan, inputs)
    schedule = []
    for r in range(rounds):
        for method, budget in order(r):
            name = f"r{r+1:02d}-{budget}-{method}"
            records, physics, result = episode(method, budget, fixed_horizon, solve, check_queue)
            store_episode(folder / name, records, physics, result)
            schedule.append(dict(round=r+1, method=method, budget_ms=budget, directory=name))
            print(f"{name}  {result['statuses']}  P95 {result['latency_ms'].get('p95'):.3f} ms", flush=True)
            del records, physics
    save_json(folder / "schedule.json", schedule)
    save_json(folder / "summary.json", groups(folder, schedule))
    manifests = ["protocol.json", "schedule.json", "summary.json",
                 *(r["directory"] + "/sha256.json" for r in schedule)]
    save_json(folder / "sha256.json", {name:digest(folder/name) for name in manifests})


def check_hashes(folder):
    for name, expected in json.loads((folder / "sha256.json").read_text()).items():
        if digest(folder / name) != expected:
            raise ValueError(f"SHA-256 mismatch: {folder / name}")


def close(a, b, label, atol=1e-10):
    np.testing.assert_allclose(a, b, atol=atol, rtol=1e-10, err_msg=label)


def compare_summary(stored, rebuilt, label):
    if isinstance(stored, dict):
        if rebuilt.keys() != stored.keys():
            raise ValueError(f"Summary keys differ: {label}")
        for key in stored:
            compare_summary(stored[key], rebuilt[key], f"{label}.{key}")
    elif isinstance(stored, list):
        if len(stored) != len(rebuilt):
            raise ValueError(f"Summary length differs: {label}")
        for i, item in enumerate(stored):
            compare_summary(item, rebuilt[i], f"{label}[{i}]")
    elif isinstance(stored, float):
        close(stored, rebuilt, label)
    elif stored != rebuilt:
        raise ValueError(f"Unexpected {label}: {rebuilt} vs {stored}")


def verify_episode(folder, entry):
    """Rebuild row ownership from all completion times, then replay the MuJoCo plant."""
    check_hashes(folder)
    recs = load_log(folder)
    if [r["tick"] for r in recs] != list(range(0, TICKS, STRIDE)):
        raise ValueError(f"Missing or reordered release in {folder}")
    expected_source = np.full(TICKS, -1)
    expected_row = np.full(TICKS, -1)
    busy_until_ns = 0
    for index, r in enumerate(recs):
        tick = r["tick"]
        if tick*TICK_NS < busy_until_ns:
            if r != dict(tick=tick, status="busy"):
                raise ValueError(f"Missing busy release at {tick}")
            continue
        elapsed = r["latency_ns"]
        if elapsed < 0:
            raise ValueError(f"Negative elapsed time at {tick}")
        busy_until_ns = tick*TICK_NS + elapsed
        ready = complete_at(tick, elapsed)
        status = disposition(tick, elapsed, entry["budget_ms"], r["horizon"], r["error"] is None)
        if ready != r["ready_tick"] or status != r["status"]:
            raise ValueError(f"Inconsistent queue disposition at {tick}")
        if status == "installed":
            signals = np.asarray(r["commands"], dtype=float)
            if signals.shape != (r["horizon"], planner.JOINTS) or not np.isfinite(signals).all():
                raise ValueError(f"Invalid queue at {tick}")
            # A newly installed queue replaces the prior one, even when it has a shorter horizon.
            expected_source[ready:] = -1
            expected_row[ready:] = -1
            remaining = np.arange(ready, min(TICKS, tick+r["horizon"]*STRIDE))
            expected_source[remaining] = index
            expected_row[remaining] = (remaining-tick) // STRIDE
    plant = Plant()
    samples = [plant.sample()]
    pre_step_bias = np.empty((TICKS, planner.JOINTS))
    for tick, (origin, row) in enumerate(zip(expected_source, expected_row)):
        if tick % STRIDE == 0:
            r = recs[tick // STRIDE]
            if r["status"] != "busy":
                rebuilt = freeze_input(plant, tick, STRIDE)
                if r["input"].keys() != rebuilt.keys():
                    raise ValueError(f"Missing public input at {tick}")
                for key in rebuilt:
                    close(r["input"][key], rebuilt[key], f"{folder.name} input/{tick}/{key}")
        pre_step_bias[tick] = plant.data.qfrc_bias[plant.dof_ids]
        command = recs[origin]["commands"][row] if origin >= 0 else pre_step_bias[tick]
        samples.append(plant.step(command))
    physics = {key: np.asarray([s[key] for s in samples]) for key in samples[0]}
    physics.update(tick=np.arange(TICKS+1), pre_step_bias=pre_step_bias,
                   source_release=expected_source, queue_row=expected_row)
    with np.load(folder / "physics.npz", allow_pickle=False) as archive:
        if set(physics) != set(archive.files):
            raise ValueError(f"Physics channel mismatch: {folder}")
        for key, arr in physics.items():
            if arr.dtype.kind in "biu":
                np.testing.assert_array_equal(archive[key], arr, err_msg=f"{folder}/{key}")
            else:
                close(archive[key], arr, f"{folder}/{key}")
    result = episode_summary(plant, recs, physics)
    compare_summary(json.loads((folder / "summary.json").read_text()), result, folder.name)


def verify(folder):
    check_hashes(folder)
    schedule = json.loads((folder / "schedule.json").read_text())
    details = json.loads((folder / "protocol.json").read_text())
    expected = [(i+1,m,b) for i in range(details["interleaved_rounds"]) for m,b in order(i)]
    if expected != [(r["round"], r["method"], r["budget_ms"]) for r in schedule]:
        raise ValueError("Unexpected episode order")
    for entry in schedule:
        verify_episode(folder / entry["directory"], entry)
    result = groups(folder, schedule)
    compare_summary(json.loads((folder / "summary.json").read_text()), result, "campaign")
    return dict(verified_episodes=len(schedule), verified_physics_steps=len(schedule)*TICKS,
                groups=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="command")
    measure = modes.add_parser("run", help="collect new measured latencies and simulate their effect")
    measure.add_argument("--out", required=True, type=Path)
    measure.add_argument("--fixed-horizon", required=True, type=int, choices=planner.HORIZONS)
    measure.add_argument("--rounds", default=4, type=int)
    measure.add_argument("--cpu", type=int, default=None)
    replay = modes.add_parser("verify", help="reconstruct archived scheduling, all release inputs and physical trajectories")
    replay.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        print(json.dumps(verify(args.data), indent=2))
        return
    out = args.out.resolve()
    if out.exists() or args.rounds <= 0:
        parser.error("Specify a new output directory and a positive number of rounds")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        run(stage, args.fixed_horizon, args.rounds, args.cpu)
        stage.rename(out)


if __name__ == "__main__":
    main()
