"""Paced, in-memory PiPER-L controller replay on the registered 400 frozen requests."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy

from experiments.piper_transfer import planner, screening


INPUT_SHA256 = "eafa03d280ec2444bcf13448459a2bb3c8d084e411f98fce8d27f2670ff47e6e"
TICK_NS = 2_000_000
STAGE_NS = 20_000_000
STRIDE = STAGE_NS // TICK_NS
TOTAL = 400
clock = time.monotonic_ns


def inputs(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != INPUT_SHA256:
        raise ValueError("Wrong PiPER transfer data")
    with gzip.open(path, "rt") as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != TOTAL:
        raise ValueError("Incomplete input stream")
    states = []
    for i, row in enumerate(records):
        state = row["input"]
        if (row["release"] != i or row["tick"] != STRIDE * i
                or abs(row["time_s"] - i * 0.02) > 1e-9
                or state["dt"] != 0.02 or tuple(state["horizons"]) != planner.HORIZONS):
            raise ValueError(f"Unexpected release or candidate domain at {i}")
        states.append({k: np.asarray(v, dtype=np.float64) if k not in ("horizons", "dt") else v
                       for k, v in state.items()})
    return records, states


def solve(method, state):
    plan, diag = screening.solve(method, state, fixed_horizon=4)
    bounds = state["torque_limits"]
    commands = np.array(plan.commands, copy=True)
    if (plan.horizon not in planner.HORIZONS or commands.shape != (plan.horizon, 6)
            or not np.isfinite(plan.objective) or not np.isfinite(commands).all()
            or np.any(commands < bounds[:, 0] - planner.PRIMAL_TOL)
            or np.any(commands > bounds[:, 1] + planner.PRIMAL_TOL)):
        raise ValueError("Invalid torque queue")
    return plan, commands, diag


def worker(pipe, path, method):
    try:
        _, states = inputs(path)
        solve(method, states[0])
        pipe.send({"ready": True})
        while (idx := pipe.recv()) is not None:
            start = clock()
            plan, commands, diag = solve(method, states[idx])
            ready = clock()
            pipe.send(dict(release=idx, start_ns=start, ready_ns=ready, horizon=plan.horizon,
                           objective=plan.objective, commands_nm=commands.tolist(), **diag))
    except Exception as exc:
        pipe.send({"error": repr(exc)})
    finally:
        pipe.close()


def receive(pipe):
    reply = pipe.recv()
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


def capture(pipe, states, budget_ms):
    origin = clock()
    requests, uses = [], []
    active = pending = None
    next_tick = 0
    last_tick = TOTAL * STRIDE

    def collect():
        nonlocal pending, active
        if pending is None or not pipe.poll():
            return
        result = receive(pipe)
        observed = clock()
        if result["release"] != pending["release"]:
            raise ValueError("Worker returned a different request")
        pending.update(result, observed_ns=observed)
        age = observed - pending["scheduled_ns"]
        if observed >= origin + last_tick * TICK_NS:
            pending["status"] = "after_episode"
        elif age > budget_ms * 1_000_000:
            pending["status"] = "over_budget"
        elif age >= result["horizon"] * STAGE_NS:
            pending["status"] = "expired"
        else:
            pending["status"] = "installed"
            pending["installed_ns"] = observed
            active = pending
        pending = None

    while next_tick < last_tick:
        remaining = origin + next_tick * TICK_NS - clock()
        if remaining > 0:
            time.sleep(remaining / 1e9)
        now = clock()
        tick = min((now-origin) // TICK_NS, last_tick)
        if tick < next_tick:
            continue
        collect()
        while len(requests) <= min(TOTAL-1, tick // STRIDE):
            release = len(requests)
            scheduled = origin + release * STAGE_NS
            row = dict(release=release, scheduled_ns=scheduled, observed_release_ns=clock())
            requests.append(row)
            if release < tick // STRIDE:
                row["status"] = "missed_release"
            elif pending is not None:
                row["status"] = "busy"
            else:
                row.update(dispatch_ns=clock(), status="pending")
                pipe.send(release)
                pending = row
        if tick >= last_tick:
            break
        # Record only ticks actually visited. A later wake-up never backfills a use.
        stamp = clock()
        used_tick = (stamp-origin) // TICK_NS
        if used_tick != tick:
            next_tick = tick+1
            continue
        release = tick // STRIDE
        stage = release - active["release"] if active else -1
        if active is not None and 0 <= stage < active["horizon"]:
            source = active["release"]
            command = active["commands_nm"][stage]
        else:
            source, stage = None, None
            command = states[release]["bias"].tolist()
        uses.append(dict(tick=tick, consume_ns=stamp, source_release=source,
                         queue_row=stage, torque_nm=command))
        next_tick = tick+1
    if pending:
        if not pipe.poll(15):
            raise RuntimeError("Worker failed to return after episode")
        collect()
    return dict(origin_ns=origin, tick_ns=TICK_NS, stage_ns=STAGE_NS, budget_ms=budget_ms,
                requests=requests, uses=uses)


def audit(data, records, states):
    requests, uses = data["requests"], data["uses"]
    if [r["release"] for r in requests] != list(range(TOTAL)):
        raise ValueError("Missing release disposition")
    if len(uses) == 0 or [u["tick"] for u in uses] != sorted(set(u["tick"] for u in uses)):
        raise ValueError("Empty or unordered consumer trace")
    checked = solves = 0
    origin = data["origin_ns"]
    method = data["method"]
    latencies, installed = [], []
    for i, row in enumerate(requests):
        if row["scheduled_ns"] != origin + i * STAGE_NS:
            raise ValueError("Nominal release stamp changed")
        if row["status"] in ("busy", "missed_release"):
            if "commands_nm" in row:
                raise ValueError("A skipped request has a result")
            continue
        if row["status"] not in ("installed", "expired", "over_budget", "after_episode"):
            raise ValueError("Unknown plan disposition")
        if not (row["scheduled_ns"] <= row["dispatch_ns"] <= row["start_ns"]
                <= row["ready_ns"] <= row["observed_ns"]):
            raise ValueError("Non-causal timestamps")
        age = row["observed_ns"] - row["scheduled_ns"]
        status = ("after_episode" if row["observed_ns"] >= origin + TOTAL * STAGE_NS else
                  "over_budget" if age > data["budget_ms"] * 1_000_000 else
                  "expired" if age >= row["horizon"] * STAGE_NS else "installed")
        if row["status"] != status:
            raise ValueError("Invalid installation age")
        if status == "installed":
            if row["installed_ns"] != row["observed_ns"]:
                raise ValueError("Invalid install timestamp")
            installed.append((row["installed_ns"], i))
        latencies.append((row["ready_ns"] - row["start_ns"]) / 1e6)
        full, commands, _ = solve("full", states[i])
        source = records[i]
        if (full.horizon != source["horizon"] or abs(full.objective-source["objective"]) > 1e-9
                or not np.allclose(commands, source["commands"], atol=1e-8, rtol=0)):
            raise ValueError(f"Canonical Full changed relative to archive at {i}")
        expected = full
        n = row["solved"]
        if method == "fixed":
            expected, _, _ = solve("fixed", states[i])
            if n != 1 or row["horizon"] != 4:
                raise ValueError("Fixed-N=4 domain changed")
        elif method == "full" and n != len(planner.HORIZONS):
            raise ValueError("Incomplete Full scan")
        elif method == "paces" and n < len(planner.HORIZONS):
            if not (0 < n and row["stop_before"] == planner.HORIZONS[n]
                    and min(c.objective for c in full.candidates[n:]) >= row["lower_at_stop"]
                    > row["upper_at_stop"] >= full.objective):
                raise ValueError(f"Invalid certified suffix at {i}")
        if (row["horizon"] != expected.horizon or row["objective"] != expected.objective
                or np.asarray(row["commands_nm"], dtype="<f8").tobytes()
                != np.asarray(expected.commands, dtype="<f8").tobytes()):
            raise ValueError(f"Complete output mismatch at {i}")
        checked += 1
        solves += n

    if not checked:
        raise ValueError("No computed plan")
    from bisect import bisect_right
    first_use = {}
    source_uses = 0
    for u in uses:
        tick = u["tick"]
        if tick != (u["consume_ns"]-origin)//TICK_NS or not 0 <= tick < TOTAL*STRIDE:
            raise ValueError("Consumer stamp does not belong to its tick")
        j = bisect_right(installed, (u["consume_ns"], TOTAL)) - 1
        latest = requests[installed[j][1]] if j >= 0 else None
        cycle = tick // STRIDE
        stage = cycle-latest["release"] if latest else -1
        if latest and stage < latest["horizon"]:
            expected, source_idx, idx = latest["commands_nm"][stage], latest["release"], stage
            source_uses += 1
            first_use.setdefault(source_idx, u["consume_ns"])
        else:
            expected, source_idx, idx = states[cycle]["bias"], None, None
        if (u["source_release"] != source_idx or u["queue_row"] != idx
                or not np.array_equal(expected, u["torque_nm"])):
            raise ValueError("Consumer did not use the current installed queue or frozen bias")
    def quantiles(values):
        return {f"p{p}": float(np.percentile(values, p)) for p in (50,95,99)} if values else {}
    first_use_ms = [(stamp - requests[i]["scheduled_ns"]) / 1e6 for i, stamp in first_use.items()]
    return dict(releases=TOTAL, disposition=dict(Counter(r["status"] for r in requests)),
                full_reference_checks=checked, solved_candidates=solves,
                scheduled_ticks=TOTAL*STRIDE, consumed_ticks=len(uses),
                missed_ticks=TOTAL*STRIDE-len(uses), queue_ticks=source_uses,
                frozen_bias_ticks=len(uses)-source_uses,
                plans_consumed=len(first_use),
                release_to_first_use_ms=quantiles(first_use_ms),
                planner_latency_ms=quantiles(latencies),
                planner_latency_max_ms=max(latencies))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    out = parser.add_mutually_exclusive_group(required=True)
    out.add_argument("--out", type=Path)
    out.add_argument("--verify", type=Path)
    parser.add_argument("--method", choices=("paces","full","fixed"), default="paces")
    parser.add_argument("--budget-ms", type=int, choices=(50,100), default=50)
    args = parser.parse_args()
    records, states = inputs(args.input)
    if args.verify:
        with gzip.open(args.verify, "rt") as stream:
            data = json.load(stream)
        if data["input_sha256"] != INPUT_SHA256 or audit(data, records, states) != data["summary"]:
            raise ValueError("Run metadata or summary mismatch")
        print(json.dumps(data["summary"], sort_keys=True))
        return
    if args.out.exists():
        parser.error("Use a fresh output path")
    threads = {key:os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                   "MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS")}
    if any(value != "1" for value in threads.values()):
        parser.error("Set all four numerical thread counts to 1 (see PIPER.md)")
    parent, child = multiprocessing.get_context("spawn").Pipe()
    process = multiprocessing.get_context("spawn").Process(target=worker, args=(child,args.input,args.method))
    process.start()
    child.close()
    try:
        if not parent.poll(60) or not receive(parent).get("ready"):
            raise RuntimeError("Worker startup failed")
        data = capture(parent, states, args.budget_ms)
        parent.send(None)
    finally:
        parent.close()
        process.join(3)
        if process.is_alive():
            process.terminate()
            process.join()
    model_path = Path("/proc/device-tree/model")
    data.update(method=args.method, input_sha256=INPUT_SHA256, board_host=platform.node(),
                device_model=model_path.read_bytes().rstrip(b"\0").decode() if model_path.is_file() else None,
                operating_system=platform.platform(), python=sys.version, numpy=np.__version__,
                scipy=scipy.__version__, numerical_threads=threads,
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                scope="Paced MuJoCo frozen PiPER joint states, in-memory torque consumer, no actuator transport.")
    data["summary"] = audit(data, records, states)
    with args.out.open("xb") as raw, gzip.open(raw, "wt") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",",":"))
    print(json.dumps(data["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
