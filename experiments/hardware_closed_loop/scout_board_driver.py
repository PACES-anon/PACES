"""Paced Scout planner and shadow wheel-command consumer, with no robot transport.

Run as python -B -m experiments.hardware_closed_loop.scout_board_driver CAPTURE
--source-record SOURCE.json --assets EXPERIMENTS. The capture uses scout_shadow's
ordered format. Its simulated or recorded observations are paced at their
original 200-ms interval. A spawned process owns the canonical planner.

For a live read-only observation pipe, replace CAPTURE with - and pass --cycles.
Each JSON line carries seq, state_rx_ns and observation (five Scout values as
documented in scout_shadow). The upstream adapter must stamp state_rx_ns on
the same host CLOCK_MONOTONIC at state receipt, with increasing seq and stamp.
The source record must describe the adapter and frames and set source_kind to
live_telemetry. No sample is reused for a new request. stdout is a JSON run
record; output samples represent desired wheel references in memory. If the
first observation is fresh, the startup queue holds its measured wheel speeds
for two 100-ms stages, as in the Scout execution protocol. Otherwise it is zero.
"""

import argparse
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import threading
import time

from .scout_shadow import ASSET_HASHES, observations, prepare_controllers


TICK = 2_000_000
RELEASE = 200_000_000
STAGE = 100_000_000
clock = time.monotonic_ns


def worker(channel, method, assets):
    try:
        from experiments.scout_fixed_mpc.backend import Controller
        from experiments.scout_fixed_mpc.run import SettlingGuidance, request

        modes = [] if method == "fixed" else [method]
        template, controllers = prepare_controllers(modes, assets)
        controller = Controller(template, "fixed", 10) if method == "fixed" else controllers[method]
        guidance = SettlingGuidance()
        channel.send({"ready": True, "pid": os.getpid()})
        while True:
            message = channel.recv()
            if message is None:
                return
            cycle, values = message
            start = clock()
            result = request(controller, template, guidance, values)
            channel.send((cycle, start, clock(), result))
    except Exception as exc:
        channel.send({"error": repr(exc)})
    finally:
        channel.close()


class LiveStates:
    """Read stdin independently; the scheduler only snapshots the latest sample."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest = None
        self.error = None
        self.count = 0
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        try:
            # The input thread may still be waiting for a newline at exit. A
            # private stream leaves Python's global stdin lock available.
            with os.fdopen(os.dup(sys.stdin.fileno()), "rb") as pipe:
                while line := pipe.readline(64*1024):
                    if not line.endswith(b"\n"):
                        raise ValueError("expected newline-terminated JSONL below 64 KiB")
                    received = clock()
                    row = json.loads(line)
                    seq, stamp, values = row["seq"], row["state_rx_ns"], row["observation"]
                    if (type(seq) is not int or seq < 0 or type(stamp) is not int
                            or not 0 <= stamp <= received or not isinstance(values, list)
                            or len(values) != 5 or any(type(x) not in (int, float)
                                                       or not math.isfinite(x) for x in values)):
                        raise ValueError("invalid live observation or foreign monotonic clock")
                    with self.lock:
                        if self.latest and (seq <= self.latest["seq"] or stamp <= self.latest["state_rx_ns"]):
                            raise ValueError("live observation sequence or timestamp regressed")
                        self.latest = dict(seq=seq, state_rx_ns=stamp, observation=values, ingress_ns=received)
                        self.count += 1
        except Exception as exc:
            with self.lock:
                self.error = repr(exc)

    def __call__(self, cycle, scheduled, now):
        with self.lock:
            if self.error:
                raise ValueError(self.error)
            return self.latest


def paced_states(records):
    if any(stamp - records[0][1] != i * RELEASE for i, stamp, _, _ in records):
        raise ValueError("expected consecutive 200-ms Scout releases")

    def snapshot(cycle, scheduled, now):
        seq, stamp, values, busy = records[cycle]
        return dict(seq=seq, source_release_ns=stamp, state_rx_ns=now,
                    observation=values, original_planner_busy=busy)

    return snapshot


def run(channel, count, snapshot, budget, max_age):
    origin = clock()
    rows, uses, missed = [], [], []
    next_tick = 0
    ticks_per_release = RELEASE // TICK
    end_tick = count * ticks_per_release
    pending = active = initial_wheels = None
    last_input = -1

    def collect(tick, ended=False):
        nonlocal pending, active
        if pending is None or not channel.poll():
            return
        reply = channel.recv()
        if isinstance(reply, dict):
            raise RuntimeError(str(reply))
        cycle, start, ready, result = reply
        if cycle != pending["cycle"]:
            raise RuntimeError("worker request identity mismatch")
        pending.update(t_plan_start_ns=start, t_plan_ready_ns=ready, result=result,
                       t_reply_observed_ns=clock())
        if "error" in result:
            pending["status"] = "planner_error"
        elif ended or tick >= (cycle + 1) * ticks_per_release:
            pending["status"] = "stale_discard"
        elif clock() > pending["deadline_ns"]:
            pending["status"] = "late_discard"
        else:
            # Commit on this single consumer thread, before selecting its command.
            prior, active = active, pending
            commit = clock()
            if commit > pending["deadline_ns"]:
                active = prior
                pending["status"] = "late_discard"
            else:
                pending.update(status="installed", t_install_ns=commit, installed_tick=tick)
        pending = None

    while next_tick < end_tick:
        target = origin + next_tick * TICK
        delay = target - clock()
        if delay > 0:
            time.sleep(delay / 1e9)
        now = clock()
        if now < target:
            continue
        tick = min((now - origin) // TICK, end_tick)
        if tick > next_tick:
            missed.append(dict(first_tick=next_tick, count=tick-next_tick, noticed_ns=now))
        collect(tick, ended=tick == end_tick)
        latest_cycle = min(tick // ticks_per_release, count - 1)
        while len(rows) <= latest_cycle:
            cycle = len(rows)
            scheduled = origin + cycle * RELEASE
            row = dict(cycle=cycle, t_scheduled_ns=scheduled, deadline_ns=scheduled + budget,
                       t_scheduler_observed_ns=clock())
            rows.append(row)
            if cycle < tick // ticks_per_release:
                row["status"] = "missed_release"
                continue
            state = snapshot(cycle, scheduled, clock())
            row["input"] = state
            if cycle == 0 and state is not None and clock() - state["state_rx_ns"] <= max_age:
                initial_wheels = state["observation"][3:5]
            if pending is not None:
                row["status"] = "busy"
            elif state is None:
                row["status"] = "no_input"
            elif state["seq"] <= last_input or clock() - state["state_rx_ns"] > max_age:
                row["status"] = "stale_input"
            elif clock() > row["deadline_ns"]:
                row["status"] = "missed_deadline_before_dispatch"
            else:
                last_input = state["seq"]
                row.update(status="dispatched", t_release_ns=clock())
                channel.send((cycle, state["observation"]))
                pending = row
        if tick == end_tick:
            break
        # As in advance(), queue indices are relative to scheduled release.
        # Time lost to scheduler overruns never creates fictitious command uses.
        used = clock()
        queue_origin = active["t_scheduled_ns"] if active else origin
        stage = (used - queue_origin) // STAGE
        cycle = active["cycle"] if active else None
        command = [0., 0.]
        if active and stage < len(active["result"]["queue"]):
            command = active["result"]["queue"][stage]
            source = "plan"
        elif active is None and initial_wheels is not None and stage < 2:
            source = "initial_measured_wheel_hold"
            command = initial_wheels
        else:
            source = "exhausted_zero" if active else "startup_zero"
        uses.append(dict(tick=tick, t_tick_ns=now, t_consume_ns=used, source=source,
                         queue_cycle=cycle, stage=stage, wheel_reference_mps=command))
        next_tick = tick + 1

    # A return arriving after the final consumer tick can only be archived.
    if pending is not None:
        if channel.poll(2.0):
            collect(end_tick, ended=True)
        else:
            pending["status"] = "unfinished"
    return dict(t_origin_ns=origin, tick_period_ns=TICK, release_period_ns=RELEASE,
                queue_stage_ns=STAGE, deadline_budget_ns=budget, max_input_age_ns=max_age,
                scheduled_ticks=end_tick, executed_ticks=len(uses),
                missed_ticks=end_tick-len(uses), tick_overruns=missed,
                requests=rows, command_uses=uses)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", help="paced JSONL capture, or - for live read-only stdin")
    parser.add_argument("--source-record", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--method", choices=["paces", "full", "fixed"], default="paces")
    parser.add_argument("--cycles", type=int, help="how many 200-ms releases to run")
    parser.add_argument("--budget-ms", type=int, choices=[50, 100], default=50)
    parser.add_argument("--max-input-age-ms", type=int, default=200)
    args = parser.parse_args()
    source_bytes = args.source_record.read_bytes()
    provenance = json.loads(source_bytes)
    live = args.capture == "-"
    if args.max_input_age_ms <= 0:
        parser.error("max input age must be positive")
    if live:
        if provenance.get("source_kind") != "live_telemetry" or not args.cycles or args.cycles < 1:
            parser.error("live stdin requires a live_telemetry source record and positive --cycles")
        count = args.cycles
    else:
        raw = Path(args.capture).read_bytes()
        if (provenance.get("source_kind") not in ("simulation", "physical_recording", "synthetic_fixture")
                or provenance.get("capture_sha256") != hashlib.sha256(raw).hexdigest()):
            parser.error("source type or capture SHA-256 mismatch")
        records = observations(raw)
        count = len(records) if args.cycles is None else args.cycles
        if not 1 <= count <= len(records):
            parser.error("cycle count outside recorded episode")
        snapshot = paced_states(records)
    if live:
        snapshot = LiveStates()
    ctx = multiprocessing.get_context("spawn")
    channel, child = ctx.Pipe()
    process = ctx.Process(target=worker, args=(child, args.method, args.assets))
    process.start()
    child.close()
    try:
        startup = channel.recv()
        if not startup.get("ready"):
            raise RuntimeError(str(startup))
        report = run(channel, count, snapshot, args.budget_ms*1_000_000,
                     args.max_input_age_ms*1_000_000)
        report.update(mode="live_input_dry_output" if live else "paced_recording_dry_output",
                      source=provenance, source_record_sha256=hashlib.sha256(source_bytes).hexdigest(),
                      planner_method=args.method, fixed_horizon=10 if args.method == "fixed" else None,
                      hostname=platform.node(), system=platform.platform(), pid=os.getpid(),
                      planner_pid=startup["pid"], monotonic_clock=time.get_clock_info("monotonic").implementation,
                      frozen_asset_sha256=ASSET_HASHES, output_boundary="in_memory_wheel_reference",
                      driver_published_count=0, physical_outcome=None)
        print(json.dumps(report, allow_nan=False))
        return 0 if any(r["status"] == "installed" for r in report["requests"]) else 1
    finally:
        if process.is_alive():
            try:
                channel.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        channel.close()
        process.join(1.0)
        if process.is_alive():
            process.terminate()
            process.join()


if __name__ == "__main__":
    raise SystemExit(main())
