"""Audit six paced Scout runs named scout-{full,paces,fixed}-{50,100}.json.

Run with one argument, the directory of raw files. Write a JSON report to
stdout. Exit 1 for malformed evidence or a same-input numerical mismatch.
Real scheduling misses and planner failures are counted even in valid logs.
All time distributions use individual requests and linear quantiles.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys


METHODS = ("full", "paces", "fixed")
BUDGETS = (50, 100)
CAPTURE_SHA256 = "6c3ce93b467381264920b3d6b7713239927ae62970ef118ca88d88587ff7be3e"
CYCLES = 40
TICK_NS = 2_000_000
STAGE_NS = 100_000_000
RELEASE_NS = 200_000_000
SUBMITTED = {"installed", "late_discard", "stale_discard", "planner_error", "unfinished"}
SKIPPED = {"busy", "missed_release", "no_input", "stale_input", "missed_deadline_before_dispatch"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def timing(samples):
    values = sorted(samples)

    def quantile(p):
        i = (len(values) - 1) * p
        lo, hi = math.floor(i), math.ceil(i)
        return (values[lo] + (i - lo) * (values[hi] - values[lo])) / 1e6

    return {"n": len(values), "p50_ms": quantile(.50) if values else None,
            "p95_ms": quantile(.95) if values else None}


def audit_run(data, method, budget):
    origin = data["t_origin_ns"]
    rows = data["requests"]
    require(data["planner_method"] == method and data["deadline_budget_ns"] == budget * 1_000_000,
            "filename disagrees with method or deadline")
    require(data["mode"] == "paced_recording_dry_output" and data["source"]["source_kind"] == "simulation"
            and data["source"]["capture_sha256"] == CAPTURE_SHA256, "unexpected capture or mode")
    require(data["output_boundary"] == "in_memory_wheel_reference" and data["driver_published_count"] == 0
            and data["physical_outcome"] is None, "unexpected output boundary")
    require((data["tick_period_ns"], data["queue_stage_ns"], data["release_period_ns"])
            == (TICK_NS, STAGE_NS, RELEASE_NS), "unexpected clock periods")
    require(data["fixed_horizon"] == (10 if method == "fixed" else None), "unexpected fixed horizon")
    scheduled_ticks = CYCLES * RELEASE_NS // TICK_NS
    require(len(rows) == CYCLES and data["scheduled_ticks"] == scheduled_ticks, "incomplete schedule")
    installed = {}
    status = Counter()
    first_request = None
    delays = defaultdict(list)
    capture = hashlib.sha256()
    captured_rows = 0

    def measure(name, cycle, elapsed):
        require(elapsed >= 0, f"cycle {cycle}: negative {name}")
        delays[name].append((cycle, elapsed))

    for cycle, row in enumerate(rows):
        when = origin + cycle * RELEASE_NS
        deadline = when + budget * 1_000_000
        require(row["cycle"] == cycle and row["t_scheduled_ns"] == when and row["deadline_ns"] == deadline,
                f"cycle {cycle}: schedule mismatch")
        outcome = row["status"]
        status[outcome] += 1
        require(outcome in SUBMITTED | SKIPPED, f"cycle {cycle}: unknown status {outcome}")
        state = row.get("input")
        if state is not None:
            require(state["seq"] == cycle and state["source_release_ns"] == cycle * RELEASE_NS
                    and len(state["observation"]) == 5 and all(map(finite, state["observation"])),
                    f"cycle {cycle}: wrong frozen input")
            source_row = dict(cycle=cycle, release_ns=state["source_release_ns"],
                              observation=state["observation"],
                              status="busy" if state["original_planner_busy"] else "on_time")
            capture.update((json.dumps(source_row, separators=(",", ":")) + "\n").encode())
            captured_rows += 1
        require(("installed_tick" in row) == (outcome == "installed")
                and ("t_install_ns" in row) == (outcome == "installed"),
                f"cycle {cycle}: contradictory installation record")
        if outcome in SKIPPED:
            require("t_release_ns" not in row and "result" not in row, f"cycle {cycle}: skipped with reply")
            continue
        require(state is not None and when <= row["t_scheduler_observed_ns"] <= row["t_release_ns"],
                f"cycle {cycle}: invalid dispatch")
        if first_request is None:
            first_request = cycle
        if outcome == "unfinished":
            require("result" not in row, f"cycle {cycle}: unfinished with reply")
            continue
        start, ready, observed = (row[k] for k in ("t_plan_start_ns", "t_plan_ready_ns", "t_reply_observed_ns"))
        require(row["t_release_ns"] <= start <= ready <= observed, f"cycle {cycle}: reply timestamps unordered")
        measure("scheduled_to_worker_reply_all", cycle, ready - when)
        measure("worker_service_all", cycle, ready - start)
        measure("dispatch_to_worker_reply_all", cycle, ready - row["t_release_ns"])
        measure("scheduled_to_observed_reply_all", cycle, observed - when)
        result = row["result"]
        if outcome == "planner_error":
            require("error" in result, f"cycle {cycle}: missing planner error")
            continue
        horizon, queue = result["T"], result["queue"]
        require(type(horizon) == int and horizon == len(queue) and horizon > 0 and finite(result["J"])
                and all(len(u) == 2 and all(finite(v) and abs(v) <= .75 + 1e-8 for v in u) for u in queue)
                and result["requested_x0"] and all(map(finite, result["requested_x0"]))
                and "error" not in result and (method != "fixed" or horizon == 10),
                f"cycle {cycle}: invalid returned plan")
        measure("scheduled_to_valid_worker_reply", cycle, ready - when)
        if outcome == "installed":
            tick = row["installed_tick"]
            require(type(tick) == int and 0 <= tick < scheduled_ticks and tick not in installed
                    and observed <= row["t_install_ns"] <= deadline, f"cycle {cycle}: invalid installation")
            installed[tick] = row
            measure("scheduled_to_install", cycle, row["t_install_ns"] - when)

    if captured_rows == CYCLES:
        require(capture.hexdigest() == CAPTURE_SHA256, "recorded observations differ from frozen input")
    uses = data["command_uses"]
    active = None
    first_use = {}
    seen = set()
    consumer_sources = Counter()
    prev_tick = -1
    prev_used = origin
    first_state = rows[0].get("input")
    for use in uses:
        tick, now, used = (use[k] for k in ("tick", "t_tick_ns", "t_consume_ns"))
        require(type(tick) == int and prev_tick < tick < scheduled_ticks and prev_used <= now <= used
                and (now - origin) // TICK_NS == tick, f"tick {tick}: invalid sequence or timestamp")
        prev_tick, prev_used = tick, used
        seen.add(tick)
        active = installed.get(tick, active)
        cycle = active["cycle"] if active else None
        stage = (used - (active["t_scheduled_ns"] if active else origin)) // STAGE_NS
        require(use["queue_cycle"] == cycle and use["stage"] == stage, f"tick {tick}: wrong queue or stage")
        if active is not None:
            require(used >= active["t_install_ns"], f"tick {tick}: command used before installation")
            queue = active["result"]["queue"]
            if stage < len(queue):
                source, command = "plan", queue[stage]
                if cycle not in first_use:
                    first_use[cycle] = tick
                    measure("scheduled_to_first_plan_use", cycle, used - active["t_scheduled_ns"])
            else:
                source, command = "exhausted_zero", [0., 0.]
        elif first_state is not None and stage < 2:
            source, command = "initial_measured_wheel_hold", first_state["observation"][3:5]
        else:
            source, command = "startup_zero", [0., 0.]
        require(use["source"] == source and use["wheel_reference_mps"] == command,
                f"tick {tick}: command differs from {source}")
        consumer_sources[source] += 1
    require(set(installed) <= seen, "installation on missing tick")
    gaps = set()
    for item in data["tick_overruns"]:
        first, n = item["first_tick"], item["count"]
        require(type(first) == type(n) == int and n > 0 and 0 <= first < first + n <= scheduled_ticks,
                "out-of-range missed tick interval")
        block = range(first, first + n)
        require(gaps.isdisjoint(block), "overlapping missed tick intervals")
        gaps.update(block)
    require(seen.isdisjoint(gaps) and len(seen) + len(gaps) == scheduled_ticks
            and data["executed_ticks"] == len(seen) and data["missed_ticks"] == len(gaps),
            "tick counters or omitted-tick ranges disagree")
    timing_names = ("scheduled_to_worker_reply_all", "worker_service_all", "dispatch_to_worker_reply_all",
                    "scheduled_to_observed_reply_all", "scheduled_to_valid_worker_reply",
                    "scheduled_to_install", "scheduled_to_first_plan_use")
    timing_groups = {}
    for name in timing_names:
        samples = delays[name]
        timing_groups[name] = {
            "all": timing(v for _, v in samples),
            "first_submitted": timing(v for c, v in samples if c == first_request),
            "subsequent_submitted": timing(v for c, v in samples if c != first_request),
        }
    return dict(host=data["hostname"], source_sha256=data["source"]["capture_sha256"],
                recorded_input_rows=captured_rows, complete_input_digest_checked=captured_rows == CYCLES,
                scheduled=CYCLES, submitted=sum(status[k] for k in SUBMITTED), statuses=dict(status),
                uninstalled_cycles={str(r["cycle"]): r["status"] for r in rows if r["status"] != "installed"},
                planner_errors={str(r["cycle"]): r["result"]["error"] for r in rows
                                if r["status"] == "planner_error"},
                scheduled_ticks=scheduled_ticks, executed_ticks=len(seen), missed_ticks=len(gaps),
                command_sources=dict(consumer_sources), installed_without_use=status["installed"]-len(first_use),
                first_2ms_tick_hits=sum(t == c * (RELEASE_NS // TICK_NS) + 1 for c, t in first_use.items()),
                first_tick_denominator_scheduled_releases=CYCLES, timing=timing_groups)


def compare(full, paces):
    for key in ("source_record_sha256", "frozen_asset_sha256", "hostname", "system"):
        require(full[key] == paces[key], f"cannot pair runs with different {key}")
    counts = Counter()
    other = []
    for a, b in zip(full["requests"], paces["requests"], strict=True):
        x, y = a.get("result", {}), b.get("result", {})
        if not x or not y or "error" in x or "error" in y:
            outcome = "missing_valid_return"
        elif (a["input"]["observation"], x["requested_x0"], x["guidance_phase"]) != (
                b["input"]["observation"], y["requested_x0"], y["guidance_phase"]):
            outcome = "different_input_or_guidance"
        else:
            checks = {k: x[k] == y[k] for k in ("T", "J", "queue")}
            outcome = "exact_match" if all(checks.values()) else "numerical_mismatch"
        counts[outcome] += 1
        if outcome != "exact_match":
            item = dict(cycle=a["cycle"], outcome=outcome, full_status=a["status"], paces_status=b["status"])
            if outcome == "numerical_mismatch":
                item["exact"] = checks
            other.append(item)
    return dict(scheduled=CYCLES, comparable=counts["exact_match"] + counts["numerical_mismatch"],
                counts=dict(counts), exceptions=other)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    args = parser.parse_args()
    runs, pairs, issues = {}, {}, {}
    for budget in BUDGETS:
        valid = {}
        for method in METHODS:
            name = f"scout-{method}-{budget}.json"
            try:
                raw = (args.raw_dir / name).read_bytes()
                data = json.loads(raw)
                summary = audit_run(data, method, budget)
                summary["raw_sha256"] = hashlib.sha256(raw).hexdigest()
                runs[name] = summary
                valid[method] = data
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                issues[name] = str(exc)
        if {"full", "paces"} <= valid.keys():
            try:
                comparison = compare(valid["full"], valid["paces"])
                pairs[str(budget)] = comparison
                if not comparison["comparable"] or comparison["counts"].get("numerical_mismatch"):
                    issues[f"pair-{budget}"] = "no comparable returns or unequal canonical plans"
            except (ValueError, KeyError, TypeError) as exc:
                issues[f"pair-{budget}"] = str(exc)
    print(json.dumps(dict(runs=runs, full_vs_paces=pairs, integrity_errors=issues),
                     indent=2, allow_nan=False))
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
