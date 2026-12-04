"""Replay the actual PACES board requests through the frozen Full worker after an episode.

Provide each trace.json.gz together with its sibling setup.json. Run from the
project's activated native board runtime with its repository on PYTHONPATH.
No control is published and replay timings are outside the live episode.
"""

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path


def inputs(trace):
    """Recover the state, prior plan and stage shift actually submitted on each release."""
    import numpy as np
    from experiments.fixed_nmpc import backend, design

    ticks = {row["tick"]: row["state"] for row in trace["ticks"]}
    history = last_tick = None
    last_submitted = max((p["id"] for p in trace["plans"] if "history" in p), default=None)
    for index, plan in enumerate(trace["plans"]):
        tick, status = plan["tick"], plan["status"]
        if index != plan["id"] or tick != index * design.PERIOD:
            raise ValueError("Invalid release order")
        if "history" not in plan:
            if status not in {"busy", "missed_release"} or "record" in plan:
                raise ValueError("Missing submitted request or unexpected return")
            yield plan, None
            continue
        elapsed = 0 if last_tick is None else (tick - last_tick) // design.SLOT
        if (plan["state"] != ticks.get(tick) or plan["history"] != history
                or elapsed != plan["elapsed_stages"]):
            raise ValueError(f"Inconsistent online request at release {index}")
        state = plan.get("planner_state", plan["state"])
        if np.shape(state) != (12,) or not np.isfinite(state).all():
            raise ValueError(f"Invalid planner input at release {index}")
        yield plan, dict(state=state, previous_controls=history, elapsed_stages=elapsed)
        last_tick = tick
        record = plan.get("record")
        if record is None:
            if status != "pending" or index != last_submitted or "execution_error" not in trace:
                raise ValueError("Unexplained missing return")
        elif status == "invalid" or "error" in record:
            history = None
        else:
            history = np.clip(record["raw_controls"], -backend.MID, backend.MID).tolist()


def compare_release(plan, source, full, config):
    from experiments.algorithm_latency.engineering.costate_development import check_queue
    from experiments.onboard_hover_replay import replay

    paces = plan.get("record")
    result = {"full_error": full.get("error"), "paces_error": paces.get("error") if paces else None}
    if paces is None:
        return result | {"outcome": "no_online_return"}
    full_has_queue = "error" not in full and "queue" in full
    paces_has_queue = "error" not in paces and "queue" in paces
    if not (full_has_queue and paces_has_queue):
        outcome = ("both_without_queue" if not full_has_queue and not paces_has_queue
                   else "queue_availability_differs")
        return result | {"outcome": outcome, "full_has_queue": full_has_queue,
                         "paces_has_queue": paces_has_queue}
    # A live driver can defer its second, independent Python check to this
    # process. Disclose when it was run and retain any original adverse verdict.
    reread = dict(paces)
    had_online_check = paces.get("independent_queue_check")
    if had_online_check is None:
        try:
            check_queue(source["state"], reread, "paces")
            reread["independent_queue_check"] = True
        except (KeyError, ValueError, ArithmeticError, AssertionError) as exc:
            reread.update(independent_queue_check=False, independent_queue_error=str(exc))
    pair = replay.inspect_pair({"full": full, "paces": reread},
                               source | {"source_plan": paces}, config)
    differences = pair["cross_host"]["full"]["fields"]
    return result | {"outcome": "paired_queues", "bitwise": pair["comparison"]["bitwise"],
                     "passed": pair["passed"], "checks": pair["checks"],
                     "comparison": pair["comparison"], "detail": pair["detail"],
                     "cold_schedule": pair["cold_schedule"],
                     "full_horizon": full["T"], "paces_horizon": paces["T"],
                     "full_objective": full["J"], "paces_objective": paces["J"],
                     "queue_difference": differences["queue"], "objective_difference": differences["J"],
                     "paces_online_independent_check": had_online_check}


def audit_trace_file(path, worker, config, stream):
    from experiments.algorithm_latency.engineering.causal_timing import runtime_identity
    from experiments.onboard_hover_replay import replay

    setup = replay.read(path.with_name("setup.json"))
    expected = worker.metadata
    if (setup["declared_mode"] != "paces" or expected["declared_mode"] != "full"
            or setup["closed_loop_config"] != config or expected["closed_loop_config"] != config
            or setup["declared_factory"] != expected["declared_factory"]
            or setup["actual_options"] != expected["actual_options"]
            or runtime_identity(setup["runtime"]) != runtime_identity(expected["runtime"])):
        raise ValueError("Online and replay worker runtime/configuration differ")
    trace_hash = replay.digest(path)
    with gzip.open(path, "rt") as infile:
        trace = json.load(infile)
    counts, dispositions = Counter(), Counter()
    for plan, source in inputs(trace):
        dispositions[plan["status"]] += 1
        row = dict(trace_sha256=trace_hash, release=plan["id"], disposition=plan["status"])
        if source is None:
            check = {"outcome": "not_submitted"}
        else:
            full = worker.request(source)["record"]
            row.update(input_sha256=replay.value_hash(source), input=source, full=full)
            check = compare_release(plan, source, full, config)
        row["audit"] = check
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        counts[check["outcome"]] += 1
        if check["outcome"] == "paired_queues":
            counts["bitwise_matches"] += int(check["bitwise"])
            counts["strict_passes"] += int(check["passed"])
    return dict(trace=str(path), trace_sha256=trace_hash, releases=sum(dispositions.values()),
                dispositions=dict(dispositions), counts=dict(counts),
                all_paired_checks_passed=bool(counts["paired_queues"] > 0 and
                    counts["strict_passes"] == counts["paired_queues"] and not counts["queue_availability_differs"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="online PACES trace.json.gz; one per episode")
    parser.add_argument("--runtime", type=Path, required=True, help="registered ARM64 runtime directory")
    parser.add_argument("--out", type=Path, required=True, help="fresh result directory")
    parser.add_argument("--cpu", type=int, default=4, help="CPU for the offline Full worker")
    args = parser.parse_args()
    from experiments.onboard_hover_replay import replay, runtime

    paths = [p.resolve(strict=True) for p in args.traces]
    if len({replay.digest(p) for p in paths}) != len(paths):
        parser.error("Duplicate trace")
    specs = args.runtime / "worker_runtimes.json"
    provenance = runtime.runtime_provenance(specs)
    _, registration, _ = replay.archive()
    config = registration["provenance"]["config"]
    args.out.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, {args.cpu})
    worker = replay.Worker(provenance["specification"]["current"], "full", config,
                           args.out / "generated", args.runtime / "hop", specs)
    try:
        replay.write(args.out / "setup.json", worker.metadata)
        with gzip.open(args.out / "outputs.jsonl.gz", "xt") as stream:
            rows = [audit_trace_file(path, worker, config, stream) for path in paths]
    finally:
        replay.write(args.out / "close.json", worker.close())
    passed = all(row["all_paired_checks_passed"] for row in rows)
    summary = {"scope": "offline Full against saved PACES requests from live board software-plant episodes",
               "episodes": rows, "raw_outputs_sha256": replay.digest(args.out / "outputs.jsonl.gz"),
               "script_sha256": replay.digest(Path(__file__)), "all_paired_checks_passed": passed}
    replay.write(args.out / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
