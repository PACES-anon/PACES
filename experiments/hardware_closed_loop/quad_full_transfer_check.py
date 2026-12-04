"""Check transferred Full replay records against the original PACES board traces on Mac."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def binary64(value):
    require(type(value) in (int, float) and math.isfinite(value), "invalid finite numeric output")
    return struct.pack("<d", value)


def solution(record):
    horizon = record["T"]
    require(type(horizon) is int and horizon > 0, "invalid horizon")
    queue = record["queue"]
    require(isinstance(queue, list) and len(queue) == horizon, "incomplete motor horizon")
    require(all(isinstance(slot, list) and len(slot) == 4 for slot in queue), "invalid motor queue shape")
    motors = b"".join(binary64(m) for slot in queue for m in slot)
    return horizon, binary64(record["J"]), motors


def check_episode(path, trace_hash, rows, saved, registered=None):
    with gzip.open(path, "rt") as stream:
        trace = json.load(stream)
    plans = trace["plans"]
    require(len(plans) == saved["releases"], f"release census differs for {path}")
    if registered is not None:
        design, starts, reg_sha, chronology = registered
        episode_id = path.parent.name
        expected = design[episode_id]
        require(all(trace.get(k) == v for k, v in expected.items())
                and trace["registration_sha256"] == reg_sha
                and canonical(trace["initial_state"]) == canonical(starts[expected["start_id"]]["state"]),
                f"{episode_id}: trace header or initial condition differs from registration")
        protocol = json.loads(path.with_name("protocol.json").read_text())
        completed = json.loads(path.with_name("completion.json").read_text())
        require(all(protocol.get(k) == completed.get(k) == v for k, v in expected.items())
                and protocol["registration_sha256"] == completed["registration_sha256"] == reg_sha
                and canonical(protocol["initial_state"]) == canonical(trace["initial_state"])
                and completed["trace_sha256"] == trace_hash
                and completed["session"] == trace["session"] == protocol["session"],
                f"{episode_id}: collector checkpoint differs")
        began, ended = protocol["begin_monotonic_ns"], trace["episode_return_monotonic_ns"]
        require(began <= trace["target_ns"] <= ended <= completed["checkpoint_monotonic_ns"],
                f"{episode_id}: episode monotonic interval differs")
        chronology[expected["order"]] = (trace["session"], began, ended)
    ticks = {t["tick"]: t["state"] for t in trace["ticks"]}
    require(len(ticks) == len(trace["ticks"]), "duplicate trace tick")
    status_counts, counts = Counter(), Counter()
    independent_matches = 0
    mismatches, unavailable = [], []
    for i, plan in enumerate(plans):
        name = f"{path.parent.name} release {i}"
        row = next(rows, None)
        require(isinstance(row, dict), f"{name}: missing Full replay row")
        require(row["trace_sha256"] == trace_hash and row["release"] == plan["id"] == i,
                f"{name}: input/output release identity differs")
        status = plan["status"]
        require(row["disposition"] == status, f"{name}: disposition differs")
        status_counts[status] += 1
        check = row["audit"]
        full = row.get("full")
        paces = plan.get("record")
        if "history" not in plan:
            require(status in ("busy", "missed_release") and full is None and paces is None
                    and "input" not in row and "input_sha256" not in row, f"{name}: unexpected submit")
            outcome = "not_submitted"
        else:
            require(plan["state"] == ticks.get(plan["tick"]), f"{name}: recorded measurement differs")
            submitted = dict(state=plan.get("planner_state", plan["state"]),
                             previous_controls=plan["history"], elapsed_stages=plan["elapsed_stages"])
            original = canonical(submitted)
            require(canonical(row["input"]) == original and
                    hashlib.sha256(original).hexdigest() == row["input_sha256"], f"{name}: input differs")
            require(isinstance(full, dict), f"{name}: no offline Full record")
            require(check["full_error"] == full.get("error")
                    and check["paces_error"] == (paces.get("error") if paces else None),
                    f"{name}: error classification differs")
            has_full = "error" not in full and "queue" in full
            if paces is None:
                require(status == "pending", f"{name}: unexpected missing online record")
                outcome = "no_online_return"
            else:
                has_paces = "error" not in paces and "queue" in paces
                if not (has_paces and has_full):
                    require(check["paces_has_queue"] == has_paces and check["full_has_queue"] == has_full,
                            f"{name}: queue availability differs")
                    outcome = "queue_availability_differs" if has_paces != has_full else "both_without_queue"
                else:
                    outcome = "paired_queues"
                    pt, pj, pm = solution(paces)
                    ft, fj, fm = solution(full)
                    require((check["paces_horizon"], check["full_horizon"]) == (pt, ft)
                            and (binary64(check["paces_objective"]), binary64(check["full_objective"])) == (pj, fj),
                            f"{name}: stored horizon/objective differs from raw output")
                    if plan.get("queue_sha256_le_f64"):
                        require(hashlib.sha256(pm).hexdigest() == plan["queue_sha256_le_f64"],
                                f"{name}: archived online queue SHA differs")
                    decisions = {"T": pt == ft, "J": pj == fj, "queue": pt == ft and pm == fm}
                    comparisons = check["comparison"]
                    require(comparisons["scalar"]["T"] == decisions["T"]
                            and comparisons["fields"]["J"] == decisions["J"]
                            and comparisons["fields"]["queue"] == decisions["queue"],
                            f"{name}: reported bitwise verdict differs")
                    # Board comparison covers several fields beyond the three independently tested here.
                    require(check["bitwise"] == comparisons["bitwise"]
                            and check["bitwise"] == all(all(comparisons[key].values())
                                                       for key in ("fields", "scalar", "additional"))
                            and check["passed"] == all(check["checks"].values()),
                            f"{name}: internally inconsistent registered verdict")
                    if all(decisions.values()):
                        independent_matches += 1
                    else:
                        mismatches.append({"release": i, "bitwise": decisions})
                    counts["bitwise_matches"] += int(check["bitwise"])
                    counts["strict_passes"] += int(check["passed"])
        require(outcome == check["outcome"], f"{name}: incorrect outcome classification")
        counts[outcome] += 1
        if outcome != "paired_queues":
            unavailable.append(dict(release=i, status=status, outcome=outcome,
                                    paces_error=check.get("paces_error"), full_error=check.get("full_error")))
    require(dict(status_counts) == saved["dispositions"] and dict(counts) == saved["counts"],
            f"{path}: board summary census differs")
    registered_pass = bool(counts["paired_queues"] and counts["paired_queues"] == counts["strict_passes"]
                           and not counts["queue_availability_differs"])
    require(saved["all_paired_checks_passed"] == registered_pass, f"{path}: summary verdict differs")
    return dict(trace=str(path), trace_sha256=trace_hash, releases=len(plans), dispositions=dict(status_counts),
                counts=dict(counts), independent_horizon_objective_complete_queue_matches=independent_matches,
                raw_disagreements=mismatches, unpaired=unavailable, registered_strict_checks_passed=registered_pass)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True, help="board audit directory containing summary.json and outputs.jsonl.gz")
    p.add_argument("traces", metavar="TRACE", type=Path, nargs="+", help="original online trace.json.gz for every audited episode")
    p.add_argument("--out", type=Path, help="also save the JSON report to this new path")
    p.add_argument("--registration", type=Path, help="also verify the formal 96-episode registration and acquisition order")
    args = p.parse_args()
    summary = json.loads((args.audit/"summary.json").read_text())
    raw = args.audit/"outputs.jsonl.gz"
    raw_sha = sha_file(raw)
    require(raw_sha == summary["raw_outputs_sha256"], "Full replay shard checksum differs")
    traces = {sha_file(path): path for path in args.traces}
    saved = {e["trace_sha256"]: e for e in summary["episodes"]}
    require(len(traces) == len(args.traces) and len(saved) == len(summary["episodes"])
            and set(traces) == set(saved), "duplicate, missing or extra trace")
    registered = None
    if args.registration:
        design = json.loads(args.registration.read_text())
        planned = {e["episode_id"]: e for e in design["episodes"]}
        starts = {s["start_id"]: s for s in design["starts"]}
        require(len(planned) == len(design["episodes"]) == 96 and len(starts) == len(design["starts"]) == 24
                and [e["order"] for e in planned.values()] == list(range(len(planned)))
                and {path.parent.name for path in traces.values()} == set(planned),
                "registered online episode/start census or order differs")
        registered = (planned, starts, sha_file(args.registration), {})
    episodes = []
    with gzip.open(raw, "rt") as stream:
        rows = (json.loads(line) for line in stream)
        for sha, entry in saved.items():
            episodes.append(check_episode(traces[sha], sha, rows, entry, registered))
        require(next(rows, None) is None, "extra Full replay rows after last episode")
    if registered is not None:
        # Acquisition clocks are monotonic within a collector session. Across
        # sessions a reboot can reset the clock; the sealed order remains checked.
        chronology = registered[3]
        last_end, closed_sessions, active = 0, set(), None
        for i in range(len(episodes)):
            session, began, ended = chronology[i]
            if session != active:
                closed_sessions.add(active)
                require(session not in closed_sessions, "collector sessions interleave")
                active, last_end = session, 0
            require(last_end <= began, "online episodes differ from registered run order")
            last_end = ended
    all_registered = all(e["registered_strict_checks_passed"] for e in episodes)
    require(all_registered == summary["all_paired_checks_passed"], "overall board audit verdict differs")
    complete_agreement = all(e["counts"].get("paired_queues", 0) > 0 and not e["raw_disagreements"]
                             and not e["counts"].get("queue_availability_differs", 0) for e in episodes)
    report = {"records_and_counts_verified": True, "raw_outputs_sha256": raw_sha,
              "independently_compared": ["selected horizon", "objective binary64", "complete motor queue shape and binary64"],
              "all_paired_output_fields_match": complete_agreement,
              "board_reported_all_registered_checks_passed": all_registered, "episodes": episodes}
    result = json.dumps(report, allow_nan=False, indent=2)
    if args.out:
        with args.out.open("x") as stream:
            stream.write(result + "\n")
    print(result)
    if not complete_agreement or not all_registered:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
