"""Explain coverage loss and busy releases from the archived observations and queue timestamps."""
import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.piper_motion_tail.closed_loop import METHODS
from experiments.piper_no_gain.closed_loop import HORIZON_COUNT, MOVE_TICKS
from experiments.piper_screening.frozen import fingerprint
from experiments.piper_transfer import delayed as loop
from experiments.piper_transfer.run import digest, save_json


def decision(row):
    return fingerprint(row["horizon"],row["objective"],row["commands"])


def event(row):
    result = {k:row[k] for k in ("tick","status","ready_tick","latency_ns","input_sha256","horizon",
                                 "objective","candidate_solves","certificate_ns","stop_before") if k in row}
    if row["status"] != "busy":
        result["decision_sha256"] = decision(row)
        result.update({k:v for k,v in row["screening"].items()
                       if k in ("gate_open","gate_ns","dual_proposals","proposal_skips")})
        # Include any optional request-level provenance actually present in the archived record.
        result["system_measurements"] = {k:v for k,v in row.items() if k.startswith(
            ("cpu_", "thread_cpu", "gc_", "scheduler_", "context_switch", "page_fault", "throttl"))}
    return result


def busy_interval(method, tick, records):
    rows = records[method]
    owners = [r for t,r in rows.items() if t < tick and r["status"] != "busy"
              and t*loop.TICK_NS + r["latency_ns"] > tick*loop.TICK_NS]
    if len(owners) != 1:
        raise ValueError("Busy release has no unique request in service")
    owner = owners[0]
    same_slot = {m:event(records[m][owner["tick"]]) for m in METHODS}
    row = [r for t,r in rows.items() if t < tick and r["status"]=="installed" and r["ready_tick"] <= tick]
    active = max(row,key=lambda r:r["ready_tick"]) if row else None
    index = (tick-active["tick"]) // loop.STRIDE if active else 0
    command = {"source":"bias"} if active is None or index >= active["horizon"] else dict(
        source="queue", installed_release_tick=active["tick"], ready_tick=active["ready_tick"], row=index)
    return dict(method=method, busy_tick=tick, owner_release_tick=owner["tick"], at_owner_slot=same_slot,
                all_owner_inputs_match=(len({r.get("input_sha256") for r in same_slot.values()})==1),
                all_owner_decisions_match=(len({r.get("decision_sha256") for r in same_slot.values()})==1),
                at_busy_slot={m:event(records[m][tick]) for m in METHODS}, executed_at_busy_tick=command,
                ownership_overrun_ns=owner["tick"]*loop.TICK_NS+owner["latency_ns"]-tick*loop.TICK_NS)


def diagnose_round(records,labels):
    first_difference = first_no_gain = first_disparate_install = last_install_before_difference = None
    same_inputs = matched_no_gain = shared_decisions = 0
    changed_decisions = []
    incidents = []
    for tick in range(0,loop.TICKS,loop.STRIDE):
        at = {m:records[m][tick] for m in METHODS}
        for m,r in at.items():
            if r["status"] == "busy":
                incidents.append(busy_interval(m,tick,records))
        if tick >= MOVE_TICKS:
            continue
        new = at["optimized"]
        new_no_gain = new["status"] != "busy" and labels[new["input_sha256"]] == HORIZON_COUNT
        if new_no_gain and first_no_gain is None:
            first_no_gain = tick
        if any(r["status"] == "busy" for r in at.values()):
            continue
        if len({r["input_sha256"] for r in at.values()}) != 1:
            if first_difference is None:
                first_difference = tick
            continue
        same_inputs += 1
        matched_no_gain += int(new_no_gain)
        identities = {decision(r) for r in at.values()}
        if len(identities) != 1:
            changed_decisions.append(tick)
            continue
        shared_decisions += 1
        ready = {m:r["ready_tick"] for m,r in at.items()}
        if all(r["status"]=="installed" for r in at.values()) and len(set(ready.values())) > 1:
            observation = dict(release_tick=tick, ready_ticks=ready)
            if first_disparate_install is None:
                first_disparate_install = observation
            if first_difference is None:
                last_install_before_difference = observation
    return dict(matched_motion=same_inputs, matched_unproductive=matched_no_gain,
                same_input_bitwise_decisions=shared_decisions,
                same_input_decision_mismatch_ticks=changed_decisions,
                first_different_observation_tick=first_difference,
                first_optimized_unproductive_tick=first_no_gain,
                first_different_install_on_shared_decision=first_disparate_install,
                last_different_install_before_observation_diverged=last_install_before_difference),incidents


def report(folder):
    loop.check_hashes(folder)
    design = json.loads((folder/"protocol.json").read_text())
    groups = json.loads((folder/"subgroups.json").read_text())
    labels = groups["original_ungated_solves_by_input_sha256"] if "original_ungated_solves_by_input_sha256" in groups else groups["original_ungated_solves_by_closed_loop_hash"]
    rounds, incidents = {}, []
    for entry in design["schedule"]:
        rounds.setdefault((entry["budget_ms"],entry["round"]),{})[entry["method"]] = folder/entry["directory"]
    details,results = {},{}
    for (budget,idx),paths in sorted(rounds.items()):
        records = {}
        for method,path in paths.items():
            loop.check_hashes(path)
            records[method] = {r["tick"]:r for r in loop.load_log(path)}
        run, misses = diagnose_round(records,labels)
        details.setdefault(budget,[]).append(dict(round=idx,**run))
        incidents.extend(dict(round=idx,budget_ms=budget,**miss) for miss in misses)
    for b in groups["budgets"]:
        budget = b["budget_ms"]
        runs = details[budget]
        group = b["live_no_gain"] if "live_no_gain" in b else b["three_way"]["groups"]["closed_loop_ungated_paces_solved_grid"]
        if [r["matched_unproductive"] for r in runs] != group["matched_per_round"]:
            raise ValueError("Rebuilt per-round coverage does not match the published subgroup")
        counts = Counter()
        for r in runs:
            difference = r["first_different_observation_tick"]
            last = r["last_different_install_before_observation_diverged"]
            earlier = difference is not None and last is not None and max(last["ready_ticks"].values()) <= difference
            zero = r["matched_unproductive"] == 0
            counts["rounds"] += 1
            counts["zero_match_rounds"] += zero
            counts["rounds_with_different_inputs"] += difference is not None
            counts["rounds_with_same_plan_different_install_before_first_different_input"] += earlier
            counts["zero_match_rounds_with_same_plan_different_install_before_first_different_input"] += zero and earlier
            counts["zero_match_rounds_diverged_at_or_before_first_optimized_no_gain"] += (
                zero and difference is not None and r["first_optimized_unproductive_tick"] is not None
                and difference <= r["first_optimized_unproductive_tick"])
            counts["same_motion_observations"] += r["matched_motion"]
            counts["same_motion_observation_decision_mismatches"] += len(r["same_input_decision_mismatch_ticks"])
        results[budget] = dict(**counts,per_round=runs)
    return dict(source_manifest_sha256=digest(folder/"sha256.json"),audit_source_sha256=digest(Path(__file__)),
                control_tick_ns=loop.TICK_NS, release_stride_ticks=loop.STRIDE, budgets=results,
                busy_incidents=incidents, clock_interpretation="The timer measures wall-clock service. "
                "A matching plan with different installation ticks is an observed ordering, "
                "not a measurement of the cause of a latency spike.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    save_json(args.out, report(args.data))
