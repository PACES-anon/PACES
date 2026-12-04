"""Summarize the paired PiPER telemetry campaign and revisit the three prior missed slots."""
import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.piper_gate import delayed as paired
from experiments.piper_transfer import delayed as loop
from experiments.piper_transfer.run import digest, save_json
from . import confirm


PHASES = ("moving", "hold", "all")
# Locked before the new campaign from the published six-round interleaved run.
# Each tuple gives the 50 ms gated episode round, busy tick and owning request tick.
HISTORICAL_SLOTS = ((3,3560,3550), (3,3570,3550), (4,3650,3640))


def contrast(before, after, phase):
    old = before["phases"][phase]["latency_ms"]["p95"]
    new = after["phases"][phase]["latency_ms"]["p95"]
    original_rounds = {r["round"]:r[phase]["latency_ms"]["p95"] for r in before["round_phases"]}
    differences = [r[phase]["latency_ms"]["p95"]-original_rounds[r["round"]] for r in after["round_phases"]]
    return dict(before_ms=old, after_ms=new, pooled_change_percent=100*(new/old-1),
                rounds_faster=sum(d<0 for d in differences), rounds=len(differences),
                paired_round_delta_ms=differences)


def selected_slots(folder, entries):
    logs = {e["round"]:loop.load_log(folder/e["directory"]) for e in entries}
    result = []
    for old_round, tick, owner_tick in HISTORICAL_SLOTS:
        observed = Counter()
        for records in logs.values():
            record = records[tick//loop.STRIDE]
            if record["tick"] != tick:
                raise ValueError("Unexpected observation schedule")
            observed[record["status"]] += 1
        record = logs[old_round][tick//loop.STRIDE]
        owner = logs[old_round][owner_tick//loop.STRIDE]
        result.append(dict(historical_round=old_round, release_s=tick*loop.PHYSICS_DT,
                           same_round_status=record["status"], same_round_latency_ns=record.get("latency_ns"),
                           same_round_preceding_request_tick=owner_tick, preceding_request_status=owner["status"],
                           preceding_request_latency_ns=owner.get("latency_ns"), all_rounds_by_status=dict(observed)))
    return result


def compact(group):
    return dict(episodes=group["episodes"], successes=group["successes"], violation_ticks=group["violation_ticks"],
                any_violation_ticks=group["any_violation_ticks"], max_hold=group["slowest_hold"],
                confirmed_settle_s_median=group["confirmed_settle_s_median"],
                final_goal_error_m_median=group["final_goal_error_m_median"], execution_cost_median=group["execution_cost_median"],
                phases={ph:dict(p95_ms=g["latency_ms"]["p95"], scheduled=g["scheduled"], launched=g["launched"],
                                installed=g["statuses"]["installed"], busy=g["statuses"]["busy"],
                                over_budget=g["statuses"]["over_budget"], statuses=g["statuses"],
                                candidates=g["candidates"], early_stops=g["early_stops"])
                        for ph,g in group["phases"].items()})


def outcomes(folder, verification=None):
    loop.check_hashes(folder)
    protocol = json.loads((folder/"protocol.json").read_text())
    if protocol["blocks"] != confirm.campaign(protocol["rounds"]):
        raise ValueError("Unexpected layout crossover schedule")
    groups = {}
    historical = {b:{} for b in loop.BUDGETS_MS}
    for storage in confirm.STORAGE:
        path = folder/storage
        loop.check_hashes(path)
        entries = confirm.schedule(storage, protocol["rounds"])
        if entries != json.loads((path/"protocol.json").read_text())["schedule"]:
            raise ValueError("Unexpected per-layout schedule")
        for e in entries:
            loop.check_hashes(path/e["directory"])
        rebuilt = confirm.summarize(path, entries)
        loop.compare_summary(json.loads((path/"summary.json").read_text()), rebuilt, storage)
        for g in rebuilt:
            groups[storage,g["budget_ms"],g["method"]] = g
        # The three incidents occurred at 50 ms. Also look up those same ticks at 100 ms.
        for budget in loop.BUDGETS_MS:
            selected = [e for e in entries if e["method"] == "gated" and e["budget_ms"] == budget]
            historical[budget][storage] = selected_slots(path, selected)
    conditions = [dict(storage=s,budget_ms=b,method=m,**compact(g)) for (s,b,m),g in groups.items()]
    layouts = []
    gated = []
    for b in loop.BUDGETS_MS:
        for method in paired.METHODS:
            layouts.append(dict(budget_ms=b, method=method, phases={ph:contrast(
                groups["legacy",b,method],groups["array",b,method],ph) for ph in PHASES}))
        for s in confirm.STORAGE:
            gated.append(dict(budget_ms=b,storage=s,phases={ph:contrast(
                groups[s,b,"paces"],groups[s,b,"gated"],ph) for ph in PHASES}))
    totals = dict(episodes=sum(x["episodes"] for x in conditions), successes=sum(x["successes"] for x in conditions),
                  any_violation_ticks=sum(x["any_violation_ticks"] for x in conditions),
                  installed=sum(x["phases"]["all"]["installed"] for x in conditions),
                  scheduled=sum(x["phases"]["all"]["scheduled"] for x in conditions),
                  busy=sum(x["phases"]["all"]["busy"] for x in conditions),
                  over_budget=sum(x["phases"]["all"]["over_budget"] for x in conditions))
    report = dict(manifest_sha256=digest(folder/"sha256.json"), rounds=protocol["rounds"], totals=totals,
                  conditions=conditions, original_to_gated=gated, legacy_to_array=layouts,
                  historical_50ms_gated_slots=historical[50], same_slots_at_100ms=historical[100])
    if verification:
        verified = json.loads(verification.read_text())
        if verified["manifest_sha256"] != report["manifest_sha256"]:
            raise ValueError("Verification report targets another measurement archive")
        report["verified_decisions"] = {s:verified["layouts"][s]["gated_audit"] for s in confirm.STORAGE}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = outcomes(args.data, args.verification)
    if args.out:
        save_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
