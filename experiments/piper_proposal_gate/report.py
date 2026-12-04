"""Assemble the three preregistered endpoints and closed-loop delivery checks."""
import argparse
import json
from pathlib import Path

from experiments.piper_no_gain.closed_loop import motion_log
from experiments.piper_transfer.run import digest, save_json
from .closed_loop import DESIGN, classify_interval


def read(path):
    return json.loads(path.read_text())


def proposals_on_matched_inputs(folder, protocol, labels):
    """Count actual new work on matching releases with an unproductive ungated search."""
    totals = {}
    schedule = {}
    for e in protocol["schedule"]:
        schedule.setdefault((e["budget_ms"], e["round"]), {})[e["method"]] = e["directory"]
    for (budget, _), dirs in schedule.items():
        counts = totals.setdefault(budget, dict(matched=0, previous_endpoint_open=0,
                new_paid_proposals=0, new_explicit_deferrals=0))
        events = {m:motion_log(folder / path) for m,path in dirs.items()}
        for tick in events["full"].keys() & events["gated"].keys() & events["optimized"].keys():
            current = events["optimized"][tick]
            identity = current["input_sha256"]
            if any(rows[tick]["input_sha256"] != identity for rows in events.values()) or labels[identity] != 9:
                continue
            counts["matched"] += 1
            counts["previous_endpoint_open"] += int(events["gated"][tick]["screening"]["gate_open"])
            counts["new_paid_proposals"] += current["screening"]["dual_proposals"]
            counts["new_explicit_deferrals"] += current["screening"]["proposal_skips"]
    return totals


def assemble(frozen, loop, verification):
    design = read(DESIGN)
    fp, lp = read(frozen/"protocol.json"), read(loop/"protocol.json")
    if fp["registration"] != design or lp["registration"] != design:
        raise ValueError("A campaign differs from the registered design")
    fs, ls = read(frozen/"summary.json"), read(loop/"summary.json")
    raw, audit = read(loop/"subgroups.json"), read(verification)
    if audit["manifest_sha256"] != digest(loop/"sha256.json"):
        raise ValueError("Independent replay belongs to a different campaign")
    cohort = fs["cohorts"]["registered_147"]
    diff = cohort["optimized_minus_comparator"]["full"]
    endpoints = {"frozen_registered_147": dict(p95_us=cohort["p95_us"], delta_us=diff["p95_delta_us"],
                 ci95_us=diff["ci95_us"], equivalence=cohort["equivalence"], rounds=fs["rounds"])}
    actual = proposals_on_matched_inputs(loop,lp,raw["original_ungated_solves_by_input_sha256"])
    for b in raw["budgets"]:
        budget = b["budget_ms"]
        row = b["live_no_gain"]
        if actual[budget]["matched"] != row["matched_requests"]:
            raise ValueError(f"Same-input population differs at {budget} ms")
        endpoints[f"live_no_gain_{budget}"] = dict(p95_us=row["p95_us"], delta_us=row["optimized_minus_full_us"],
                 ci95_us=row["paired_round_percentile_ci95_us"], equivalence=row["equivalence"],
                 matched_requests=row["matched_requests"], nonempty_rounds=row["nonempty_rounds"])
    for e in endpoints.values():
        interval = e["ci95_us"]
        decision = classify_interval(interval,design["equivalence_margin_us"]) if interval else "inconclusive"
        if decision != e["equivalence"]:
            raise ValueError("Endpoint decision disagrees with the protocol")
    groups = []
    for g in ls["groups"]:
        phases = g["phases"]
        groups.append(dict(budget_ms=g["budget_ms"], method=g["method"], successes=g["successes"],
              episodes=g["episodes"], violation_ticks=g["any_violation_ticks"], releases=phases["all"]["scheduled"],
              release_outcomes=phases["all"]["statuses"], motion_p95_us=phases["moving"]["latency_ms"]["p95"]*1000,
              hold_p95_us=phases["hold"]["latency_ms"]["p95"]*1000, hold_stops=phases["hold"]["early_stops"],
              hold_solves=phases["hold"]["candidates"], settle_s_median=g["confirmed_settle_s_median"]))
    return dict(registration_sha256=digest(DESIGN), frozen_manifest_sha256=digest(frozen/"sha256.json"),
                closed_loop_manifest_sha256=digest(loop/"sha256.json"), replay_sha256=digest(verification),
                primary=endpoints, all_three_equivalent=all(e["equivalence"] == "equivalent" for e in endpoints.values()),
                guardrails=groups, matched_no_gain_proposals_by_budget=actual,
                frozen_calls_verified=fs["calls"], independent_replay=audit["optimized_audit"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen","loop","verification","out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, assemble(args.frozen,args.loop,args.verification))
