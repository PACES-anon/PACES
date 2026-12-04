"""Verify and summarize the registered Orange Pi paired hover trials after measurement."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import betaincinv

if __package__:
    from . import quad_board_report, quad_paired_design, quad_prefix_audit
else:
    import quad_board_report
    import quad_paired_design
    import quad_prefix_audit

from experiments.rotor_feedback import run as model

ARMS = ("release_age", "fixed_activation")
GROUPS = ("first_request", "history_restored", "subsequent_without_history")


def exact_marginal(k, n):
    """Equal-tailed 97.5% Clopper–Pearson interval for one discordance marginal."""
    tail = .0125
    low = 0.0 if k == 0 else float(betaincinv(k, n - k + 1, tail))
    high = 1.0 if k == n else float(betaincinv(k + 1, n - k, 1 - tail))
    return low, high


def paired_result(outcomes):
    """Signed effect is P(fixed activation succeeds) minus P(release age succeeds)."""
    counts = dict(both_succeed=0, fixed_only=0, release_only=0, neither_succeeds=0, incomplete=0)
    for release, fixed in outcomes:
        if release is None or fixed is None:
            counts["incomplete"] += 1
        elif release:
            counts["both_succeed" if fixed else "release_only"] += 1
        else:
            counts["fixed_only" if fixed else "neither_succeeds"] += 1
    n = len(outcomes)
    result = dict(planned_pairs=n, cells=counts, risk_difference=None, paired_95ci=None)
    if n and not counts["incomplete"]:
        a, b = counts["fixed_only"], counts["release_only"]
        low_a, high_a = exact_marginal(a, n)
        low_b, high_b = exact_marginal(b, n)
        result.update(risk_difference=(a - b) / n, paired_95ci=[low_a - high_b, high_a - low_b])
    return result


def read_json(path):
    return json.loads(path.read_bytes())


def checked_episode(root, row, registered_state, registration_hash, plant):
    episode = row["episode_id"]
    folder = root / "episodes" / episode
    completion = read_json(folder / "completion.json")
    result = dict(row, disposition=completion["status"], endpoint_capture=None)
    if completion["status"] in {"execution_error", "interrupted"}:
        return result | {"case_error": completion.get("execution_error") or completion.get("error") or completion["status"]}, {}
    if completion["status"] not in {"completed_horizon", "domain_exit"}:
        raise ValueError("unknown completion disposition")
    protocol = read_json(folder / "protocol.json")
    if any(protocol.get(k) != v or completion.get(k) != v for k, v in row.items()):
        raise ValueError("assignment differs between registration, protocol, and completion")
    if (protocol["registration_sha256"] != registration_hash
            or completion["registration_sha256"] != registration_hash
            or protocol["initial_state"] != registered_state):
        raise ValueError("on-board protocol refers to another registration or start")
    path = folder / "trace.json.gz"
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    if fingerprint != completion["trace_sha256"]:
        raise ValueError("trace digest differs from completion")
    with gzip.open(path, "rt") as infile:
        trace = json.load(infile)
    for key in ("episode_id", "pair_id", "start_id", "family", "order", "deadline_ms", "queue_timing"):
        if trace[key] != row[key]:
            raise ValueError(f"trace differs from registration at {key}")
    if trace["registration_sha256"] != registration_hash or trace["initial_state"] != registered_state:
        raise ValueError("trace registration digest or initial state differs")
    if not protocol["begin_monotonic_ns"] <= trace["target_ns"] < trace["episode_return_monotonic_ns"] <= completion["checkpoint_monotonic_ns"]:
        raise ValueError("episode monotonic-clock chronology")

    checked = quad_prefix_audit.audit(trace, plant)
    metrics = quad_board_report.report(trace, plant)
    if completion["status"] == "domain_exit":
        if checked["domain_exit"] is None or not trace.get("execution_error"):
            raise ValueError("declared domain exit differs from replay")
    elif not checked["completed_nominal_4s"]:
        raise ValueError("declared completion lacks the full horizon")

    submitted = [p for p in trace["plans"] if "history" in p]
    returned = [p for p in submitted if "record" in p]
    consumed = [p for p in submitted if p["status"] == "consumed"]
    nonconverged = [p["id"] for p in returned if p["record"].get("converged") is False]
    unknown = [p["id"] for p in submitted if p.get("record", {}).get("converged") is None]
    late_fallback = [p["id"] for p in returned if p["status"] == "late" and p["record"].get("refinement_fallback")]
    unconfirmed_used = [p["id"] for p in consumed if p["record"].get("converged") is not True]
    result.update(
        trace_sha256=fingerprint, completed_4s=metrics["completed_4s"],
        endpoint_capture=metrics["endpoint_capture"], endpoint_errors=metrics["endpoint_errors"],
        task_success=metrics["task_success"], applied_violating_motors=metrics["applied_violating_motor_samples"],
        domain_exit=metrics["first_domain_exit"], execution_error=metrics["execution_error"],
        model_steps=metrics["model_steps_observed"], emitted_ticks=metrics["emitted_ticks"],
        skipped_ticks=len(metrics["skipped_control_ticks"]), dispositions=metrics["dispositions"],
        submitted=len(submitted), returned=len(returned), consumed=len(consumed),
        nonconverged_return_ids=nonconverged, unknown_or_missing_convergence_ids=unknown,
        late_fallback_ids=late_fallback, consumed_without_confirmed_convergence_ids=unconfirmed_used,
        returns_confirmed_converged=sum(p["record"].get("converged") is True for p in returned),
        consumed_confirmed_converged=len(consumed)-len(unconfirmed_used),
        causal_feedback_requests=len(metrics["returned_requests_after_consumed_plan_feedback"]),
        max_abs_independent_model_error=checked["independent_model_max_abs_error"],
        software_elapsed_s=checked["nominal_model_elapsed_s"], final_software_altitude_m=checked["final_software_altitude_m"],
        requests=metrics["requests"])
    latencies = defaultdict(list)
    for i, p in enumerate(submitted):
        if "reply_received_ns" in p:
            group = "first_request" if i == 0 else ("history_restored" if p["history"] is not None else "subsequent_without_history")
            latencies[group].append(p["reply_received_ns"] - p["release_ns"])
    return result, latencies


def telemetry(cases, times):
    observed = [c for c in cases if c["endpoint_capture"] is not None]
    names = ("model_steps", "emitted_ticks", "skipped_ticks", "submitted", "returned", "consumed",
             "returns_confirmed_converged", "consumed_confirmed_converged", "applied_violating_motors")
    result = {key: sum(c[key] for c in observed) for key in names}
    result.update(planned_episodes=len(cases), verified_episodes=len(observed),
                  completed=sum(c["completed_4s"] for c in observed),
                  captures=sum(c["endpoint_capture"] for c in observed),
                  task_successes=sum(c["task_success"] is True for c in observed),
                  indeterminate_task_successes=sum(c["task_success"] is None for c in observed),
                  checked_feedback_episodes=sum(c["causal_feedback_requests"] > 0 for c in observed),
                  episodes_with_model_exit=sum(c["domain_exit"] is not None for c in observed))
    dispositions = Counter()
    for c in observed:
        dispositions.update(c["dispositions"])
    result["dispositions"] = dict(dispositions)
    groups = {}
    for group in GROUPS:
        groups[group] = dict(release_to_reply_ms=quad_board_report.distribution(times[group]),
                             submitted=sum(c["requests"][group]["submitted"] for c in observed))
        for metric in ("used_by_first_control_tick", "used_within_5ms_wall"):
            groups[group][metric] = {key: sum(c["requests"][group][metric][key] for c in observed)
                                     for key in ("hits", "observable", "censored")}
    result["request_timing"] = groups
    return result


def evaluate(registration, measure, hop):
    registered = read_json(registration)
    quad_paired_design.validate(registered)
    reg_hash = hashlib.sha256(registration.read_bytes()).hexdigest()
    starts = {s["start_id"]: s for s in registered["starts"]}
    plant = model.plant(hop)
    rows = []
    condition_times = defaultdict(lambda: defaultdict(list))
    for row in registered["episodes"]:
        start = starts[row["start_id"]]
        try:
            entry, latencies = checked_episode(measure, row, start["state"], reg_hash, plant)
        except (OSError, EOFError, ValueError, KeyError, AssertionError) as exc:
            entry, latencies = dict(row, endpoint_capture=None, disposition="unverified",
                                    case_error=f"{type(exc).__name__}: {exc}"), {}
        rows.append(entry)
        times = condition_times[row["family"], row["deadline_ms"], row["queue_timing"]]
        for group, values in latencies.items():
            times[group].extend(values)
    conditions = []
    for family in ("registered", "near_hover"):
        for deadline in (50, 100):
            cases = [r for r in rows if r["family"] == family and r["deadline_ms"] == deadline]
            pairs = defaultdict(dict)
            for r in cases:
                pairs[(r["pair_id"], r["start_id"])][r["queue_timing"]] = r
            if (len(cases) != 24 or len(pairs) != 12 or len({s for _, s in pairs}) != 12
                    or any(set(p) != set(ARMS) for p in pairs.values())):
                raise ValueError("invalid registered condition or pairing")
            outcomes = [tuple(p[mode]["endpoint_capture"] for mode in ARMS) for p in pairs.values()]
            arms = {mode: telemetry([c for c in cases if c["queue_timing"] == mode],
                                    condition_times[family, deadline, mode]) for mode in ARMS}
            conditions.append(dict(family=family, deadline_ms=deadline, **paired_result(outcomes), arms=arms))
    return dict(registration_sha256=reg_hash, planned=96, verified=sum(r["endpoint_capture"] is not None for r in rows),
                primary="4 s in-domain and endpoint position/velocity/attitude/angular-rate errors within frozen limits.",
                risk_difference="Success probability of fixed_activation minus release_age.",
                interval="For independent start pairs within a condition, take equal-tailed 97.5% Clopper-Pearson "
                         "bounds on each discordant probability. The difference of their simultaneous bounds "
                         "gives at least 95% coverage by Bonferroni. "
                         "No claim of simultaneous coverage across conditions. Each start is paired within its deadline.",
                timing="Descriptive per-method request timings from actual release to complete reply including invalid returns. "
                       "Rates for 5 ms use have separate observable and censored counts. Missed control ticks hold the prior command.",
                conditions=conditions, episodes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--measure", type=Path, required=True)
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.registration, args.measure, args.hop)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: report[k] for k in ("registration_sha256", "planned", "verified")}))
    if report["verified"] != report["planned"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
