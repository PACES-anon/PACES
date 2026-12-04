"""Summarize matched PiPER board traces from piper_board_driver.py (standard library only)."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import struct


METHODS = ("full", "paces", "fixed")
PHASES = {"all": (0, 400), "motion": (0, 300), "hold": (300, 400)}
STATUSES = ("installed", "busy", "missed_release", "over_budget", "expired", "after_episode")
INPUT_HASH = "eafa03d280ec2444bcf13448459a2bb3c8d084e411f98fce8d27f2670ff47e6e"
CONDITIONS = ("board_host", "device_model", "operating_system", "python", "numpy", "scipy",
              "affinity", "numerical_threads", "input_sha256", "scope", "stage_ns", "tick_ns")


def distribution(values_ns):
    values = sorted(values_ns)

    def percentile(q):
        if not values:
            return None
        index, remainder = divmod((len(values) - 1) * q, 100)
        upper = values[min(index + 1, len(values) - 1)]
        return (values[index] + (upper - values[index]) * remainder / 100) / 1e6

    return {"n": len(values), "p50": percentile(50), "p95": percentile(95)}


def read_run(path, method, budget):
    raw = path.read_bytes()
    data = json.loads(gzip.decompress(raw))
    if (data["method"], data["budget_ms"], data["input_sha256"], data["stage_ns"], data["tick_ns"]) != (
            method, budget, INPUT_HASH, 20_000_000, 2_000_000):
        raise ValueError(f"{path}: unexpected method, budget, input or clock period")
    requests = data["requests"]
    if [r["release"] for r in requests] != list(range(400)):
        raise ValueError(f"{path}: expected 400 sequential releases")
    uses = data["uses"]
    ticks = [u["tick"] for u in uses]
    if ticks != sorted(set(ticks)) or any(not 0 <= t < 4000 for t in ticks):
        raise ValueError(f"{path}: repeated, unordered or out-of-episode consumer tick")
    latencies = {name: {} for name in ("planner_ms", "release_to_reply_ms", "release_to_install_ms",
                                        "release_to_first_use_ms")}
    for i, row in enumerate(requests):
        if row["status"] not in STATUSES:
            raise ValueError(f"{path}: unknown disposition at release {i}")
        if "ready_ns" in row:
            latencies["planner_ms"][i] = row["ready_ns"] - row["start_ns"]
            latencies["release_to_reply_ms"][i] = row["observed_ns"] - row["scheduled_ns"]
        if row["status"] == "installed":
            latencies["release_to_install_ms"][i] = row["installed_ns"] - row["scheduled_ns"]
    for use in uses:
        source = use["source_release"]
        if source is not None:
            latency = use["consume_ns"] - requests[source]["scheduled_ns"]
            latencies["release_to_first_use_ms"].setdefault(source, latency)

    phases = {}
    for phase, (start, end) in PHASES.items():
        rows = requests[start:end]
        counts = Counter(r["status"] for r in rows)
        consumed = [u for u in uses if start * 10 <= u["tick"] < end * 10]
        scheduled = len(rows) * 10
        phases[phase] = {
            "scheduled_releases": len(rows),
            "disposition": {status: counts[status] for status in STATUSES},
            "completed_requests_checked_on_board": sum("ready_ns" in r for r in rows),
            "solved_candidates": sum(r.get("solved", 0) for r in rows),
            "certified_early_stops": sum(r.get("stop_before") is not None for r in rows),
            "scheduled_ticks": scheduled, "consumed_ticks": len(consumed),
            "missed_ticks": scheduled - len(consumed),
            "queue_ticks": sum(u["source_release"] is not None for u in consumed),
            **{k: distribution(v for i, v in by_id.items() if start <= i < end)
               for k, by_id in latencies.items()},
        }
    summary = data["summary"]
    overall = phases["all"]
    expected = {k: overall[k] for k in ("solved_candidates", "scheduled_ticks", "consumed_ticks",
                                        "missed_ticks", "queue_ticks")}
    expected.update(releases=400, full_reference_checks=overall["completed_requests_checked_on_board"],
                    plans_consumed=overall["release_to_first_use_ms"]["n"],
                    disposition={s: n for s, n in overall["disposition"].items() if n})
    if any(summary[k] != v for k, v in expected.items()):
        raise ValueError(f"{path}: raw rows disagree with the board audit summary")
    return {"file": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "phases": phases,
            "board_audit_summary": summary}, data, latencies


def f64_bytes(commands):
    return b"".join(struct.pack("<6d", *stage) for stage in commands)


def matched_runs(datasets, latencies):
    phases = {}
    for phase, (start, end) in PHASES.items():
        common = set(range(start, end))
        timings = {}
        for metric in latencies["full"]:
            indices = common.intersection(*(latencies[m][metric] for m in METHODS))
            timings[metric] = {m: distribution(latencies[m][metric][i] for i in indices)
                               for m in METHODS}
        full, paces, fixed = (datasets[m]["requests"] for m in METHODS)
        pairs = sorted(common.intersection(latencies["full"]["planner_ms"],
                                           latencies["paces"]["planner_ms"]))
        for i in pairs:
            if (full[i]["horizon"] != paces[i]["horizon"]
                    or full[i]["objective"] != paces[i]["objective"]
                    or f64_bytes(full[i]["commands_nm"]) != f64_bytes(paces[i]["commands_nm"])):
                raise ValueError(f"Full/PACES complete output mismatch at release {i}")
        fixed_ids = common.intersection(latencies["full"]["planner_ms"], latencies["fixed"]["planner_ms"])
        equal_domain = [i for i in fixed_ids if full[i]["horizon"] == fixed[i]["horizon"]]
        for i in equal_domain:
            if (full[i]["objective"] != fixed[i]["objective"]
                    or f64_bytes(full[i]["commands_nm"]) != f64_bytes(fixed[i]["commands_nm"])):
                raise ValueError(f"Fixed and Full disagree at the same selected horizon at release {i}")
        phases[phase] = {"same_request_timing_across_all_three": timings,
                         "full_paces_exact_complete_output_matches": len(pairs),
                         "full_fixed_jointly_solved": len(fixed_ids),
                         "full_fixed_same_selected_horizon_and_output": len(equal_domain)}
    return phases


def report(directory, budgets):
    conditions = None
    results = {}
    for budget in budgets:
        runs, datasets, latencies = {}, {}, {}
        for method in METHODS:
            path = directory / f"piper-{method}-{budget}.json.gz"
            runs[method], data, latencies[method] = read_run(path, method, budget)
            datasets[method] = data
            current = {k: data[k] for k in CONDITIONS}
            if conditions is None:
                conditions = current
            if conditions != current:
                raise ValueError(f"{path}: recorded board, runtime, input or timing conditions differ")
        results[str(budget)] = {"runs": runs, "paired": matched_runs(datasets, latencies)}
    return {"design": "One timed replay per method and budget of the same eight-second trajectory. "
                      "Releases and ticks within that trajectory are repeated observations.",
            "latency_definitions": {
                "planner_ms": "Worker start to complete validated queue, including PACES certification.",
                "release_to_reply_ms": "Scheduled release to reply observed by consumer, all returned plans.",
                "release_to_install_ms": "Scheduled release to installation, installed plans only.",
                "release_to_first_use_ms": "Scheduled release to first recorded command use, used plans only."},
            "phase_assignment": "Request latencies use source release (motion 0–299, hold 300–399). "
                                "Missed ticks use scheduled tick time.",
            "conditions": conditions, "budgets_ms": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--budget-ms", type=int, choices=(50, 100),
                        help="Summarize one budget. By default both complete method triplets are required.")
    parser.add_argument("--out", type=Path, help="Write JSON to a new file (default: stdout).")
    args = parser.parse_args()
    result = report(args.directory, (args.budget_ms,) if args.budget_ms else (50, 100))
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as stream:
            print(output, file=stream)
    else:
        print(output)


if __name__ == "__main__":
    main()
