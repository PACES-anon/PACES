"""Check archived calls with the new PACES worker, including both entire command arrays."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys


OPTIONS = ("config", "closed_loop_config", "horizons", "actual_options", "numerical_certificate",
           "candidate_ranking", "declared_mode", "worker_dependency_sha256")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def commands(queue):
    if not queue or any(len(row) != 4 for row in queue):
        raise ValueError("Expected complete four-motor queues")
    return [len(queue), hashlib.sha256(b"".join(struct.pack("<4d", *u) for u in queue)).hexdigest()]


def signature(record):
    if "error" in record or not record["independent_queue_check"] or not record["refinement_work_complete"]:
        raise ValueError(f"Unusable reply: {record.get('error')}")
    keys = ("T", "J", "status", "converged", "common_rollout_J", "local_QP_J",
            "verified_local_QP_upper", "refinement_fallback", "iteration_limit")
    result = {k: record[k] for k in keys}
    for key in ("queue", "raw_queue", "raw_controls"):
        result[key] = commands(record[key])
    proofs = []
    for trace in record["search_trace"]:
        horizons = set(trace["horizons"])
        solved = {str(s["N"]): [s["verified_cost_lower"], s["verified_cost_upper"]] for s in trace["solved"]}
        upper = {v[1] for v in solved.values()}
        excluded = {int(h): e for h, e in trace["excluded"].items()}
        solved_ids = set(map(int, solved))
        if (horizons != set(range(30, 61, 5)) or solved_ids | set(excluded) != horizons or
                solved_ids & set(excluded) or solved_ids != set(trace["order"]) or
                any(not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi) for lo, hi in solved.values()) or
                trace["selected_horizon"] != record["T"] or trace["selected_upper_score"] != solved[str(record["T"])][1]):
            raise ValueError("Incomplete coverage of original horizon set")
        for e in excluded.values():
            if not (math.isfinite(e["lower"]) and math.isfinite(e["upper"]) and e["verified"] and e["comparison"] == "strict_interval_separation" and
                    e["upper"] in upper and e["lower"] > e["upper"] + e["guard"]):
                raise ValueError("Invalid exclusion certificate")
        proofs.append(dict(order=trace["order"], excluded=trace["excluded"], solved=solved))
    if not proofs:
        raise ValueError("No search trace")
    result["decisions"] = [dict(order=s["order"], exclusions=sorted(s["excluded"], key=int)) for s in proofs]
    result["endpoints"] = proofs
    return result


def bits(value):
    """Structural comparison retains binary64 sign including signed zero."""
    if isinstance(value, float):
        return struct.pack("<d", value)
    if isinstance(value, dict):
        return {k: bits(v) for k, v in value.items()}
    if isinstance(value, list):
        return [bits(v) for v in value]
    return value


def cross_certificates(expected, actual):
    """Check exclusions against the counterpart's solve of that same horizon, where available."""
    if len(expected) != len(actual):
        raise ValueError("Different number of outer models")
    checks = []
    for i, (a, b) in enumerate(zip(expected,actual)):
        for source, dest, label in ((a,b,"new_exclusion"), (b,a,"new_solve")):
            for h in sorted(source["solved"].keys() & dest["excluded"].keys(), key=int):
                upper_candidate = source["solved"][h][1]
                decision = dest["excluded"][h]
                ok = decision["upper"] + decision["guard"] < decision["lower"] <= upper_candidate
                checks.append(dict(model=i, change=label, horizon=int(h), lower=decision["lower"],
                                   incumbent_upper=decision["upper"], same_candidate_upper=upper_candidate,
                                   valid=ok))
    return checks


def run(kit, board, dest):
    from experiments.onboard_hover_replay import runtime
    from experiments.onboard_three_arm import replay
    from optimizer import make_worker

    os.sched_setaffinity(0, {4})
    specs = board / "worker_runtimes.json"
    spec = runtime.runtime_provenance(specs)["specification"]["current"]
    dest.mkdir(parents=True, exist_ok=False)
    worker = make_worker(spec, replay.archive()[1]["provenance"]["config"], dest/"generated", board/"hop", specs)
    expected = json.loads((kit/"reference_options.json").read_bytes())
    mismatched_options = [k for k in OPTIONS if worker.metadata.get(k) != expected[k]]
    count = 0
    mismatch = []
    changed_decisions = []
    proof_changes = []
    cross_checks = []
    try:
        if mismatched_options:
            raise ValueError(f"Changed options: {mismatched_options}")
        with gzip.open(kit/"reference_requests.jsonl.gz", "rt") as src, gzip.open(dest/"check.jsonl.gz", "wt") as out:
            for line in src:
                row = json.loads(line)
                actual = signature(worker.request(row["input"])["record"])
                changes = [k for k, v in actual.items() if bits(v) != bits(row["expected"][k])]
                if "endpoints" in changes:
                    proof_changes.append(row["id"])
                if "decisions" in changes:
                    changed_decisions.append(row["id"])
                if any(k not in ("decisions","endpoints") for k in changes):
                    mismatch.append(row["id"])
                crosses = cross_certificates(row["expected"]["endpoints"], actual["endpoints"])
                cross_checks.extend(dict(id=row["id"], **c) for c in crosses)
                count += 1
                print(json.dumps(dict(id=row["id"], input_sha=digest(row["input"]), differences=changes,
                                      cross_certificates=crosses, expected=row["expected"], actual=actual)), file=out)
    finally:
        worker.close()
    result = dict(requests=count, solver_options_equal=not mismatched_options,
                  outcome_and_complete_queue_mismatches=mismatch, changed_decisions=changed_decisions,
                  changed_endpoint_traces=proof_changes, cross_certificate_checks=cross_checks)
    if probe := os.environ.get("PACES_OPI_PROBE_DIR"):
        shadow = [json.loads(path.read_bytes()) for path in Path(probe).glob("endpoint-shadow-*.json")]
        if (not shadow or any(s["failures"] or min(s["calls"].get(k,0) for k in ("proposal","lower","upper")) < 1
                              for s in shadow)):
            raise ValueError("Missing or failing native differential evidence")
        result["endpoint_shadow"] = shadow
    (dest/"summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if (count != 478 or mismatch or any(not c["valid"] for c in cross_checks)
            or (proof_changes and os.environ.get("PACES_REPLAY_ALLOW_PROOF_CHANGES") != "1")):
        raise SystemExit(2)


if __name__ == "__main__":
    run(*[Path(arg).resolve() for arg in sys.argv[1:]])
