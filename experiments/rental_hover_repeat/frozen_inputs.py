"""Compare registered controller payloads and, on drift, replay the original 6430 inputs."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import zip_longest
import json
import os
from pathlib import Path
import traceback


# The original release is immutable even if both a fixture file and its registry were edited together.
REFERENCE_REGISTRATION = "ecf2b03dcb107ab2c9c6e26bc542f2ce58ccd8f8bc95fbe786822c7599e579c0"
REFERENCE_INPUTS = "85acef3138c776946287042c0de056690bf6329954ee8b1ca5b5be9d72697901"
PAYLOAD = ("state", "previous_controls", "elapsed_stages")
LABELS = ("case_id", "cycle", "start_id", "condition", "cohort", "phase")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        fingerprint = sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            fingerprint.update(block)
        return fingerprint.hexdigest()


def value_digest(value):
    return sha256(json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_archive(directory, *, historical=False):
    registration, inputs = directory / "registration.json", directory / "inputs.json"
    reg = read(registration)
    fingerprints = {"registration_sha256": digest(registration), "inputs_sha256": digest(inputs)}
    if historical and fingerprints != {"registration_sha256": REFERENCE_REGISTRATION, "inputs_sha256": REFERENCE_INPUTS}:
        raise ValueError("Historical input archive differs from the published 6430 registration")
    if reg["inputs_sha256"] != fingerprints["inputs_sha256"]:
        raise ValueError("Input archive checksum mismatch")
    samples = read(inputs)
    prov = reg["provenance"]
    slots = [[s["case_id"], s["cycle"]] for s in samples]
    physical = prov["source_physical_replay"]
    if (len(samples) != 144 or len(set(map(tuple, slots))) != 144 or slots != prov["fixture_registry"]
            or prov["missing"] or not physical["verified"] or not physical["physical_replay"]["complete"]
            or not physical["physical_replay"]["verified"] or value_digest(samples) != prov["samples_sha256"]):
        raise ValueError("Incomplete or unverified immediate-source fixture census")
    for s in samples:
        payload = {k: s[k] for k in PAYLOAD}
        if value_digest(payload) != s["input_sha256"] or value_digest(s["source_plan"]) != s["source_plan_sha256"]:
            raise ValueError(f"Fixture or source-plan corruption at {s['case_id']} cycle {s['cycle']}")
    return samples, reg, fingerprints


def compare_archives(reference, current):
    original, old, old_id = load_archive(reference, historical=True)
    resampled, new, new_id = load_archive(current)
    if (old["provenance"]["config"] != new["provenance"]["config"]
            or old["provenance"]["sources"] != new["provenance"]["sources"]):
        raise ValueError("Historical and current controller configuration or algorithm sources differ")
    rows = []
    for a, b in zip(original, resampled):
        if any(a[k] != b[k] for k in LABELS):
            raise ValueError("Current and historical fixture labels are misaligned")
        # The worker receives just these three keys. JSON repr preserves binary64 inputs and signed zero.
        fields = {key: value_digest(a[key]) == value_digest(b[key]) for key in PAYLOAD}
        rows.append({**{k: a[k] for k in LABELS}, "reference": a["input_sha256"], "current": b["input_sha256"],
                     "equal": a["input_sha256"] == b["input_sha256"], "fields_equal": fields})
    summary = {"reference": old_id, "current": new_id, "fixtures": len(rows), "equal": sum(r["equal"] for r in rows),
               "field_matches": {k: sum(r["fields_equal"][k] for r in rows) for k in PAYLOAD},
               "by_cycle": {str(c): sum(r["equal"] for r in rows if r["cycle"] == c) for c in (0, 7, 19)},
               "rows": rows}
    return summary, original, resampled, new["provenance"]


def main_audit(current, comparison):
    summary = read(current / "summary.json")
    complete = read(current / "completion.json")
    if (not complete["verified"] or not complete["protocol_complete"] or not summary["verified"]
            or not summary["protocol_complete"] or summary["comparison_groups"] != 864 or summary["returns"] != 2592
            or summary["registration_sha256"] != comparison["current"]["registration_sha256"]
            or digest(current / "summary.json") != complete["summary_sha256"]):
        raise ValueError("Finish and verify the current six-pass same-input audit before selecting a replay branch")
    expected = {f"pairs-{p:03d}.jsonl.gz" for p in range(6)}
    if (set(summary["raw_files"]) != expected or any(digest(current / f) != h for f, h in summary["raw_files"].items())
            or any(summary["identity_counts"][a] != 864 for a in ("previous_paces", "paces", "source_replay"))):
        raise ValueError("Current raw pass checksums or replay identity census are incomplete")
    return {"summary_sha256": complete["summary_sha256"], "completion_sha256": digest(current / "completion.json")}


def binding(comparison, audit_id):
    from experiments.gc_lifetime_confirmation import audit
    return {"reference": comparison["reference"], "current": comparison["current"], "current_audit": audit_id,
            "comparator_sha256": digest(Path(__file__)), "matching_payloads": comparison["equal"],
            "arms": list(audit.ARMS), "passes": audit.PASSES, "fixtures": 144,
            "schedule_sha256": value_digest([[p, i, list(a)] for p, i, a in audit.schedule(144)])}


def measure(out, samples, current, args):
    from experiments.algorithm_latency.workers import runtime_provenance
    from experiments.gc_lifetime_confirmation import audit, run
    runtime = runtime_provenance(args.runtimes)
    if sorted(os.sched_getaffinity(0)) != current["affinity"] or runtime != current["runtime"]:
        raise ValueError("Use the target campaign's identical runtime and pinned CPU")
    workers, setup, closed = {}, {}, {}
    try:
        for arm in audit.ARMS:
            workers[arm] = run.Worker(runtime["specification"]["current"], args.generated / arm,
                                      arm, current["config"], args.hop)
            setup[arm] = workers[arm].metadata
        write(out / "setup.json", setup)
        for p in range(audit.PASSES):
            with gzip.open(out / f"pairs-{p:03d}.jsonl.gz", "wt", compresslevel=3) as stream:
                for phase, i, order in audit.schedule(len(samples)):
                    if phase == p:
                        outputs = {a: workers[a].request(samples[i])["record"] for a in order}
                        row = {"pass": p, "fixture": i, "order": list(order),
                               "input_sha256": samples[i]["input_sha256"], "outputs": outputs}
                        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            print(f"Historical frozen-input replay completed pass {p + 1}/{audit.PASSES}", flush=True)
    finally:
        for arm, client in workers.items():
            try:
                closed[arm] = client.close()
            except Exception as exc:
                closed[arm] = {"close_error": repr(exc)}
        write(out / "closed.json", closed)


def record_historical(cross, source, solution, failures, deltas):
    import numpy as np
    for k, ok in ({"all": cross["bitwise"]} | cross["fields"] | cross["scalar"] | cross["additional"]).items():
        if not ok:
            failures[k] += 1
    for k in ("J", "local_QP_J", "common_rollout_J", "raw_controls", "queue"):
        a, b = source.get(k), solution.get(k)
        if a is not None and b is not None and np.shape(a) == np.shape(b) and np.size(a):
            delta = np.max(np.abs(np.asarray(a) - np.asarray(b)))
            if np.isfinite(delta):
                deltas[k] = max(deltas[k], float(delta))


def verify(out, samples, target):
    from experiments.gc_lifetime_confirmation import audit
    from experiments.certificate_reuse.run import quantiles
    local_failures, historical_failures = Counter(), Counter()
    decisions, durations = defaultdict(set), defaultdict(list)
    historical_deltas = defaultdict(float)
    checked = 0
    for row, scheduled in zip_longest(audit.raw_rows(out), audit.schedule(len(samples))):
        if row is None or scheduled is None:
            raise ValueError("Unexpected number of raw observations")
        p, i, order = scheduled
        if (row["pass"] != p or row["fixture"] != i or row["order"] != list(order)
                or row["input_sha256"] != samples[i]["input_sha256"] or set(row["outputs"]) != set(audit.ARMS)):
            raise ValueError("Raw observation does not match registered input, arm or order")
        result = audit.inspect_group(row, samples[i], target["config"])
        for k, ok in result["checks"].items():
            if k != "source_replay_bitwise" and not ok:
                local_failures[k] += 1
        record_historical(result["comparisons"]["source_replay"], samples[i]["source_plan"], row["outputs"]["paces"],
                          historical_failures, historical_deltas)
        for arm, plan in row["outputs"].items():
            decisions[arm, i].add(audit.decision_hash(plan))
            cohort = "cold" if samples[i]["previous_controls"] is None else "warm"
            durations[arm, cohort].append(plan["wall_ns"] / 1e6)
        checked += 1
    workers = audit.worker_checks(read(out / "setup.json"), read(out / "closed.json"), target)
    stable = len(decisions) == len(samples) * len(audit.ARMS) and all(len(v) == 1 for v in decisions.values())
    good = checked == 864 and not local_failures and all(workers.values()) and stable
    raw = {p.name: digest(p) for p in [*audit.raw_paths(out), out/"setup.json", out/"closed.json"]}
    return {"protocol_complete": checked == 864, "verified_within_target": good, "comparison_groups": checked,
            "returns": checked * len(audit.ARMS), "within_target_failures": dict(local_failures),
            "within_target_identical_across_passes": stable, "worker_checks": workers,
            "historical_source_bitwise_matches": checked - historical_failures["all"],
            "historical_source_failures": dict(historical_failures),
            "historical_max_abs_delta_among_matching_finite_shapes": dict(historical_deltas),
            "offline_complete_wall_ms": {a: {c: quantiles(durations[a, c]) for c in ("cold", "warm")} for a in audit.ARMS},
            "raw_files": raw, "registration_sha256": digest(out / "registration.json"),
            "scope": "Frozen-input requests on the target host. Physical simulation does not wait on this offline audit."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["compare", "replay", "verify"])
    parser.add_argument("--reference", type=Path, required=True, help="published 6430 audit containing inputs and registration")
    parser.add_argument("--current", type=Path, required=True, help="current rental six-pass audit directory")
    parser.add_argument("--out", type=Path, required=True, help="comparison JSON for compare; new result directory for replay")
    for flag in ("runtimes", "generated", "hop"):
        parser.add_argument("--" + flag, type=Path)
    args = parser.parse_args()
    comparison, samples, current_samples, target = compare_archives(args.reference, args.current)
    if args.action == "compare":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write(args.out, comparison)
        print(json.dumps({k:v for k,v in comparison.items() if k != "rows"}))
        return
    registration = binding(comparison, main_audit(args.current, comparison))
    match = comparison["equal"] == len(samples)
    out = args.out
    if args.action == "replay":
        if not match and any(x is None for x in (args.runtimes, args.generated, args.hop)):
            parser.error("A differing payload requires --runtimes, --generated and --hop")
        out.mkdir(parents=True, exist_ok=False)
        write(out / "comparison.json", comparison)
        write(out / "registration.json", registration)
        if not match:
            try:
                measure(out, samples, target, args)
            except BaseException:
                write(out / "failure.json", {"traceback": traceback.format_exc()})
                raise
    elif registration != read(out / "registration.json") or comparison != read(out / "comparison.json"):
        raise ValueError("Frozen-input comparison or registration changed")
    if match:
        from experiments.gc_lifetime_confirmation import audit
        failures, deltas = Counter(), defaultdict(float)
        for old, new in zip(samples, current_samples):
            a, b = old["source_plan"], new["source_plan"]
            record_historical(audit.compare(a, b), a, b, failures, deltas)
        summary = {"protocol_complete": True, "verified_within_target": True, "source": "current six-pass same-input audit",
                   "matching_payloads": 144, "comparison_groups": 864, "returns": 2592,
                   "historical_source_unique_bitwise_matches": 144 - failures["all"],
                   "historical_source_unique_failures": dict(failures),
                   "historical_max_abs_delta_among_matching_finite_shapes": dict(deltas),
                   "registration_sha256": digest(out / "registration.json"), "current_audit": registration["current_audit"]}
    else:
        summary = verify(out, samples, target)
    if args.action == "replay":
        write(out / "summary.json", summary)
        write(out / "completion.json", {"summary_sha256": digest(out / "summary.json"),
                                       "comparison_sha256": digest(out / "comparison.json"),
                                       "verified_within_target": summary["verified_within_target"]})
    else:
        complete = read(out / "completion.json")
        if (complete["summary_sha256"] != digest(out / "summary.json")
                or complete["comparison_sha256"] != digest(out / "comparison.json") or summary != read(out / "summary.json")):
            raise ValueError("Stored verdict or artifact checksums differ from re-verification")
    print(json.dumps(summary))
    if not summary["verified_within_target"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
