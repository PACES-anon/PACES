"""Recover paired certificate and candidate timings from the frozen hover audit."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = ROOT / "experiments/strict_latency/rental/audit"


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def distribution(values):
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return {"median": median(values), "q1": q1, "q3": q3}


def paired_costs(outputs):
    (full,) = outputs["full"]["search_trace"]
    (paces,) = outputs["paces"]["search_trace"]
    components = paces["certificate_components_ns"]
    certificate = sum(components.values())
    if certificate != paces["certificate_ns"]:
        raise ValueError("Inconsistent certificate timing")
    # Proposition 5 charges mandatory feasible upper validation to c_T.
    # The Full candidate timer includes QP update, solve and recovery.
    auxiliary = certificate - components["upper_validation_ns"]
    full_work = full["native_qp_ns"] + full["certificate_components_ns"]["upper_validation_ns"]
    if full_work <= 0 or auxiliary < 0 or len(full["horizons"]) != full["candidate_solves"]:
        raise ValueError("Invalid Full/PACES work ledger")
    schedule = paces["certification_scheduler"]
    return {
        "certification_including_upper_ms": certificate * 1e-6,
        "auxiliary_ms": auxiliary * 1e-6,
        "all_full_candidates_plus_upper_ms": full_work * 1e-6,
        "paired_auxiliary_over_full_work_pct": 100 * auxiliary / full_work,
        "optional_spent_over_final_credit_pct": 100 * schedule["optional_spent_ns"] / schedule["budget_ns"],
    }


def measure(audit):
    summary = json.loads((audit / "summary.json").read_text())
    if not (summary["verified"] and summary["protocol_complete"]):
        raise ValueError("Audit did not pass verification")
    groups = {"all": [], "cold": [], "warm": []}
    seen = set()
    for name, expected in summary["raw_files"].items():
        path = audit / name
        if digest(path) != expected:
            raise ValueError(f"Audit shard changed: {name}")
        with gzip.open(path, "rt") as stream:
            for line in stream:
                entry = json.loads(line)
                key = entry["pass"], entry["fixture"]
                if key in seen:
                    raise ValueError(f"Repeated pass and input: {key}")
                seen.add(key)
                outputs = entry["outputs"]
                costs = paired_costs(outputs)
                history = outputs["paces"]["previous_controls"]
                groups["cold" if history is None else "warm"].append(costs)
                groups["all"].append(costs)
    if len(seen) != summary["comparison_groups"]:
        raise ValueError("Census differs from the verified same-input audit")
    return {
        "audit_summary_sha256": digest(audit / "summary.json"),
        "groups": {name: {"requests": len(rows), **{
            key: distribution([row[key] for row in rows]) for key in rows[0]
        }} for name, rows in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    print(json.dumps(measure(parser.parse_args().audit), indent=2))
