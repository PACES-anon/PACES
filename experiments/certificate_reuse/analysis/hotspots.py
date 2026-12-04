"""Read-only hotspot analysis of the frozen strict-certificate campaign.

No solver, benchmark, remote host, or original artifact is modified. Quantiles
of components are descriptive and are never added as if they were a latency
decomposition. Sum shares use sums of recorded durations on the same rows.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
COMPONENTS = ("floor_ns", "witness_generation_ns", "dual_validation_ns",
              "face_generation_ns", "upper_validation_ns", "screening_ns")
ARMS = ("legacy_full", "legacy_paces", "full", "paces")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def quantile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    at = fraction*(len(values)-1)
    low = int(at)
    high = min(low+1, len(values)-1)
    return values[low]+(values[high]-values[low])*(at-low)


def stats(values):
    values = list(values)
    return {"count": len(values), "sum": sum(values), "mean": sum(values)/len(values),
            "median": quantile(values, .5), "p95": quantile(values, .95),
            "max": max(values), "min": min(values)} if values else {"count": 0}


def profile(rows):
    wall = sum(r["wall_ns"] for r in rows)
    cert = sum(r["certificate_ns"] for r in rows)
    out = {"requests": len(rows), "wall_ms": stats(r["wall_ns"]/1e6 for r in rows),
           "thread_cpu_ms": stats(r["thread_cpu_ns"]/1e6 for r in rows),
           "wall_minus_thread_cpu_ms": stats(r["wall_minus_thread_cpu_ns"]/1e6 for r in rows),
           "certificate_ms": stats(r["certificate_ns"]/1e6 for r in rows),
           "certificate_share_of_wall_sum": cert/wall,
           "gc_requests": sum(r["gc_collection_ns"]>0 for r in rows),
           "gc_ms": stats(r["gc_collection_ns"]/1e6 for r in rows),
           "components": {}}
    for component in COMPONENTS:
        values = [r["components"].get(component, 0) for r in rows]
        out["components"][component] = {
            "ms": stats(v/1e6 for v in values),
            "share_of_certificate_sum": sum(values)/cert if cert else 0,
            "share_of_wall_sum": sum(values)/wall}
    out["work_patterns"] = [{"lower": key[0], "upper": key[1], "free": key[2],
        "face": key[3], "requests": count} for key, count in sorted(Counter(
            (r["work"].get("lower_calls", 0), r["work"].get("upper_calls", 0),
             r["work"].get("free_witness_passes", 0), r["work"].get("face_witness_passes", 0))
            for r in rows).items())]
    return out


def inspect(data):
    data = Path(data).resolve()
    inputs = json.loads((data/"inputs.json").read_text())
    timing = json.loads((data/"timing_rows.json").read_text())
    timing_lookup = {arm: {(r["pass"], r["fixture"]): r for r in timing[arm]} for arm in ARMS}
    all_rows = {arm: [] for arm in ARMS}
    with gzip.open(data/"pairs.jsonl.gz", "rt") as f:
        for line in f:
            item = json.loads(line)
            fixture = inputs[item["fixture"]]
            assert item["input_sha256"] == fixture["input_sha256"]
            for arm in ARMS:
                result = item["outputs"][arm]
                trace = result["search_trace"][0]
                row = {"pass": item["pass"], "fixture": item["fixture"],
                    "case_id": fixture["case_id"], "start_id": fixture["start_id"],
                    "condition": fixture["condition"], "cycle": fixture["cycle"],
                    "cold": fixture["previous_controls"] is None,
                    "arm": arm, "T": result["T"], "qps": result["proposal_qps"],
                    "refinement_qps": result["refinement_qps"],
                    "wall_ns": result["wall_ns"], "thread_cpu_ns": result["thread_cpu_ns"],
                    "wall_minus_thread_cpu_ns": result["wall_minus_thread_cpu_ns"],
                    "certificate_ns": result["certificate_ns"],
                    "gc_collection_ns": result["gc_collection_ns"],
                    "policy_wall_ns": result["policy_component_ns"],
                    "policy_cpu_ns": result["policy_component_cpu_ns"],
                    "components": trace.get("certificate_components_ns", {}),
                    "work": trace.get("certificate_work", {}),
                    "order": trace["order"], "frontloaded": trace.get("frontloaded_free_pass"),
                    "free_horizons": [v["horizon"] for v in trace.get("bound_evaluations", [])
                                      if v.get("kind") == "verified_free_dual"],
                    "face_horizons": [v["horizon"] for v in trace.get("bound_evaluations", [])
                                      if v.get("kind") == "verified_face_dual"]}
                t = timing_lookup[arm][(item["pass"], item["fixture"])]
                assert abs(row["wall_ns"]/1e6-t["wall_ms"]) < 1e-12
                if arm in ("full", "paces"):
                    assert sum(row["components"].values()) == row["certificate_ns"]
                all_rows[arm].append(row)
    paces = all_rows["paces"]
    tail = []
    per_pass = []
    for p in range(6):
        current = [r for r in paces if r["pass"] == p]
        threshold = quantile([r["wall_ns"] for r in current], .95)
        p_tail = [r for r in current if r["wall_ns"] >= threshold]
        tail.extend(p_tail)
        per_pass.append({"pass": p, "threshold_ms": threshold/1e6,
                         "all": profile(current), "tail": profile(p_tail)})
    by_fixture = defaultdict(list)
    for row in paces:
        by_fixture[row["fixture"]].append(row)
    variation = []
    for fixture, rows in sorted(by_fixture.items()):
        variation.append({"fixture": fixture, "case_id": rows[0]["case_id"],
            "cycle": rows[0]["cycle"], "cold": rows[0]["cold"],
            "work_identical": all(r["work"] == rows[0]["work"] for r in rows),
            "wall_max_min_ratio": max(r["wall_ns"] for r in rows)/min(r["wall_ns"] for r in rows),
            "cpu_max_min_ratio": max(r["thread_cpu_ns"] for r in rows)/min(r["thread_cpu_ns"] for r in rows),
            "wall_ms": stats(r["wall_ns"]/1e6 for r in rows),
            "cpu_ms": stats(r["thread_cpu_ns"]/1e6 for r in rows)})
    groups = {}
    for dimension, getter in (("temperature", lambda r: "cold" if r["cold"] else "warm"),
                              ("cycle", lambda r: str(r["cycle"])),
                              ("condition", lambda r: r["condition"])):
        groups[dimension] = {label: profile([r for r in paces if getter(r) == label])
                            for label in sorted({getter(r) for r in paces})}
    return {"schema": 1, "scope": "Existing shared-soar offline records only; no new timing or solver run. "
            "Recorded CPU time is not a measure of instructions or cache contention. Component quantiles "
            "are not additive; sum shares are computed from identical request populations.",
        "provenance": {"data": str(data.relative_to(ROOT)),
                       "files": {n: digest(data/n) for n in ("pairs.jsonl.gz", "inputs.json", "timing_rows.json")},
                       "script_sha256": digest(__file__)},
        "arms": {arm: profile(rows) for arm, rows in all_rows.items()},
        "paces_groups": groups, "paces_per_pass": per_pass,
        "paces_tail_definition": "Each pass's empirical >= P95; 8 rows per 144-request pass",
        "paces_tail": profile(tail),
        "paces_tail_inputs": [{k:r[k] for k in ("pass", "fixture", "case_id", "cycle", "cold", "T", "qps", "refinement_qps", "wall_ns", "thread_cpu_ns", "components", "work")} for r in sorted(tail,key=lambda r:-r["wall_ns"])],
        "paces_tail_fixture_frequency": dict(sorted(Counter(r["fixture"] for r in tail).items())),
        "same_input_variation": variation,
        "same_input_work_identical": all(v["work_identical"] for v in variation),
        "same_input_wall_ratio": stats(v["wall_max_min_ratio"] for v in variation),
        "same_input_cpu_ratio": stats(v["cpu_max_min_ratio"] for v in variation),
        "all_native_interval_calls": sum(r["work"].get("lower_calls",0)+r["work"].get("upper_calls",0) for r in paces),
        "verified_lower_horizon_stages": sum(sum(r["free_horizons"])+sum(r["face_horizons"])+int(r["work"].get("lower_calls",0)>0) for r in paces),
        "verified_upper_horizon_stages": sum(sum(r["order"]) for r in paces)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT/"experiments/numerical_certification/data")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = inspect(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps({"requests_per_arm": result["arms"]["paces"]["requests"],
                     "paces_tail_requests": result["paces_tail"]["requests"],
                     "same_input_work_identical": result["same_input_work_identical"]}))


if __name__ == "__main__":
    main()
