"""Describe complete-output differences between independently verified boards.

This is a reporting-only comparator. It neither runs a solver nor substitutes
for the unchanged, source-bound verifier on either board. Cross-board floating
point differences are reported without an acceptance tolerance.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ARMS = ("full", "paces", "fixed_refined")
COHORTS = ("first", "later_history_restored")
OBJECTIVES = ("J", "common_rollout_J", "solver_nominal_J", "local_QP_J", "verified_local_QP_upper")
ARRAYS = ("queue", "raw_queue", "raw_controls", "states", "nominal_states",
          "residuals", "initial_controls", "initial_refinement_costates", "previous_controls")
INPUT_SHA = "85acef3138c776946287042c0de056690bf6329954ee8b1ca5b5be9d72697901"
SCOPE = {
    "comparison": "Same method, pass, fixture and complete input on two boards; candidate set, source closure and solver configuration are unchanged.",
    "numerical_acceptance": "Each unchanged board verifier owns numerical acceptance. Cross-board differences below are descriptive, with no tolerance or new acceptance test.",
    "complete_sequences": "No padding or truncation. Full-array maximum errors exist only for equal shapes. Every full source array remains in the hash-bound raw shards.",
    "objectives": "Raw J is compared only for the same method across boards. Full/PACES raw J and fixed SQP raw J have different meanings and are not compared across methods here.",
    "timing": "Same inherited complete-request clock includes all online planning, certification and queue validation; first is initialized with no history, later has independently restored history. Neither means actuator publication.",
    "replication": "Six orders on 144 registered records (120 unique complete-input hashes), not 864 independent inputs; boards are separate acquisitions, not pooled samples.",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def text(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def array_hash(value):
    a = np.asarray(value, dtype="<f8", order="C")
    return hashlib.sha256(json.dumps(list(a.shape)).encode() + b"\n" + a.tobytes(order="C")).hexdigest()


def field_difference(left, right, name):
    """Retain absence/null distinctions and exact signed-zero-sensitive hashes."""
    out = {"left_present": name in left, "right_present": name in right,
           "left_null": name in left and left[name] is None,
           "right_null": name in right and right[name] is None}
    for side, plan in (("left", left), ("right", right)):
        if name in plan:
            out[side + "_value_sha256"] = value_hash(plan[name])
    if name not in left or name not in right or left[name] is None or right[name] is None:
        out["same_availability"] = (name in left) == (name in right) and out["left_null"] == out["right_null"]
        out["both_numeric"] = False
        return out
    a, b = np.asarray(left[name], dtype="<f8"), np.asarray(right[name], dtype="<f8")
    finite, same = bool(np.isfinite(a).all() and np.isfinite(b).all()), a.shape == b.shape
    out.update(same_availability=True, both_numeric=True, finite=finite,
               left_shape=list(a.shape), right_shape=list(b.shape), shape_equal=same,
               left_array_sha256=array_hash(a), right_array_sha256=array_hash(b),
               complete_bitwise_equal=bool(finite and same and a.tobytes() == b.tobytes()),
               complete_max_abs_difference=float(np.max(np.abs(b-a), initial=0.)) if finite and same else None)
    if a.ndim == b.ndim == 0:
        out.update(left_value=float(a), right_value=float(b),
                   right_minus_left=float(b-a) if finite else None)
    return out


def verified_board(source):
    """Check completion/raw bindings, immutable inputs and the source closure."""
    from .replay import archive, schedule, source_manifest, policy
    source = Path(source).resolve()
    registration, summary, completion = (read(source / name) for name in
                                         ("registration.json", "summary.json", "completion.json"))
    require(summary["verified_within_board"] is True and summary["protocol_complete"] is True
            and not summary["check_failures"] and all(summary["checks"].values()), "Board numerical verification did not pass")
    require(completion["verified_within_board"] is True
            and completion["summary_sha256"] == digest(source / "summary.json"), "Board completion binding differs")
    require(summary["registration_sha256"] == digest(source / "registration.json"), "Board registration hash differs")
    expected_files = {f"pairs-{p:03d}.jsonl.gz" for p in range(6)} | {"setup.json", "closed.json"}
    require(set(summary["raw_sha256"]) == expected_files, "Raw acquisition file census differs")
    require({p.name for p in source.glob("pairs-*.jsonl.gz")} == expected_files - {"setup.json", "closed.json"}, "Extra or missing raw shard")
    for name, sha in summary["raw_sha256"].items():
        require(digest(source / name) == sha, "Raw hash differs: " + name)
    samples, historical, hashes = archive()
    require(digest(source / "inputs.json") == INPUT_SHA and registration["inputs"] == hashes,
            "Registered 144 input bytes changed")
    require(registration["sources"] == source_manifest() and len(registration["sources"]) == 742,
            "The frozen 742-source closure changed")
    require(registration["config"] == historical["provenance"]["config"] and registration["policy"] == policy(),
            "Solver configuration or timing policy changed")
    require(registration["schedule_sha256"] == value_hash([[p, i, list(a)] for p, i, a in schedule()]),
            "Registered six-order schedule changed")
    require((summary["fixtures"], summary["unique_input_hashes"], summary["passes"],
             summary["paired_groups"], summary["returns"]) == (144, 120, 6, 864, 2592), "Board census differs")
    files = expected_files | {"registration.json", "inputs.json", "summary.json", "completion.json"}
    return registration, summary, samples, {name: digest(source/name) for name in sorted(files)}


def raw_rows(source):
    for p in range(6):
        with gzip.open(Path(source) / f"pairs-{p:03d}.jsonl.gz", "rt") as stream:
            for line in stream:
                yield json.loads(line)


def field_summary(rows, name):
    fields = [r["fields"][name] for r in rows]
    numeric = [f for f in fields if f["both_numeric"]]
    maxima = [f["complete_max_abs_difference"] for f in numeric
              if f["complete_max_abs_difference"] is not None]
    return {"comparisons": len(fields), "same_availability": sum(f["same_availability"] for f in fields),
            "both_numeric": len(numeric), "finite": sum(f["finite"] for f in numeric),
            "equal_shape": sum(f["shape_equal"] for f in numeric),
            "complete_bitwise_equal": sum(f["complete_bitwise_equal"] for f in numeric),
            "maximum_complete_abs_difference": max(maxima) if maxima else None}


def latency_summary(plans):
    require(all(type(p.get("wall_ns")) is int and p["wall_ns"] >= 0 for p in plans), "Invalid request clock")
    valid = [p.get("converged") is True and p.get("independent_queue_check") is True and "error" not in p for p in plans]
    ms = np.asarray([p["wall_ns"] / 1e6 for p in plans])
    return {"count": len(plans), "P50_ms": float(np.quantile(ms, .5)), "P95_ms": float(np.quantile(ms, .95)),
            "P99_ms": float(np.quantile(ms, .99)), "max_ms": float(np.max(ms)),
            "valid_returns": sum(valid), "valid_complete_queue_within_5ms": sum(bool(v and t <= 5.) for v, t in zip(valid, ms))}


def compare(left, right, left_label="Orange Pi 5 Max 16 GB", right_label="NVIDIA Jetson AGX Orin 64 GB"):
    from .replay import schedule
    lr, ls, samples, lh = verified_board(left)
    rr, rs, rsamples, rh = verified_board(right)
    require(value_hash(samples) == value_hash(rsamples), "Input arrays differ")
    for name in ("inputs", "sources", "config", "policy", "schedule_sha256", "adapter"):
        require(lr[name] == rr[name], "Cross-board binding differs: " + name)
    left_rows, right_rows, details = iter(raw_rows(left)), iter(raw_rows(right)), []
    timing = {side: {(a, c): [] for a in ARMS for c in COHORTS} for side in ("left", "right")}
    census = Counter()
    for p, i, order in schedule():
        a, b = next(left_rows, None), next(right_rows, None)
        require(a is not None and b is not None, "Incomplete raw acquisition")
        for row in (a, b):
            require((row["pass"], row["fixture"], row["order"]) == (p, i, list(order))
                    and row["input_sha256"] == samples[i]["input_sha256"] and set(row["outputs"]) == set(ARMS),
                    "Raw pass/fixture/method/input order mismatch")
        cohort = "first" if samples[i]["previous_controls"] is None else "later_history_restored"
        census[cohort] += 1
        for arm in ARMS:
            x, y = a["outputs"][arm], b["outputs"][arm]
            require(type(x.get("T")) is int and type(y.get("T")) is int, "Noninteger horizon")
            require(all(n in x and n in y for n in ("J", "common_rollout_J", "queue", "raw_queue", "raw_controls")),
                    "Incomplete required objective or complete motor sequence")
            details.append({"pass": p, "fixture": i, "arm": arm, "cohort": cohort,
                "input_sha256": samples[i]["input_sha256"], "left_T": x["T"], "right_T": y["T"],
                "horizon_equal": x["T"] == y["T"],
                "left_complete_output_sha256": value_hash(x), "right_complete_output_sha256": value_hash(y),
                "left_output_field_sha256": {n: value_hash(v) for n, v in x.items()},
                "right_output_field_sha256": {n: value_hash(v) for n, v in y.items()},
                "fields": {n: field_difference(x, y, n) for n in (*OBJECTIVES, *ARRAYS)}})
            timing["left"][arm, cohort].append(x)
            timing["right"][arm, cohort].append(y)
    require(next(left_rows, None) is None and next(right_rows, None) is None, "Extra raw return")
    require(census == {"first": 288, "later_history_restored": 576} and len(details) == 2592, "Paired census mismatch")
    latency = []
    for side, saved in (("left", ls), ("right", rs)):
        for (arm, cohort), plans in timing[side].items():
            measured = latency_summary(plans)
            row = {"side": side, "arm": arm, "cohort": cohort, **measured}
            original = next(r for r in saved["aggregate"] if r["arm"] == arm and r["cohort"] == cohort)
            require(all(row[n] == original[n] for n in measured), "Recomputed raw latency differs from saved board summary")
            latency.append(row)
    groups = []
    for arm in ARMS:
        for cohort in COHORTS:
            rows = [r for r in details if r["arm"] == arm and r["cohort"] == cohort]
            groups.append({"arm": arm, "cohort": cohort, "count": len(rows),
                           "horizon_equal": sum(r["horizon_equal"] for r in rows),
                           "horizon_pairs": {f"{a}->{b}": n for (a,b),n in sorted(Counter((r["left_T"], r["right_T"]) for r in rows).items())},
                           "fields": {name: field_summary(rows, name) for name in (*OBJECTIVES, *ARRAYS)}})
    report = {"schema": 1, "status": "Complete descriptive cross-board comparison",
        "left_label": left_label, "right_label": right_label, "fixtures": 144, "unique_inputs": 120,
        "passes": 6, "groups": 864, "same_method_plan_pairs": 2592, "scope": SCOPE,
        "bindings": {"left_raw_sha256": lh, "right_raw_sha256": rh,
                     "shared_sources_sha256": value_hash(lr["sources"]), "shared_source_count": 742,
                     "shared_config_sha256": value_hash(lr["config"]), "schedule_sha256": lr["schedule_sha256"],
                     "comparator_sha256": digest(Path(__file__))},
        "method_cohort_differences": groups, "independent_latency_recomputation": latency}
    return report, details


def encoded_details(rows):
    raw = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as stream:
        for row in rows:
            stream.write((json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode())
    return raw.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, default=HERE / "orangepi5max/results")
    parser.add_argument("--right", type=Path, default=HERE / "agx_orin64gb/results")
    parser.add_argument("--left-label", default="Orange Pi 5 Max 16 GB")
    parser.add_argument("--right-label", default="NVIDIA Jetson AGX Orin 64 GB")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report, rows = compare(args.left, args.right, args.left_label, args.right_label)
    data = encoded_details(rows)
    report["details_sha256"] = hashlib.sha256(data).hexdigest()
    outputs = {"cross_board_report.json": text(report).encode(), "complete_output_differences.jsonl.gz": data}
    if args.check:
        require(all((args.out / name).read_bytes() == value for name, value in outputs.items()), "Saved cross-board report is stale")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, value in outputs.items():
            (args.out / name).write_bytes(value)
    print(text({"status": report["status"], "same_method_plan_pairs": len(rows), "output": str(args.out), "checked": args.check}))


if __name__ == "__main__":
    main()
