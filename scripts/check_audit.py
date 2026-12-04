"""Compare summaries recomputed from frozen logs with the published results."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
DOCK_KEY = ("campaign", "condition", "deadline_ms", "method")


def csv_value(value):
    # Preserve integer counts and categorical labels; allow float roundoff.
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def table(path, keys):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not set(keys) <= set(fields):
            raise ValueError(f"{path}: invalid header {fields!r}")
        rows = {}
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: wrong number of fields")
            key = ", ".join(f"{k}={row[k]}" for k in keys)
            if key in rows:
                raise ValueError(f"{path}:{reader.line_num}: duplicate {key}")
            rows[key] = {k: csv_value(row[k]) for k in fields if k not in keys}
    return rows


def compare(expected, actual, location):
    if isinstance(expected, dict) and isinstance(actual, dict):
        missing = expected.keys() - actual.keys()
        extra = actual.keys() - expected.keys()
        if missing or extra:
            raise ValueError(f"{location}: missing {sorted(missing)}, unexpected {sorted(extra)}")
        for key in expected:
            compare(expected[key], actual[key], f"{location} / {key}")
        return
    if isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError(f"{location}: expected {len(expected)} entries, got {len(actual)}")
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{location}[{i}]")
        return
    if type(expected) is float and type(actual) in (float, int):
        # Frozen timings are inputs here. Only aggregate/plant arithmetic can vary.
        equal = math.isfinite(actual) and math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-11)
    else:
        equal = type(expected) is type(actual) and expected == actual
    if not equal:
        raise ValueError(f"{location}: archive {expected!r}, replay {actual!r}")


def check(source, replay, name, keys=()):
    def load(path):
        if keys:
            return table(path, keys)
        return json.loads(path.read_text(encoding="utf-8"))

    compare(load(source / name), load(replay / name), str(replay / name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path, help="directory populated by make audit")
    replay = parser.parse_args().audit_dir

    quad = EXPERIMENTS / "bounded_quad/data"
    check(quad, replay / "bounded_quad", "case_summary.csv", ("case", "method"))
    check(quad, replay / "bounded_quad", "summary.json")
    for cap in (40, 160):
        archive = EXPERIMENTS / "deadline_docking/data"
        if cap == 160:
            archive = archive / "sensitivity"
        result = replay / "deadline_docking" / str(cap)
        for name in ("summary.csv", "summary_instant.csv"):
            check(archive, result, name, DOCK_KEY)
        check(archive, result, "paired.csv", DOCK_KEY + ("reference",))
        check(archive, result, "instant_equivalence.csv", ("seed", "condition", "method", "reference"))
        check(archive, result, "verification.json")
    archive = EXPERIMENTS / "deadline_docking/repeat_50ms/data"
    result = replay / "repeat_50ms"
    check(archive, result, "batch_summary.csv", ("batch", "method"))
    check(archive, result, "batch_paired.csv", ("batch", "candidate", "reference"))
    check(archive, result, "paired_seeds.csv", ("batch", "seed"))
    check(archive, result, "success_across_batches.csv", ("method", "seed"))
    check(archive, result, "replay_host.json")
    performance = EXPERIMENTS / "solver_performance"
    archive, result = performance / "data", replay / "performance"
    check(archive, result, "per_input.csv", ("group", "case"))
    check(archive, result, "paired_checks.csv", ("group", "case", "rep"))
    check(archive, result, "summary.json")
    archive, result = performance / "feedback_data", replay / "fast-feedback"
    check(archive, result, "summary.csv", ("batch", "method"))
    check(archive, result, "paired.csv", ("batch", "candidate", "reference"))
    performance2 = EXPERIMENTS / "solver_performance_v2"
    archive, result = performance2 / "data", replay / "v2-performance"
    check(archive, result, "per_input.csv", ("group", "case"))
    check(archive, result, "paired_checks.csv", ("group", "case", "rep"))
    check(archive, result, "summary.json")
    for folder, rebuilt in (("feedback_data", "v2-feedback"), ("feedback_holdout", "v2-holdout")):
        archive, result = performance2 / folder, replay / rebuilt
        check(archive, result, "summary.csv", ("batch", "method"))
        check(archive, result, "paired.csv", ("batch", "candidate", "reference"))
    perf3 = EXPERIMENTS / "solver_performance_v3"
    archive, result = perf3 / "data", replay / "v3-performance"
    check(archive, result, "per_input.csv", ("group", "case"))
    check(archive, result, "paired_checks.csv", ("group", "case", "rep"))
    check(archive, result, "summary.json")
    archive, result = perf3 / "feedback_holdout", replay / "v3-holdout"
    check(archive, result, "summary.csv", ("batch", "method"))
    check(archive, result, "paired.csv", ("batch", "candidate", "reference"))
    archive, result = perf3 / "ablation_data", replay / "v3-ablation"
    check(archive, result, "per_input.csv", ("group", "case"))
    check(archive, result, "paired_checks.csv", ("group", "case", "rep"))
    check(archive, result, "summary.json")
    capture = EXPERIMENTS / "docking_capture_v4"
    for folder, rebuilt, cell, pair in (
        ("data", "docking-v4", ("batch", "condition", "method"), ("batch", "condition")),
        ("mechanism_data", "docking-v4-mechanisms", ("method",), ("candidate", "reference")),
    ):
        archive, result = capture/folder, replay/rebuilt
        check(archive, result, "summary.csv", cell)
        check(archive, result, "paired.csv", pair)
        check(archive, result, "per_seed.csv", pair + ("seed",))
        check(archive, result, "verification.json")
    archive = EXPERIMENTS / "capture_drift_reversal/data"
    result = replay / "drift-reversal"
    for name, keys in (("summary.csv", ("condition", "method")), ("paired.csv", ("comparison",)),
                       ("seeds.csv", ("seed", "condition")), ("audit.json", ())):
        check(archive, result, name, keys)
    archive, result = EXPERIMENTS / "scout_mujoco/data", replay / "scout-mujoco"
    check(archive, result, "summary.csv", ("batch", "family", "mode"))
    for name in ("paired.csv", "same_observation.csv"):
        check(archive, result, name, ("batch", "family"))
    check(archive, result, "per_seed.csv", ("batch", "seed"))
    check(archive, result, "verification.json")
    print("All replayed experiment and solver-performance summaries match the archive.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f"Archived-result check failed: {exc}")
