"""Offline full/PACES agreement at selected archived affine observations.

Run only after the measured campaign has finished. This is a correctness audit,
not a latency benchmark; no nonlinear NMPC return is compared to PACES.
"""

import argparse
import csv
import gzip
import hashlib
import json
import platform
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.persson_ldl import bench as original
from experiments.persson_ldl import problem
from experiments.persson_ldl.native import native_info
from experiments.rotor_deadline import api
from experiments.rotor_deadline.bench import as_record

from . import run

CYCLES = (0, 10)
COST_RTOL = original.COST_RTOL
CONTROL_ATOL = original.QUEUE_ATOL
HERE = Path(__file__).resolve().parent
ARRAYS = ("controls", "queue", "search_controls", "search_queue")


def array_hash(value):
    return hashlib.sha256(
        np.ascontiguousarray(value, dtype="<f8").tobytes()
    ).hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(run.safe_json(value), indent=2, allow_nan=False) + "\n"
    )


def write_rows(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_gzip(path, rows):
    with (
        Path(path).open("wb") as raw,
        gzip.GzipFile(
            fileobj=raw, filename="", mode="wb", mtime=0, compresslevel=6
        ) as archive,
    ):
        for row in rows:
            archive.write(
                (
                    json.dumps(
                        run.safe_json(row), allow_nan=False, separators=(",", ":")
                    )
                    + "\n"
                ).encode()
            )


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def source_hashes():
    root = HERE.parents[1]
    extra = (Path(__file__), root / "experiments/rotor_deadline/bench.py")
    return run.sources() | {
        str(path.relative_to(root)): run.digest(path) for path in extra
    }


def collect(data, replay_audit=None):
    """Select predetermined cycles, retaining errors and every absence reason."""
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["kind"] != "immediate":
        raise ValueError("Use the completed immediate diagnostic archive only")
    if manifest["sources"] != run.sources() or not manifest["sources_unchanged"]:
        raise ValueError("Frozen numerical sources changed")
    replay_audit = (
        Path(replay_audit) if replay_audit else data / "audit/verification.json"
    )
    verification = json.loads(replay_audit.read_text())
    if not verification["verified"] or verification["manifest_sha256"] != run.digest(
        data / "manifest.json"
    ):
        raise ValueError(
            "The immediate archive must first pass physical replay verification"
        )
    for shard in manifest["archives"]:
        if run.digest(data / shard["file"]) != shard["sha256"]:
            raise ValueError("An immediate archive shard changed")
    if manifest["episodes"] != manifest["expected_episodes"]:
        raise ValueError("The immediate campaign is incomplete")
    inputs, samples, missing = {}, [], []
    episodes = total = 0
    for episode in run.load_episodes(data):
        total += 1
        if episode["mode"] != "paces":
            continue
        episodes += 1
        labels = {
            key: episode[key]
            for key in ("phase", "cohort", "condition", "case_id", "start_id")
        }
        plans = {plan["cycle"]: plan for plan in episode["plans"]}
        if len(plans) != len(episode["plans"]):
            raise ValueError("Duplicate request cycle in the immediate archive")
        for cycle in CYCLES:
            if cycle not in plans:
                if cycle == 0 or episode["exit"] is None:
                    raise ValueError(
                        "A required cycle is absent without a physical exit"
                    )
                missing.append(
                    labels
                    | {
                        "cycle": cycle,
                        "reason": "physical_exit_before_cycle",
                        "exit": episode["exit"],
                    }
                )
                continue
            plan = plans[cycle]
            if plan["delivery_status"] == "busy":
                raise ValueError(
                    "An immediate diagnostic cannot contain a busy release"
                )
            state = np.asarray(plan["state"], dtype=float)
            if state.shape != (12,) or not np.isfinite(state).all():
                raise ValueError("Invalid archived observation")
            relative = run.physical.relative(state)
            key = array_hash(relative)
            inputs.setdefault(key, relative.tolist())
            samples.append(labels | {"cycle": cycle, "input_sha256": key, "plan": plan})
    if total != manifest["episodes"] or not inputs:
        raise ValueError("Missing or incomplete immediate observations")
    return manifest, inputs, samples, missing, episodes, replay_audit


def item_for(template, key, observation):
    return replace(
        template,
        label=f"same-input-{key}",
        case=replace(template.case, x0=np.asarray(observation)),
    )


def call(item, mode, prepared):
    try:
        return run.safe_json(as_record(api.request(item, mode, prepared)))
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        return {
            "error": f"{type(exc).__name__}: {exc}",
            "status": None,
            "T": None,
            "J": None,
        }


def max_delta(a, b):
    if a is None or b is None:
        return None
    left, right = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (
        left.shape != right.shape
        or not left.size
        or not np.isfinite(left).all()
        or not np.isfinite(right).all()
    ):
        return None
    return float(np.max(np.abs(left - right)))


def compare(reference, candidate, *, require_controls=True):
    same_t = reference.get("T") is not None and reference.get("T") == candidate.get("T")
    a, b = reference.get("J"), candidate.get("J")
    finite_cost = a is not None and b is not None and np.isfinite([a, b]).all()
    cost_delta = abs(a - b) if finite_cost else None
    queue_delta = (
        max_delta(reference.get("queue"), candidate.get("queue")) if same_t else None
    )
    controls_delta = (
        max_delta(reference.get("controls"), candidate.get("controls"))
        if same_t
        else None
    )
    matched = bool(
        same_t
        and finite_cost
        and cost_delta <= COST_RTOL * max(1.0, abs(a))
        and queue_delta is not None
        and queue_delta <= CONTROL_ATOL
        and (
            not require_controls
            or controls_delta is not None
            and controls_delta <= CONTROL_ATOL
        )
    )
    exact = bool(
        matched
        and a == b
        and array_hash(reference["queue"]) == array_hash(candidate["queue"])
        and (
            not require_controls
            or array_hash(reference["controls"]) == array_hash(candidate["controls"])
        )
    )
    return {
        "same_horizon": same_t,
        "cost_delta": cost_delta,
        "motor_delta_N": queue_delta,
        "control_delta_N": controls_delta,
        "matched": matched,
        "bitwise_exact": exact,
    }


def inspect_return(item, record, exhaustive=False):
    issues = []
    if (
        record.get("status") != 1
        or record.get("failed_candidates", 0)
        or record.get("error")
    ):
        return {
            "valid": False,
            "issues": ["Unresolved or failed original-backend return"],
        }
    h = record.get("T")
    if not isinstance(h, int) or not item.case.first <= h <= item.case.cap:
        return {"valid": False, "issues": ["Invalid selected horizon"]}
    try:
        for name in ARRAYS:
            if (
                record.get(name) is None
                or array_hash(record[name]) != record[name + "_sha256"]
            ):
                issues.append(f"Changed or missing {name} array")
        costs = {int(k): v for k, v in record["candidates"].items()}
        domain = set(range(item.case.first, item.case.cap + 1))
        if (exhaustive and set(costs) != domain) or not costs or set(costs) - domain:
            issues.append("Incomplete or invalid candidate domain")
        if any(v is None or not np.isfinite(v) for v in costs.values()):
            issues.append("Unresolved candidate objective")
        elif h != min(costs, key=lambda n: (costs[n], n)):
            issues.append("Selected horizon is not the earliest visited minimum")
        recovered_j, recovered_queue = problem.recover(
            item, h, np.asarray(record["controls"])
        )
        replayed_j = problem.validate_queue(item, h, np.asarray(record["queue"]))
        allowance = COST_RTOL * max(1.0, abs(recovered_j))
        if (
            abs(recovered_j - record["J"]) > allowance
            or abs(replayed_j - record["J"]) > allowance
        ):
            issues.append("Canonical objective does not match full affine queue replay")
        if (
            max_delta(recovered_queue, record["queue"]) is None
            or max_delta(recovered_queue, record["queue"]) > 1e-10
        ):
            issues.append("Canonical physical queue differs from control recovery")
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        issues.append(f"Invalid return structure: {exc}")
    return {"valid": not issues, "issues": issues}


def results(template, samples, curves):
    unique_rows, by_key = [], {}
    for curve in curves:
        key = curve["input_sha256"]
        if key in by_key or array_hash(curve["relative_state"]) != key:
            raise ValueError("Duplicate or changed unique affine input")
        item = item_for(template, key, curve["relative_state"])
        full, fast = curve["full"], curve["fast"]
        checks = {
            "full": inspect_return(item, full, exhaustive=True),
            "fast": inspect_return(item, fast),
        }
        agreement = compare(full, fast)
        row = {
            "input_sha256": key,
            "full_T": full.get("T"),
            "fast_T": fast.get("T"),
            "full_valid": checks["full"]["valid"],
            "fast_valid": checks["fast"]["valid"],
            "full_qps": full.get("qps"),
            "fast_qps": fast.get("qps"),
            "full_search_qps": full.get("search_qps"),
            "fast_search_qps": fast.get("search_qps"),
            **agreement,
        }
        row["passed"] = row["full_valid"] and row["fast_valid"] and agreement["matched"]
        curve["audit"] = checks
        unique_rows.append(row)
        by_key[key] = curve
    if set(by_key) != {sample["input_sha256"] for sample in samples}:
        raise ValueError("Missing or unexpected unique input result")
    rows = []
    for sample in samples:
        plan, key = sample["plan"], sample["input_sha256"]
        candidate = {
            "T": plan.get("T"),
            "J": plan.get("J"),
            "queue": plan.get("queue"),
            "controls": plan.get("raw_controls"),
        }
        matches = {
            mode: compare(by_key[key][mode], candidate) for mode in ("full", "fast")
        }
        valid = all(by_key[key]["audit"][mode]["valid"] for mode in ("full", "fast"))
        row = {k: v for k, v in sample.items() if k != "plan"}
        row.update(
            archived_status=plan["delivery_status"],
            archived_controller_error="error" in plan,
            archived_T=plan.get("T"),
            full_T=by_key[key]["full"].get("T"),
            fast_T=by_key[key]["fast"].get("T"),
        )
        for mode, agreement in matches.items():
            row.update(
                {
                    f"archive_vs_{mode}_{field}": value
                    for field, value in agreement.items()
                }
            )
        row["passed"] = valid and all(v["matched"] for v in matches.values())
        rows.append(row)
    return unique_rows, rows


def summary(unique_rows, rows, missing, episodes):
    value = {
        "audit_only_not_timing": True,
        "cycles": list(CYCLES),
        "paces_episodes": episodes,
        "selected_requests": len(rows),
        "distinct_affine_inputs": len(unique_rows),
        "missing_cycle_requests": len(missing),
        "missing_reasons": dict(Counter(r["reason"] for r in missing)),
        "archived_controller_error_requests": sum(
            r["archived_controller_error"] for r in rows
        ),
        "unique_inputs_passed": sum(r["passed"] for r in unique_rows),
        "full_fast_same_horizon": sum(r["same_horizon"] for r in unique_rows),
        "full_fast_bitwise_exact": sum(r["bitwise_exact"] for r in unique_rows),
        "archive_requests_passed": sum(r["passed"] for r in rows),
        "archive_full_bitwise_exact": sum(
            r["archive_vs_full_bitwise_exact"] for r in rows
        ),
        "archive_fast_bitwise_exact": sum(
            r["archive_vs_fast_bitwise_exact"] for r in rows
        ),
        "all_passed": all(r["passed"] for r in unique_rows + rows),
        "cost_relative_tolerance": COST_RTOL,
        "motor_control_absolute_tolerance_N": CONTROL_ATOL,
        "claim_scope": "Same affine input/model/objective/backend only; no NMPC control identity or latency claim",
    }
    for name in ("cost_delta", "motor_delta_N", "control_delta_N"):
        value["max_full_fast_" + name] = max(
            (r[name] for r in unique_rows if r[name] is not None), default=None
        )
        for mode in ("full", "fast"):
            field = f"archive_vs_{mode}_{name}"
            value["max_" + field] = max(
                (r[field] for r in rows if r[field] is not None), default=None
            )
    for mode in ("full", "fast"):
        value[mode + "_candidate_solves"] = sum(
            r[mode + "_search_qps"] or 0 for r in unique_rows
        )
        value[mode + "_total_solves"] = sum(r[mode + "_qps"] or 0 for r in unique_rows)
    return value


def audit(data, out, replay_audit=None):
    data, out = Path(data), Path(out)
    if out.exists():
        raise FileExistsError("Use a new directory for the same-input audit")
    manifest, inputs, samples, missing, episodes, replay_audit = collect(
        data, replay_audit
    )
    template = run.old.prototype()
    frozen = source_hashes()
    out.mkdir(parents=True)
    provenance = {
        "status": "incomplete",
        "input_manifest_sha256": run.digest(data / "manifest.json"),
        "input_archives": manifest["archives"],
        "replay_audit_sha256": run.digest(replay_audit),
        "sources": frozen,
        "model_key": template.key,
        "settings": api.SETTINGS,
        "native": native_info(),
        "recorded_native": manifest.get("native"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cycles": list(CYCLES),
        "deduplication": "Exact little-endian float64 shared affine relative-state bytes",
        "audit_only_not_timing": True,
    }
    write_json(out / "provenance.json", provenance)
    write_gzip(out / "selected_requests.jsonl.gz", samples)
    write_json(out / "missing_cycles.json", missing)
    prepared, preparation = api.prepare([template], modes=("full", "fast"))
    curves = []
    for index, (key, state) in enumerate(inputs.items(), 1):
        item = item_for(template, key, state)
        curve = {
            "input_sha256": key,
            "relative_state": state,
            "full": call(item, "full", prepared),
            "fast": call(item, "fast", prepared),
        }
        curves.append(curve)
        print(f"Same-input audit: {index}/{len(inputs)}", flush=True)
    unique_rows, rows = results(template, samples, curves)
    write_gzip(out / "solver_returns.jsonl.gz", curves)
    write_rows(out / "unique_inputs.csv", unique_rows)
    write_rows(out / "archived_requests.csv", rows)
    value = summary(unique_rows, rows, missing, episodes)
    value["sources_unchanged"] = source_hashes() == frozen
    value["input_manifest_unchanged"] = (
        run.digest(data / "manifest.json") == provenance["input_manifest_sha256"]
    )
    value["input_archives_unchanged"] = all(
        run.digest(data / r["file"]) == r["sha256"] for r in manifest["archives"]
    )
    value["all_passed"] &= all(
        value[k]
        for k in (
            "sources_unchanged",
            "input_manifest_unchanged",
            "input_archives_unchanged",
        )
    )
    write_json(out / "summary.json", value)
    provenance.update(
        status="complete",
        preparation=preparation,
        artifacts={
            name: run.digest(out / name)
            for name in (
                "selected_requests.jsonl.gz",
                "missing_cycles.json",
                "solver_returns.jsonl.gz",
                "unique_inputs.csv",
                "archived_requests.csv",
                "summary.json",
            )
        },
    )
    write_json(out / "provenance.json", provenance)
    if not value["all_passed"]:
        raise ArithmeticError(
            "Same-input agreement failed; all results and failures were retained"
        )
    return value


def verify_saved(data, out, replay_audit=None):
    """Recheck retained full queues and comparisons without invoking a solver."""
    data, out = Path(data), Path(out)
    provenance = json.loads((out / "provenance.json").read_text())
    if provenance["status"] != "complete" or provenance["sources"] != source_hashes():
        raise ValueError("Incomplete audit or changed audit/numerical source")
    if provenance["input_manifest_sha256"] != run.digest(data / "manifest.json"):
        raise ValueError("Different immediate campaign")
    for name, expected in provenance["artifacts"].items():
        if run.digest(out / name) != expected:
            raise ValueError(f"Audit artifact changed: {name}")
    _, _, samples, missing, episodes, replay_audit = collect(data, replay_audit)
    if provenance["replay_audit_sha256"] != run.digest(replay_audit):
        raise ValueError("Physical replay audit changed")
    if (
        read_gzip(out / "selected_requests.jsonl.gz") != samples
        or json.loads((out / "missing_cycles.json").read_text()) != missing
    ):
        raise ValueError("Archived request selection changed")
    curves = read_gzip(out / "solver_returns.jsonl.gz")
    unique_rows, rows = results(run.old.prototype(), samples, curves)
    regenerated = summary(unique_rows, rows, missing, episodes)
    published = json.loads((out / "summary.json").read_text())
    for key, value in regenerated.items():
        if published[key] != value:
            raise ValueError(f"Stored comparison changed: {key}")
    if not published["all_passed"]:
        raise ArithmeticError("Stored same-input audit contains failures")
    return {
        "verified": True,
        "distinct_inputs": len(unique_rows),
        "archived_requests": len(rows),
        "provenance_sha256": run.digest(out / "provenance.json"),
        "solver_invocations": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "verify"))
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Completed immediate diagnostic directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New audit directory, or existing audit for verify",
    )
    parser.add_argument(
        "--replay-audit", type=Path, help="Defaults to DATA/audit/verification.json"
    )
    args = parser.parse_args()
    function = audit if args.action == "audit" else verify_saved
    print(json.dumps(function(args.data, args.out, args.replay_audit), indent=2))
