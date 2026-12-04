"""Audit both recovery searches on every submitted input in the historical benchmark."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..atcs_quad.atcs import AltitudeATCS, InfeasiblePlan
from ..atcs_quad.plant import cases
from ..atcs_quad.run import MODEL
from .diagnose import reference_window, walked_requests
from .planner import RecoveryATCS

TOL = 1e-8


def queue_error(first, second):
    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape:
        return None
    # On the vertical subsystem each unsaturated motor is the collective
    # divided by four; equality here covers all 4N entries.
    return float(np.max(np.abs(a - b)) / 4)


def signature(x, ref, prev):
    digest = hashlib.sha256()
    digest.update(x.tobytes())
    digest.update(ref.tobytes())
    if prev is not None:
        digest.update(np.array([prev.horizon, prev.objective], dtype="<f8").tobytes())
        digest.update(prev.terminal_generators.tobytes())
    return digest.digest()


@lru_cache(maxsize=1)
def solvers():
    return {s: RecoveryATCS(**MODEL, search=s) for s in ("optimized", "exhaustive")}


def decision(planner, x, ref, prev):
    planner._previous = prev
    try:
        return planner.plan(x, ref)
    except InfeasiblePlan:
        return None


def audit_case(args):
    case, episodes = args
    checked = []
    cache = {}
    for episode in episodes:
        for _, _, slot, x, ref, prev, log in walked_requests(
            episode, case, solvers()["optimized"]
        ):
            key = signature(x, ref, prev)
            if key not in cache:
                cache[key] = [
                    decision(solvers()[s], x, ref, prev)
                    for s in ("optimized", "exhaustive")
                ]
            opt, full = cache[key]
            old_ok = "thrusts" in log
            match = opt is None and full is None
            old_match = None
            if full is not None and opt is not None:
                obj = abs(opt.objective - full.objective)
                err = queue_error(opt.thrusts, full.thrusts)
                match = (
                    opt.horizon == full.horizon
                    and opt.branch == full.branch
                    and np.array_equal(
                        opt.terminal_generators, full.terminal_generators
                    )
                    and obj <= TOL
                    and err is not None
                    and err <= TOL
                )
            else:
                err = obj = None
            old_obj = old_err = None
            if old_ok:
                old_err = (
                    queue_error(opt.thrusts, log["thrusts"])
                    if opt is not None
                    else None
                )
                old_obj = (
                    abs(opt.objective - log["objective"]) if opt is not None else None
                )
                old_match = (
                    opt is not None
                    and opt.horizon == log["horizon"]
                    and opt.branch == log["branch"]
                    and old_err is not None
                    and old_err <= TOL
                    and old_obj <= TOL
                )
            elif opt is not None:
                match = match and opt.branch == "restart"
            checked.append(
                dict(
                    case_id=case.case_id,
                    task=case.task,
                    mode=episode["method"],
                    order=episode["order"],
                    budget_ms=episode["budget_ms"],
                    slot=slot,
                    input_sha256=key.hex(),
                    legacy_horizon=log.get("horizon"),
                    legacy_branch=log.get("branch"),
                    legacy_status=log["status"],
                    horizon=None if opt is None else opt.horizon,
                    branch=None if opt is None else opt.branch,
                    exhaustive_horizon=None if full is None else full.horizon,
                    exhaustive_branch=None if full is None else full.branch,
                    exhaustive_lps=None if full is None else full.solved_lps,
                    screened_lps=None if opt is None else opt.solved_lps,
                    legacy_lps=log["solved_lps"],
                    oracle_objective_error=obj,
                    oracle_motor_error_N=err,
                    oracle_match=bool(match),
                    legacy_objective_error=old_obj,
                    legacy_motor_error_N=old_err,
                    legacy_match=bool(old_match) if old_match is not None else None,
                )
            )
    print(
        f"{case.case_id}: {len(checked)} submitted observations; {len(cache)} unique within case",
        flush=True,
    )
    return checked


def measure(source, out, workers):
    with gzip.open(source / "episodes.jsonl.gz", "rt") as stream:
        episodes = list(map(json.loads, stream))
    jobs = [
        (case, [ep for ep in episodes if ep["case_id"] == case.case_id])
        for case in cases()
    ]
    if workers == 1:
        groups = list(map(audit_case, jobs))
    else:
        with get_context("spawn").Pool(workers) as pool:
            groups = pool.map(audit_case, jobs)
    rows = [row for group in groups for row in group]
    counts = Counter()
    peaks = Counter()
    for row in rows:
        counts["submitted"] += 1
        counts["oracle_match"] += row["oracle_match"]
        if row["legacy_horizon"] is None:
            counts["legacy_infeasible"] += 1
            counts["recovered"] += row["branch"] == "restart"
        else:
            counts["legacy_feasible"] += 1
            counts["legacy_match"] += row["legacy_match"]
        for key in (
            "oracle_objective_error",
            "oracle_motor_error_N",
            "legacy_objective_error",
            "legacy_motor_error_N",
        ):
            if row[key] is not None:
                peaks[key] = max(peaks[key], row[key])
    expected = sum(log["status"] != "busy" for ep in episodes for log in ep["logs"])
    if counts["submitted"] != expected:
        raise AssertionError("Missing submitted observations")
    result = dict(
        counts=counts,
        peak_errors=peaks,
        unique_inputs=len({r["input_sha256"] for r in rows}),
        tolerance=TOL,
        source_archive_sha256=hashlib.sha256(
            (source / "episodes.jsonl.gz").read_bytes()
        ).hexdigest(),
    )
    out.mkdir(parents=True, exist_ok=True)
    # Stable gzip metadata allows reviewers to verify the numerical records byte-for-byte.
    raw = "".join(
        json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows
    ).encode()
    (out / "same_input.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    (out / "same_input_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if (
        counts["oracle_match"] != expected
        or counts["legacy_match"] != counts["legacy_feasible"]
    ):
        raise RuntimeError("Full comparison failed; see same_input.jsonl.gz")
    return result


def _installed_history(data):
    if data is None:
        return None
    gens = np.asarray(data["terminal_generators"], dtype=float)
    if gens.ndim != 2 or gens.shape[0] != 2 or not np.isfinite(gens).all():
        raise ValueError("Invalid installed terminal generators")
    return SimpleNamespace(
        horizon=int(data["horizon"]),
        objective=float(data["objective"]),
        terminal_generators=gens,
    )


def _pair_errors(first, other):
    if first is None or other is None:
        return first is None and other is None, None, None
    oe = abs(first.objective - other.objective)
    qe = queue_error(first.thrusts, other.thrusts)
    return (
        (
            first.horizon == other.horizon
            and first.branch == other.branch
            and np.array_equal(first.terminal_generators, other.terminal_generators)
            and qe is not None
            and qe <= TOL
            and oe <= TOL
        ),
        oe,
        qe,
    )


def campaign_case(args):
    case, episodes = args
    legacy = AltitudeATCS(**MODEL, search="paces")
    cache = {}
    rows = []
    for ep in episodes:
        for log in ep["logs"]:
            if log["status"] == "busy":
                continue
            slot = log["slot"]
            x = np.asarray(log["observation"], dtype=float)
            ref = reference_window(case, slot)
            prev = _installed_history(log["history"])
            key = signature(x, ref, prev)
            if key not in cache:
                cache[key] = [
                    decision(ctl, x, ref, prev)
                    for ctl in (solvers()["optimized"], solvers()["exhaustive"], legacy)
                ]
            opt, full, old = cache[key]
            oracle, oe, qe = _pair_errors(opt, full)
            same_old, oldoe, oldqe = _pair_errors(opt, old)
            got = "thrusts" in log
            if got and opt is not None:
                logged_qe = queue_error(log["thrusts"], opt.thrusts)
                logged_oe = abs(float(log["objective"]) - opt.objective)
                matches = (
                    log["horizon"] == opt.horizon
                    and log["branch"] == opt.branch
                    and logged_qe is not None
                    and logged_qe <= TOL
                    and logged_oe <= TOL
                )
            else:
                logged_oe = logged_qe = None
                matches = not got and opt is None
            if old is None and opt is not None:
                oracle &= opt.branch == "restart"
            rows.append(
                dict(
                    case_id=case.case_id,
                    task=case.task,
                    order=ep["order"],
                    budget_ms=ep["budget_ms"],
                    slot=slot,
                    status=log["status"],
                    input_sha256=key.hex(),
                    horizon=None if opt is None else opt.horizon,
                    branch=None if opt is None else opt.branch,
                    legacy_horizon=None if old is None else old.horizon,
                    exhaustive_horizon=None if full is None else full.horizon,
                    legacy_lps=None if old is None else old.solved_lps,
                    exhaustive_lps=None if full is None else full.solved_lps,
                    optimized_lps=None if opt is None else opt.solved_lps,
                    logged_match=bool(matches),
                    logged_objective_error=logged_oe,
                    logged_motor_error_N=logged_qe,
                    oracle_match=bool(oracle),
                    oracle_objective_error=oe,
                    oracle_motor_error_N=qe,
                    legacy_match=None if old is None else bool(same_old),
                    legacy_objective_error=oldoe,
                    legacy_motor_error_N=oldqe,
                )
            )
    print(
        f"Fresh {case.case_id}: {len(rows)} submitted, {len(cache)} unique within case",
        flush=True,
    )
    return rows


def campaign_summary(rows):
    def peak(key):
        return max((r[key] for r in rows if r[key] is not None), default=None)

    return dict(
        submitted=len(rows),
        unique_inputs=len({r["input_sha256"] for r in rows}),
        archive_matches=sum(r["logged_match"] for r in rows),
        oracle_matches=sum(r["oracle_match"] for r in rows),
        feasible=sum(r["horizon"] is not None for r in rows),
        legacy_feasible=sum(r["legacy_horizon"] is not None for r in rows),
        legacy_matches=sum(r["legacy_match"] is True for r in rows),
        recovered=sum(
            r["legacy_horizon"] is None and r["branch"] == "restart" for r in rows
        ),
        peak_errors={
            key: peak(key)
            for source in ("oracle", "logged", "legacy")
            for key in (f"{source}_objective_error", f"{source}_motor_error_N")
        },
    )


def campaign(source, out, workers):
    archive = source / "episodes.jsonl.gz" if source.is_dir() else source
    with gzip.open(archive, "rt") as stream:
        episodes = [
            ep for ep in map(json.loads, stream) if ep["method"] == "reanchored"
        ]
    expected = {
        (case.case_id, budget, order)
        for case in cases()
        for budget in (50, 100)
        for order in ("primary", "reverse")
    }
    actual = [(ep["case_id"], ep["budget_ms"], ep["order"]) for ep in episodes]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Incomplete or duplicated final-controller paired episodes")
    jobs = [
        (case, [ep for ep in episodes if ep["case_id"] == case.case_id])
        for case in cases()
    ]
    if workers == 1:
        groups = list(map(campaign_case, jobs))
    else:
        with get_context("spawn").Pool(workers) as pool:
            groups = pool.map(campaign_case, jobs)
    rows = [r for group in groups for r in group]
    total = campaign_summary(rows)
    summaries = [
        dict(
            order=order,
            budget_ms=budget,
            **campaign_summary(
                [r for r in rows if r["order"] == order and r["budget_ms"] == budget]
            ),
        )
        for order in ("primary", "reverse")
        for budget in (50, 100)
    ]
    result = dict(
        scope="Every submitted request of the reanchored arm; nominal full four-motor queue",
        source_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        tolerance=TOL,
        episodes=len(episodes),
        all=total,
        groups=summaries,
    )
    out.mkdir(parents=True, exist_ok=True)
    raw = "".join(
        json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows
    ).encode()
    (out / "soar_same_input.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    (out / "soar_same_input.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(total), flush=True)
    if (
        total["oracle_matches"] != len(rows)
        or total["archive_matches"] != len(rows)
        or total["legacy_matches"] != total["legacy_feasible"]
    ):
        raise RuntimeError("New-campaign same-input verification failed")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("experiments/atcs_quad/data"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--campaign",
        type=Path,
        help="Verify all measured reanchored requests from this archive",
    )
    opt = ap.parse_args()
    if opt.campaign:
        campaign(opt.campaign, opt.out, opt.workers)
    else:
        measure(opt.source, opt.out, opt.workers)
