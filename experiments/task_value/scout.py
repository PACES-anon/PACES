"""Compare guarded Scout docking on the 48 registered validation starts."""

import csv
import json
from collections import Counter
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np


BUDGETS = (50, 100)
ORDERS = ("primary", "reverse")
METHODS = ("full", "paces", "fixed")
DRAWS = 2000
SEED = 20261119


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def fixed_choice(archive):
    design = json.loads((archive / "inputs.json").read_text())
    selection = json.loads((archive / "selection.json").read_text())
    frontier = selection["frontier"]
    horizons = design["horizon_grid"]
    if (sorted(r["horizon"] for r in frontier) != horizons
            or any(r["episodes"] != 24 or r["incomplete"] for r in frontier)
            or selection["test_outcomes_used"] or selection["latency_used"]):
        raise ValueError("Incomplete or non-development Scout fixed baseline selection")
    best = min(frontier, key=lambda r: (-r["successes"], r["mean_restricted_settle_s"],
                                        r["mean_execution_cost"], r["horizon"]))
    if best["horizon"] != selection["selected_horizon"]:
        raise ValueError("Scout fixed horizon disagrees with development ranking")
    cheapest = min(frontier, key=lambda r: (r["mean_execution_cost"], r["horizon"]))
    return design, dict(horizon=best["horizon"], cost_minimizing_horizon=cheapest["horizon"], development_starts=24,
                        development_episodes=selection["development_episodes"],
                        candidates=len(horizons), retuned_for_guarded_executor=False)


def effect(array):
    # Each row pairs PACES and the fixed baseline on a single initial state.
    totals = array.sum(axis=-3)
    return 100 * (totals[..., 0, :] / totals[..., 1, :] - 1)


def paired(rows, cases, resamples):
    pairs = np.array([[[float(rows[i, m][k]) for k in ("restricted_settle_s", "execution_cost")]
                       for m in ("paces", "fixed")] for i in cases])
    point = effect(pairs)
    lo, hi = np.percentile(effect(pairs[resamples]), [2.5, 97.5], axis=0)

    def subset(key):
        levels = sorted({c[key] for c in cases.values()})
        return {str(level): effect(pairs[[c[key] == level for c in cases.values()]]).tolist()
                for level in levels}

    return dict(settle_vs_fixed_pct_ci95=[point[0], lo[0], hi[0]],
                cost_vs_fixed_pct_ci95=[point[1], lo[1], hi[1]],
                effect_by_distance=subset("distance"), effect_by_turn=subset("side"),
                effect_by_initial_speed=subset("speed_mps"), effect_by_stratum=subset("stratum"),
                starts_settling_faster=int(np.sum(pairs[:, 0, 0] < pairs[:, 1, 0])))


def group(episodes, summaries, budget, order, cases, selection, resamples):
    selected = [r for r in episodes if int(r["budget_ms"]) == budget and r["order"] == order]
    rows = {(r["case_id"], r["method"]): r for r in selected}
    if len(rows) != len(selected) or set(rows) != set(product(cases, METHODS)):
        raise ValueError("Incomplete or duplicate Scout start/method pair")
    for (case, method), r in rows.items():
        c = cases[case]
        if (r["split"] != "test" or r["completed"] != "True" or r["execution_cost_penalized"] != "False"
                or r["stratum"] != c["stratum"] or r["side"] != c["side"] or r["distance"] != c["distance"]
                or float(r["initial_speed_mps"]) != c["speed_mps"]
                or (method == "fixed" and int(r["horizon"]) != selection["horizon"])):
            raise ValueError(f"Scout case mismatch at {case}/{method}")
    stats = {}
    for method in METHODS:
        summary, = (r for r in summaries if r["order"] == order and int(r["budget_ms"]) == budget
                    and r["method"] == method)
        observed = [rows[i, method] for i in cases]
        n = len(observed)
        settling = sum(float(r["restricted_settle_s"]) for r in observed) / n
        cost = sum(float(r["execution_cost"]) for r in observed) / n
        successes = sum(r["success"] == "True" for r in observed)
        if (not isclose(settling, float(summary["mean_restricted_settle_s"])) or
                not isclose(cost, float(summary["mean_execution_cost"])) or
                successes != int(summary["successes"]) or n != int(summary["episodes"])):
            raise ValueError("Scout aggregate and per-start records differ")
        stats[method] = dict(p95_ms=float(summary["service_p95_ms"]), successes=successes, episodes=n,
                             settle_s=settling, cost=cost, on_time=int(summary["on_time"]),
                             scheduled=int(summary["scheduled_releases"]))
    return dict(order=order, budget_ms=budget, methods=stats, **paired(rows, cases, resamples))


def collect(root: Path) -> dict:
    fixed = root / "experiments/scout_fixed_mpc/data"
    guard = root / "experiments/scout_execution_guard/data"
    design, selection = fixed_choice(fixed)
    cases = {c["case_id"]: c for c in sorted(design["cases"], key=lambda c: c["case_id"]) if c["split"] == "test"}
    strata = [c["stratum"] for c in cases.values()]
    if len(cases) != 48 or sorted(Counter(strata).values()) != [4] * 12:
        raise ValueError("Scout requires four paired starts from each of twelve strata")
    # Resample entire starts within design strata; use the same draws for every order and budget.
    rng = np.random.default_rng(SEED)
    resamples = np.concatenate([rng.choice(np.flatnonzero(np.asarray(strata) == s), size=(DRAWS, 4))
                                for s in sorted(set(strata))], axis=1)
    groups = []
    identity = {}
    for phase in ("immediate", "measured"):
        source = guard / phase
        audit = json.loads((source / "same_input_check.json").read_text())
        verification = json.loads((source / "verification.json").read_text())
        protocol = json.loads((source / "protocol.json").read_text())
        if (not audit["passed"] or not audit["complete_audit"] or audit["failures"]
                or audit["status_counts"] != {"matched_plans": audit["audited_requests"]}
                or not verification["passed"] or verification["failures"]
                or protocol["archive_sha256"] != audit["archive_sha256"]
                or protocol["archive_sha256"] != verification["archive_sha256"]
                or protocol["fixed_horizon"] != selection["horizon"]):
            raise ValueError(f"Invalid Scout source verification in {phase}")
        identity[phase] = audit["audited_requests"]
        episodes = read_rows(source / "report/per_episode.csv")
        summaries = read_rows(source / "report/summary.csv")
        expected = [("primary", 0)] if phase == "immediate" else list(product(ORDERS, BUDGETS))
        if len(episodes) != len(expected)*len(cases)*len(METHODS) or len(summaries) != len(expected)*len(METHODS):
            raise ValueError("Unexpected Scout episode census")
        phase_groups = [group(episodes, summaries, budget, order, cases, selection, resamples)
                        for order, budget in expected]
        if phase == "immediate":
            immediate, = phase_groups
            paths = json.loads((source / "immediate_execution_check.json").read_text())
            if not paths["passed"] or paths["matched_pairs"] != 48 or paths["maximum_numerical_difference"] != 0:
                raise ValueError("Immediate Scout execution identity incomplete")
        else:
            groups = phase_groups
    return dict(selection=selection, distinct_test_starts=len(cases), groups=groups, immediate=immediate,
                same_input_requests=identity,
                uncertainty=f"Exploratory paired start bootstrap within each of 12 design strata; {DRAWS} draws, seed {SEED}.",
                subgroup_effect_fields=["mean_restricted_settle_change_pct", "mean_full_episode_cost_change_pct"])
