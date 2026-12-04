"""Audit historical ranking and a labeled synthetic cancellation family locally.

No native optimizer, robot simulation, timing experiment, or remote call runs.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, Inexact, localcontext
from fractions import Fraction
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np

from experiments.nonlinear_screen import bounds
from experiments.nonlinear_screen.controller import search as guarded_search, MARGIN
from experiments.numerical_certification.search import search as verified_search
from experiments.strict_latency.interval_bounds import IntervalBounds
from experiments.theory_audit import preview_study
from tests.test_verified_interval_bounds import exact_dual, exact_primal, f


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OFFSETS = (0., 100., 1e8, 1e12, 1e14, 1e15, 1e16)
DELTAS = (2., 4., 6.)
PRICES = (0., .25, 1.)
FIELDS = ("A", "B", "d", "x0", "goal", "q", "r", "qf", "umin", "umax")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model(offset, delta, price):
    return bounds.LocalQuadraticModel(np.ones((2, 1, 1)), np.zeros((2, 1, 1)),
                                     np.array([[delta], [-delta]]), np.array([offset]), np.array([offset]),
                                     np.ones(1), np.ones(1), np.ones(1), -np.ones(1), np.ones(1), price)


class AnalyticPool:
    """Unique u=0 minimizer for B=0, priced by the unchanged production code."""

    def solve(self, problem, horizon):
        require(np.all(problem.B == 0.) and np.all(problem.r > 0.)
                and np.all(problem.umin <= 0.) and np.all(problem.umax >= 0.),
                "The analytic candidate adapter requires independent, zero-feasible controls")
        controls = np.zeros((horizon, len(problem.r)))
        states = bounds.rollout(problem, controls)
        return dict(status=0, J=bounds.primal_cost(problem, states, controls), controls=controls,
                    raw_controls=controls.copy(), states=states, iterations=0, residuals=None,
                    solver="analytic B=0, positive-control-weight minimizer; not acados")


class AnalyticProposals:
    """Actual zero-control proposals; the verified search ignores float bounds."""

    def __init__(self):
        self._cache_model = None
        self._free_cache = {}

    def evaluate(self, problem, horizons, face_passes=0):
        self._cache_model = problem
        self._free_cache = {}
        values = []
        for horizon in horizons:
            candidate = AnalyticPool().solve(problem, horizon)
            controls, cost = candidate["controls"], candidate["J"]
            self._free_cache[horizon] = cost, cost, controls
            witness = bounds.adjoint_witness(problem, candidate["states"])
            values.append(bounds.horizon_dual(problem, horizon, witness))
        return {"values": bounds.guarded(values)}


def clean(value):
    """Exclude only instrumentation clocks; retain numerical search decisions."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()
                if not str(k).endswith("_ns") and k != "solver_time_s"}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def describe(result):
    return dict(horizon=result.horizon, objective=result.solution["J"],
                controls=result.solution["controls"].tolist(), trace=clean(result.trace))


def interval_record(value):
    require(value.usable and np.isfinite([value.lower, value.upper]).all(), value.reason)
    return dict(lower=value.lower, upper=value.upper, reason=value.reason, usable=value.usable,
                lower_hex=value.lower.hex(), upper_hex=value.upper.hex())


def synthetic(engine):
    records, rows = [], []
    for index, (offset, delta, price) in enumerate(itertools.product(OFFSETS, DELTAS, PRICES)):
        problem = model(offset, delta, price)
        candidates = {h: AnalyticPool().solve(problem, h) for h in (1, 2)}
        exact_costs = {h: exact_primal(problem, candidates[h]["controls"]) for h in (1, 2)}
        truth = min(exact_costs, key=lambda h: (exact_costs[h], h))
        witness = bounds.adjoint_witness(problem, candidates[1]["states"])
        exact_bound = exact_dual(problem, witness)
        require(exact_bound == exact_costs[1], "The horizon-1 witness is not exact-optimal")
        float_bound = bounds.horizon_dual(problem, 1, witness)
        guarded_bound = float(bounds.guarded([float_bound])[0])
        bound = engine.bind(problem)
        enclosed = bound.lower(problem, witness, horizon=1)
        uppers = {h: bound.upper(problem, candidates[h]["controls"]) for h in (1, 2)}
        require(f(enclosed.lower) <= exact_bound <= f(enclosed.upper), "Exact dual outside interval")
        require(all(f(uppers[h].lower) <= exact_costs[h] <= f(uppers[h].upper) for h in (1, 2)),
                "Exact feasible cost outside interval")
        old_full = guarded_search(problem, AnalyticPool(), (1, 2), 2, "full", np.zeros((1, 1)))
        old_paces = guarded_search(problem, AnalyticPool(), (1, 2), 2, "paces", np.zeros((1, 1)))
        new_full = verified_search(problem, AnalyticPool(), (1, 2), 2, "full", np.zeros((1, 1)),
                                   verifier=bound)
        new_paces = verified_search(problem, AnalyticPool(), (1, 2), 2, "paces", np.zeros((1, 1)),
                                    AnalyticProposals(), verifier=bound, lookahead_seed=2)
        require(old_full.horizon == truth, "Native full ranking is not the exact ranking in this diagnostic")
        require(new_full.horizon == new_paces.horizon
                and new_full.trace["selected_upper_score"] == new_paces.trace["selected_upper_score"]
                and np.array_equal(new_full.solution["controls"], new_paces.solution["controls"]),
                "Verified search differs from its own exhaustive upper-score reference")
        require(enclosed.lower <= uppers[2].upper, "Interval unexpectedly separates these costs")
        arrays = {name: dict(shape=list(getattr(problem, name).shape),
                            hex=[float(v).hex() for v in getattr(problem, name).ravel()]) for name in FIELDS}
        encoded = dict(arrays=arrays, price_hex=price.hex())
        model_hash = hashlib.sha256(json.dumps(encoded, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        record = dict(case_id=index, role="synthetic_arithmetic_stress_not_robot_or_native_QP_trial",
                      offset=offset, delta=delta, price=price, model_sha256=model_hash, represented_model=encoded,
                      exact_optimal_horizon=truth, exact_costs={str(h): str(c) for h, c in exact_costs.items()},
                      original_margin_constants=dict(dual_relative=1e-10, search_relative=MARGIN),
                      witness=witness.tolist(), witness_hex=[float(v).hex() for v in witness.ravel()],
                      exact_dual=str(exact_bound), float_dual=float_bound, guarded_dual=guarded_bound,
                      guard_is_exact_lower=f(guarded_bound) <= exact_bound,
                      same_witness_interval=interval_record(enclosed),
                      feasible_cost_intervals={str(h): interval_record(value) for h, value in uppers.items()},
                      interval_excludes_horizon1_after_horizon2=enclosed.lower > uppers[2].upper,
                      guarded_full=describe(old_full), guarded_paces=describe(old_paces),
                      verified_upper_score_full=describe(new_full), verified_upper_score_paces=describe(new_paces),
                      guarded_pruned_exact_winner=truth in old_paces.trace["excluded"],
                      guarded_matches_native_full=old_paces.horizon == old_full.horizon,
                      exact_selected_cost_gap=str(exact_costs[old_paces.horizon] - exact_costs[truth]),
                      strictly_suboptimal_selection=exact_costs[old_paces.horizon] > exact_costs[truth],
                      controls_note="Every returned scalar control is zero; unequal horizons change queue length, not shared-prefix values.")
        records.append(record)
        rows.append({k: record[k] for k in ("case_id", "offset", "delta", "price", "model_sha256",
                     "exact_optimal_horizon", "exact_dual", "float_dual", "guarded_dual", "guard_is_exact_lower",
                     "guarded_pruned_exact_winner", "guarded_matches_native_full", "exact_selected_cost_gap")}
                    | dict(guarded_full_horizon=old_full.horizon, guarded_paces_horizon=old_paces.horizon,
                           interval_lower=enclosed.lower, interval_upper=enclosed.upper,
                           verified_full_horizon=new_full.horizon, verified_paces_horizon=new_paces.horizon,
                           interval_excludes_horizon1_after_horizon2=enclosed.lower > uppers[2].upper))
    return records, rows


def archived():
    with localcontext() as context:
        context.prec = 80
        context.traps[Inexact] = True
        records = preview_study.scaling(ROOT / "experiments")
    mismatches = [r for r in records if r["T_full"] != r["guarded_T_full"]]
    require(len(records) == 1152 and len(mismatches) == 73
            and all(Decimal(r["w"]) == 0 for r in mismatches), "Historical ranking census changed")
    expected = json.loads((ROOT / "experiments/theory_audit/preview_results.json").read_text())["scaling"]
    aggregate = preview_study.totals(records)
    require(aggregate == expected, "Historical exact-decimal diagnostic changed")
    return dict(settings=1152, zero_price_settings=288, decimal_vs_binary64_rank_changes=len(mismatches),
                guarded_vs_binary64_full_mismatches=0,
                arithmetic="Decimal addition of already rounded archived components versus binary64 addition; neither is exact original-model reconstruction",
                scope="The existing guarded replay checks equality to binary64 exhaustive ranking in all settings. The 73 ranking differences are not evidence of guard mispruning.",
                aggregate=aggregate), records


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def latex(report):
    cases = report["synthetic_cases"]
    shown = next((r for r in cases if (r["offset"], r["delta"], r["price"]) == (1e16, 2., .25)), None)
    require(shown is not None, "Missing declared illustrative case")
    lo = shown["same_witness_interval"]
    lines = [r"% Synthetic scalar cancellation example; not a historical robot input or native-QP trial.",
             r"\begin{table}[ht]\centering\small",
             r"\caption{Synthetic binary64 arithmetic boundary.}",
             r"\label{tab:synthetic-rounding}",
             r"\begin{tabular}{@{}lr@{}}\toprule Quantity & Value\\\midrule",
             f"Exact $J^*(1)$ / $J^*(2)$ & {float(Fraction(shown['exact_costs']['1'])):.2f} / {float(Fraction(shown['exact_costs']['2'])):.2f}" + r"\\",
             f"Exact horizon-1 dual & {shown['exact_dual']}" + r"\\",
             f"Binary64 dual / guarded lower & {shown['float_dual']:.12f} / {shown['guarded_dual']:.12f}" + r"\\",
             f"Same-witness interval (rounded display) & [{lo['lower']:.3f}, {lo['upper']:.3f}]" + r"\\",
             f"Legacy Full / PACES horizon & {shown['guarded_full']['horizon']} / {shown['guarded_paces']['horizon']}" + r"\\",
             f"Verified Full / PACES horizon & {shown['verified_upper_score_full']['horizon']} / {shown['verified_upper_score_paces']['horizon']}" + r"\\",
             r"\bottomrule\end{tabular}",
             r"\par\vspace{3pt}\begin{minipage}{.98\linewidth}\footnotesize",
             r"Both candidates have the unique control $u=0$. The legacy guards are unchanged.",
             r"The constructed model has $x_0=g=10^{16}$, $A=1$, $B=0$, offsets $(2,-2)$, unit diagonal weights, $u\in[-1,1]$, and time price $1/4$. It tests arithmetic cancellation far outside the robot operating envelope. The candidate solver is analytic, while the search, guard and interval routines are production implementations. Verified search is compared against its own feasible-upper-score reference. Zero controls agree on their shared prefix; only queue length changes. The 73 archived near-tie cases are a separate decimal-versus-binary64 ranking diagnostic and showed no guarded-versus-native-full mismatch.",
             r"\end{minipage}\end{table}"]
    return "\n".join(lines) + "\n"


def run():
    source_names = ["experiments/paper_followup_20261122/rounding_case.py",
                    "experiments/paper_followup_20261122/rounding_README.md",
                    "experiments/theory_audit/preview_study.py", "experiments/theory_audit/preview_results.json",
                    "experiments/scaling/study.py", "experiments/scaling/prefix_lqr.py",
                    "experiments/scaling/data/design.csv", "experiments/scaling/data/traces.csv.gz",
                    "experiments/nonlinear_screen/bounds.py", "experiments/nonlinear_screen/controller.py",
                    "experiments/numerical_certification/search.py",
                    "experiments/strict_latency/interval_bounds.py", "experiments/strict_latency/interval_bounds.c",
                    "tests/test_verified_interval_bounds.py"]
    history, ranks = archived()
    engine = IntervalBounds(ROOT / "build/paper-followup-rounding")
    records, rows = synthetic(engine)
    report = dict(schema=1, source_sha256={name: digest(ROOT / name) for name in source_names},
                  protocol=dict(offsets=list(OFFSETS), deltas=list(DELTAS), prices=list(PRICES), total_cases=63,
                                source="Protocol fixed in rounding_README.md before execution; no adaptive search",
                                numerical_reference="Legacy native objective then horizon; verified feasible upper endpoint then horizon; reported separately",
                                simulation=False, remote_execution=False, native_QP_solver=False),
                  interval_build=engine.metadata, numpy_version=np.__version__, archived_ranking=history,
                  synthetic_summary=dict(cases=len(records),
                    guarded_lower_not_a_lower_bound=sum(not r["guard_is_exact_lower"] for r in records),
                    guarded_pruned_exact_winner=sum(r["guarded_pruned_exact_winner"] for r in records),
                    guarded_vs_native_full_mismatches=sum(not r["guarded_matches_native_full"] for r in records),
                    strictly_suboptimal_selections=sum(r["strictly_suboptimal_selection"] for r in records),
                    tie_rule_only_mismatches=sum(not r["guarded_matches_native_full"] and not r["strictly_suboptimal_selection"] for r in records),
                    verified_vs_own_full_mismatches=0, interval_failed_containment=0), synthetic_cases=records)
    return report, {"rounding_cases.csv": csv_text(rows), "rounding_archived.csv": csv_text(ranks),
                    "rounding_table.tex": latex(report),
                    "rounding_summary.json": json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    report, outputs = run()
    for name, text in outputs.items():
        path = HERE / "data" / name
        if arguments.check:
            require(path.read_text() == text, f"Recomputed artifact differs: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    print(json.dumps(dict(checked=arguments.check, archived=report["archived_ranking"],
                         synthetic=report["synthetic_summary"]), indent=2))


if __name__ == "__main__":
    main()
