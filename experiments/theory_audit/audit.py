"""Independent exact-arithmetic checks of the prefix and one-stage preview claims."""

import argparse
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from math import ceil
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reproduction.budgeted_search import search_budgeted
from reproduction.prefix_lqr import Stage, search


def exact_stop(free, arrival, first, w, preview=False):
    """None denotes an infeasible arrival. Exact equality keeps the shorter incumbent."""
    last = len(arrival) - 1
    incumbent = None
    for t in range(first, last + 1):
        if arrival[t] is not None and (incumbent is None or arrival[t] < incumbent):
            incumbent = arrival[t]
        if incumbent is not None and (t == last or free[t + int(preview)] + w * (t + 1) >= incumbent):
            return t
    return last


def enumerate_systems():
    # Enumerate all action sequences, including those that fail a horizon-dependent
    # terminal constraint. Controls are always available for the next running stage.
    checks = {
        "systems": 0,
        "feasible_systems": 0,
        "stopping_lag_checks": 0,
        "remaining_read_checks": 0,
        "remaining_read_equalities": 0,
        "suffix_checks": 0,
        "tied_optima": 0,
        "infeasible_candidate_horizons": 0,
        "preview_saves_zero": 0,
        "preview_saves_one": 0,
    }
    for seed in range(128):
        rng = random.Random(seed)
        nstates, cap, first = 3, 6, 1 + seed % 3
        w = Fraction(seed % 4, 3)
        edges = [
            [
                [(rng.randrange(nstates), Fraction(rng.randrange(6), 2)) for _ in range(2)]
                for _ in range(nstates)
            ]
            for _ in range(cap)
        ]
        terminals = [
            [None if rng.randrange(5) == 0 else Fraction(rng.randrange(18), 2) for _ in range(nstates)]
            for _ in range(cap)
        ]
        free, arrival = [Fraction(0)], [None]
        for t in range(1, cap + 1):
            prefix_costs, endpoint_costs = [], []
            for actions in product(range(2), repeat=t):
                state, running = 0, Fraction(0)
                for k, a in enumerate(actions):
                    state, cost = edges[k][state][a]
                    running += cost
                prefix_costs.append(running)
                if (terminal := terminals[t - 1][state]) is not None:
                    endpoint_costs.append(running + terminal + w * t)
            free.append(min(prefix_costs))
            arrival.append(min(endpoint_costs) if endpoint_costs else None)
        feasible = [t for t in range(first, cap + 1) if arrival[t] is not None]
        checks["systems"] += 1
        checks["infeasible_candidate_horizons"] += cap - first + 1 - len(feasible)
        if not feasible:
            continue
        checks["feasible_systems"] += 1
        optimum = min(feasible, key=lambda t: arrival[t])
        checks["tied_optima"] += sum(arrival[t] == arrival[optimum] for t in feasible) > 1
        old = exact_stop(free, arrival, first, w)
        new = exact_stop(free, arrival, first, w, preview=True)
        if w > 0:
            for t in range(first, min(old, cap-1) + 1):
                seen = [j for j in arrival[first:t+1] if j is not None]
                if not seen:
                    continue
                gap = max(Fraction(0), min(seen) - free[t] - w*(t+1))
                upper = min(cap-t, ceil(gap/w))
                assert 0 <= old-t <= upper
                checks["remaining_read_checks"] += 1
                checks["remaining_read_equalities"] += old-t == upper
        assert optimum <= new <= old <= min(new + 1, cap)
        checks["preview_saves_one" if old - new else "preview_saves_zero"] += 1
        if w > 0:
            excess = arrival[optimum] - free[optimum] - w * optimum
            assert 0 <= old - optimum <= min(cap - optimum, max(0, ceil(excess / w) - 1))
            checks["stopping_lag_checks"] += 1
        for t in range(first, cap):
            unseen = [arrival[s] for s in feasible if s > t]
            prefix = [arrival[s] for s in feasible if s <= t]
            if not unseen or not prefix:
                continue
            lower = free[t] + w * (t + 1)
            preview_lower = free[t + 1] + w * (t + 1)
            assert lower <= preview_lower <= min(unseen)
            assert 0 <= min(prefix) - arrival[optimum] <= max(0, min(prefix) - preview_lower)
            checks["suffix_checks"] += 1
    assert (
        min(
            checks["preview_saves_one"],
            checks["preview_saves_zero"],
            checks["tied_optima"],
            checks["infeasible_candidate_horizons"],
        )
        > 0
    )
    return checks


def boundaries():
    # With vanishing running costs, vary the constant penalty at the first
    # admissible arrival to attain each rounding and cap case in the lag formula.
    lag_cases = 0
    for cap, first, w, e in product(
        (3, 8),
        (1, 3),
        (Fraction(1, 3), Fraction(1)),
        map(Fraction, ("0", "1/3", "1/2", "1", "2", "7/3", "10")),
    ):
        free = [Fraction(0)] * (cap + 1)
        incumbent = w * first + e
        arrival = [None] + [w * t + (e if t == first else incumbent + 1) for t in range(1, cap + 1)]
        K = exact_stop(free, arrival, first, w)
        assert K - first == min(cap - first, max(0, ceil(e / w) - 1))
        lag_cases += 1
    # Same observed first stage: x1=u0, l0=1+u0², phi1=4, w=1.
    # t=1, U1=6 and b1=1. All future stages charge u². Zero and ten
    # terminal penalties have the same observed prefix but different optima.
    first, price, b, U = 1, 1, 1, 6
    L = b + (first + 1) * price
    low, high = [U, b + 2, b + 3], [U, b + 2 + 10, b + 3 + 10]
    assert min(low) == L and min(high) == U and U - min(low) == U - L and U - min(high) == 0
    # Constant state penalty 2 is incurred at the second running stage.
    # Knowing this penalty before querying its dynamics advances the stop by 1.
    free = [0, 0, 2, 2]
    arrival = [None, 3, 4, 5]
    assert exact_stop(free, arrival, 1, 1) == 2 and exact_stop(free, arrival, 1, 1, True) == 1
    # On an exact tie, the mathematical certificate can close before the
    # strict numerical guard: b=0, w=1, T*=1, phi1=2, all later phi=8.
    stages = [
        Stage(
            np.eye(1),
            np.zeros((1, 1)),
            np.zeros(1),
            np.zeros((1, 1)),
            np.zeros(1),
            np.zeros((1, 1)),
            np.array([2.0 if k == 0 else 4.0]),
            np.eye(1),
        )
        for k in range(5)
    ]
    exact_K = exact_stop([0] * 6, [None, 3, 10, 11, 12, 13], 1, 1)
    actual = search(np.zeros(1), stages, 1, 1.0)
    assert (actual.horizon, exact_K, actual.scanned) == (1, 2, 3)
    # Scalar controls, running |u|, zero terminal and w=1. Feasible controls
    # (3) and (1,0) give loose upper estimates at the two inspected horizons.
    true_values = [1, 2, 3]
    evaluated_upper = [len(u) + sum(map(abs, u)) for u in [(3,), (1, 0)]]
    suffix_bound = 3
    assert suffix_bound >= min(evaluated_upper) > min(true_values)
    # With one unseen stage (T=2), break one premise at a time. The purported
    # certificate based on T=1 closes early in all three cases.
    invalid_examples = {}
    for name, first_running, extended_first_running, next_running, next_terminal in (
        ("negative_running_stage", 0, 0, -3, 0),
        ("negative_terminal_penalty", 0, 0, 0, -3),
        ("horizon_dependent_first_stage", 8, 0, 0, 0),
    ):
        incumbent, claimed_lower = 1 + first_running, 2 + first_running
        longer = 2 + extended_first_running + next_running + next_terminal
        assert longer < incumbent <= claimed_lower
        invalid_examples[name] = dict(
            incumbent=incumbent, invalid_bound=claimed_lower, longer_cost=longer
        )
    return dict(
        lag_bound_attained_cases=lag_cases,
        common_prefix=dict(
            incumbent=U,
            lower=L,
            cheap_suffix_optimum=min(low),
            costly_suffix_optimum=min(high),
            worst_regret=U - L,
        ),
        one_stage_preview_example=dict(earliest_optimum=1, original_stop=2, preview_stop=1),
        guard_equality=dict(
            earliest_optimum=actual.horizon, exact_stop=exact_K, guarded_stop=actual.scanned
        ),
        approximate_prefix_example=dict(
            true_values=true_values,
            feasible_upper=evaluated_upper,
            suffix_bound=suffix_bound,
            actual_global_gap=2,
        ),
        missing_assumption_counterexamples=invalid_examples,
    )


def make_stages(rng):
    # The third state evolves autonomously. B has rank at most one and H/C can
    # be rectangular or empty. One control whitening factor is nondiagonal.
    stages = []
    for k in range(7):
        A = np.eye(3) * 0.8 + rng.normal(scale=0.1, size=(3, 3))
        A[2, :2] = 0.0
        B = np.outer(np.r_[rng.normal(size=2), 0.0], rng.normal(size=2))
        H = rng.normal(size=((k % 3), 3))
        C = rng.normal(size=(((k + 1) % 4), 3))
        D = np.array([[1.0, 0.22], [-0.1, 1.1]])
        stages.append(
            Stage(A, B, rng.normal(size=3), H, rng.normal(size=len(H)), C, rng.normal(size=len(C)), D)
        )
    return stages


def condensed_oracle(x0, stages):
    # Express each state as an affine function of *all* controls; there is no
    # Riccati or QR stage recursion in this reference. Keep the total width fixed
    # for clarity as the examples are deliberately small.
    n, m, cap = len(x0), stages[0].B.shape[1], len(stages)
    width = m * cap
    x, dx = x0.copy(), np.zeros((n, width))
    matrices, offsets = [], []
    free, endpoints, previews, qr_previews, costs_from_stage = [0.0], [0.0], [], [], []

    def min_residual(M, v):
        mat, rhs = np.vstack(M), np.concatenate(v)
        u = np.linalg.lstsq(mat, -rhs, rcond=None)[0]
        err = mat @ u + rhs
        return 0.5 * float(err @ err)

    for k, s in enumerate(stages):
        if len(s.H):
            matrices.append(s.H @ dx)
            offsets.append(s.H @ x - s.y)
        preview = min_residual(matrices, offsets) if matrices else 0.0
        previews.append(preview)
        if k:
            # Stop after the previous dynamics. Use the next running state cost as
            # a terminal query on that prefix. Its A, B, offset and D are unavailable.
            previous = [*stages[: k - 1], replace(stages[k - 1], C=s.H, d=s.y)]
            qr_previews.append(search(x0, previous, k, 0.0, stopping="off").cost)
        else:
            residual = s.H @ x0 - s.y
            qr_previews.append(0.5 * float(residual @ residual))
        # Only the next running residual Hx-y has been inspected at this point.
        # The new input can be zero. Its propagation and its terminal are unseen.
        controls = np.zeros((m, width))
        controls[:, m * k : m * (k + 1)] = np.eye(m)
        matrices.append(s.Lr @ controls)
        offsets.append(np.zeros(m))
        free.append(min_residual(matrices, offsets))
        x, dx = s.A @ x + s.a, s.A @ dx + s.B @ controls
        endpoints.append(min_residual([*matrices, s.C @ dx], [*offsets, s.C @ x - s.d]))
        observed = search(x0, stages[: k + 1], k + 1, 0.0, stopping="off")
        costs_from_stage.append((observed.prefix_cost, observed.cost))
    return (
        np.array(free),
        np.array(endpoints),
        np.array(previews),
        np.array(qr_previews),
        np.array(costs_from_stage),
    )


def check_guarded_preview(x0, stages, free, endpoints, first, w):
    requests = []
    previews = []

    def request_stages():
        for k, stage in enumerate(stages):
            requests.append(k)
            yield stage

    def next_cost(t):
        assert len(requests) == t and requests[-1] == t - 1
        previews.append(t)
        if t == len(stages):
            return None
        return stages[t].H, stages[t].y

    result = search(x0, request_stages(), first, w, next_state_cost=next_cost)
    expected = len(stages)
    incumbent = np.inf
    costs = endpoints + w * np.arange(len(stages) + 1)
    for t in range(first, len(stages)):
        incumbent = min(incumbent, costs[t])
        suffix_lower_bound = free[t + 1] + w * (t + 1)
        guard = 1e-11 * max(1.0, abs(incumbent), abs(suffix_lower_bound))
        if suffix_lower_bound > incumbent + guard:
            expected = t
            break
    assert result.horizon == first + int(np.argmin(costs[first:]))
    np.testing.assert_allclose(result.cost, min(costs[first:]), atol=1e-9, rtol=0)
    assert result.scanned == expected and requests == list(range(expected))
    assert all(t <= expected for t in previews)
    info_stage = expected + int(expected in previews and expected < len(stages))
    expected_bound = free[info_stage] + w * (expected + 1)
    np.testing.assert_allclose(result.future_lower_bound, expected_bound, atol=1e-9, rtol=0)
    if expected < len(stages):
        assert result.future_lower_bound <= min(costs[expected + 1 :]) + 1e-9
    return expected


def dense_check():
    errors = dict(
        preview_vs_free=0.0, qr_preview_vs_dense=0.0, prefix_vs_dense=0.0, endpoint_vs_dense=0.0
    )
    budgets = stages_checked = 0
    preview_stops = {"same": 0, "one_earlier": 0}
    w = 0.2
    for seed in range(12):
        rng = np.random.default_rng(311 + seed)
        x0 = rng.normal(size=3)
        stages = make_stages(rng)
        free, endpoints, previews, qr_previews, stage_search = condensed_oracle(x0, stages)
        cap = len(stages)
        for name, delta in (
            ("preview_vs_free", previews - free[1:]),
            ("qr_preview_vs_dense", qr_previews - free[1:]),
            ("prefix_vs_dense", stage_search[:, 0] - free[1:]),
            ("endpoint_vs_dense", stage_search[:, 1] - endpoints[1:]),
        ):
            errors[name] = max(errors[name], float(np.max(abs(delta))))
        costs = endpoints + w * np.arange(cap + 1)
        optimum = min(costs[2:])
        original = search(x0, stages, 2, w)
        preview_stop = check_guarded_preview(x0, stages, free, endpoints, 2, w)
        saving = original.scanned - preview_stop
        assert saving in (0, 1)
        preview_stops["one_earlier" if saving else "same"] += 1
        for budget in range(2, cap + 1):
            r = search_budgeted(x0, iter(stages), 2, cap, w, budget)
            assert r.scanned <= budget and r.lower_bound - 1e-9 <= optimum <= r.cost + 1e-9
            budgets += 1
        stages_checked += cap
    assert max(errors.values()) < 1e-9
    return dict(
        systems=12,
        endpoints=stages_checked,
        budget_intervals_checked=budgets,
        guarded_preview_stops=preview_stops,
        max_abs_errors=errors,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write a fresh JSON report, in addition to stdout")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python's -O flag to enable checks")
    result = dict(
        exact_enumeration=enumerate_systems(), boundary_examples=boundaries(), dense_affine=dense_check()
    )
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
