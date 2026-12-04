"""Weak-price positive and negative controls. Run from the repository root:

python -B -m experiments.certification_lag.weak_price_control > experiments/certification_lag/weak_price_control.csv

x' = x + 1 + u/10, x0 = 0. Stage cost is (q*x² + u²)/2; terminal
cost is 2*(x-2.1)². Prices are per discrete step. All caps truncate the
same model. Each CSV row compares the production QR scan with an exact
scalar backward recursion on all candidate horizons. Blank suffix fields
mean the prefix scan reached the cap and no horizon was left to certify.
"""

import csv
from fractions import Fraction
import sys

import numpy as np

from reproduction.prefix_lqr import Stage, search


CAPS = (10, 40, 120, 500)
PRICES = (Fraction(0), Fraction(1, 10**6))
TARGET = Fraction(21, 10)


def exact_values(q, terminal_weight):
    """Propagate V(x) = P*x²/2 + p*x + c backward one stage at a time."""
    P = Fraction(terminal_weight)
    p = -P * TARGET
    c = P * TARGET**2 / 2
    values = [c]
    for _ in range(max(CAPS)):
        denominator = 100 + P
        gradient = P + p
        c += P / 2 + p - gradient**2 / (2 * denominator)
        p = 100 * gradient / denominator
        P = q + 100 * P / denominator
        values.append(c)  # x0 = 0
    return values


def run_scan(stage, cap, price, stopping):
    requested = 0

    def stages():
        nonlocal requested
        for _ in range(cap):
            requested += 1
            yield stage

    result = search([0.0], stages(), 1, float(price), stopping=stopping)
    assert requested == result.scanned
    return result


def evaluate(q, price, cap, stage, base_costs, free_costs):
    costs = [base_costs[t] + t * price for t in range(cap + 1)]
    optimum = min(range(1, cap + 1), key=costs.__getitem__)
    assert optimum == 2
    full, time, prefix = [run_scan(stage, cap, price, rule)
                          for rule in ("off", "time", "prefix")]
    results = (full, time, prefix)
    assert all(result.horizon == optimum for result in results)
    assert full.scanned == time.scanned == cap
    assert prefix.scanned == (3 if q else cap)
    oracle = float(costs[optimum])
    error = max(abs(result.cost - oracle) for result in results)
    assert error < 1e-12

    k = prefix.scanned
    assert abs(prefix.prefix_cost - float(free_costs[k])) < 1e-10
    margin = slack = None
    if k < cap:
        bound = free_costs[k] + (k + 1) * price
        margin = bound - costs[optimum]
        slack = min(costs[k + 1:]) - bound
        assert margin > 0 and slack >= 0
    return dict(q=q, w=float(price), N=cap, T_full=full.horizon,
                T_time=time.horizon, T_prefix=prefix.horizon, T_oracle=optimum,
                K_full=full.scanned, K_time=time.scanned, K_prefix=k,
                J_oracle=oracle, J_full=full.cost, J_time=time.cost,
                J_prefix=prefix.cost, J_prefix_minus_oracle=prefix.cost - oracle,
                max_abs_J_error=error, prefix_unread=cap - k,
                suffix_bound_minus_incumbent=None if margin is None else float(margin),
                suffix_min_minus_bound=None if slack is None else float(slack))


def main():
    rows = []
    for q in (0, 1):
        stage = Stage(A=np.array([[1.0]]), B=np.array([[0.1]]), a=np.array([1.0]),
                      H=np.array([[np.sqrt(q)]]), y=np.array([0.0]),
                      C=np.array([[2.0]]), d=np.array([4.2]), Lr=np.array([[1.0]]))
        base_costs = exact_values(q, terminal_weight=4)
        free_costs = exact_values(q, terminal_weight=0)
        if q == 0:
            for t in range(1, max(CAPS) + 1):
                assert free_costs[t] == 0
                assert base_costs[t] == 2 * (t - TARGET)**2 / (1 + Fraction(t, 25))
        else:
            assert base_costs[2] <= Fraction(52, 100)  # zero-input feasible cost
            assert free_costs[3] >= Fraction(2, 1) / Fraction(102, 100)
        for price in PRICES:
            for cap in CAPS:
                rows.append(evaluate(q, price, cap, stage, base_costs, free_costs))

    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
