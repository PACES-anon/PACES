"""Exact, offline checks for a supplied rational affine quadratic model.

Each stage carries the terminal residual for the endpoint just after that stage.
Controls are free and all terminal targets are soft quadratic penalties.
D is the positive diagonal of the input factor. All entries must be integers or
Fractions. For an unseen suffix the certificate assumes shared prefix dynamics,
nonnegative running and terminal costs, and the same nonnegative time price.
Run this file directly for worked examples.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from operator import index
import json


def rational(value):
    if not isinstance(value, (int, F)):
        raise TypeError("supply integers or fractions.Fraction values")
    return F(value)


def vector(values, size):
    if len(values) != size:
        raise ValueError("incompatible vector size")
    return tuple(rational(value) for value in values)


def matrix(rows, height, width):
    if len(rows) != height:
        raise ValueError("incompatible matrix height")
    return tuple(vector(row, width) for row in rows)


def dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), F(0))


def norm_cost(v):
    return dot(v, v) / 2


def transpose_product(rows, v, width):
    return tuple(dot(tuple(row[j] for row in rows), v) for j in range(width))


@dataclass(frozen=True)
class Stage:
    A: tuple
    B: tuple
    a: tuple
    H: tuple
    y: tuple
    D: tuple
    C: tuple
    d: tuple

    def __post_init__(self):
        n, m = len(self.a), len(self.D)
        if n == 0 or m == 0:
            raise ValueError("positive state and input dimensions required")
        for name, size in (("a", n), ("D", m), ("y", len(self.y)), ("d", len(self.d))):
            object.__setattr__(self, name, vector(getattr(self, name), size))
        for name, height, width in (("A", n, n), ("B", n, m),
                                    ("H", len(self.y), n), ("C", len(self.d), n)):
            object.__setattr__(self, name, matrix(getattr(self, name), height, width))
        if any(entry <= 0 for entry in self.D):
            raise ValueError("positive diagonal input factors required")


def primal_cost(stages, initial, controls):
    """Cost of a feasible rollout, including terminal penalty, before time charge."""
    x = vector(initial, len(stages[0].a))
    cost = F(0)
    for stage, u in zip(stages, controls, strict=True):
        u = vector(u, len(stage.D))
        cost += norm_cost(tuple(dot(row, x)-y for row, y in zip(stage.H, stage.y)))
        cost += norm_cost(tuple(d*v for d, v in zip(stage.D, u)))
        x = tuple(dot(ar, x)+dot(br, u)+a for ar, br, a in zip(stage.A, stage.B, stage.a))
    last = stages[-1]
    return cost + norm_cost(tuple(dot(row, x)-d for row, d in zip(last.C, last.d)))


def dual_lower(stages, initial, multipliers, terminal=None):
    """Lower bound before time charge; omitting terminal gives a free-prefix bound.

    1/2 ||v||² >= lambda'v - 1/2 ||lambda||². Backward substitution of the
    affine dynamics and minimization of 1/2 ||D u||² + p'B u then leave
    -1/2 ||D^{-T} B' p||². The terminal residual uses the same inequality.
    """
    last = stages[-1]
    x = vector(initial, len(last.a))
    p = (F(0),)*len(x)
    constant = F(0)
    if terminal is not None:
        tau = vector(terminal, len(last.d))
        p = transpose_product(last.C, tau, len(x))
        constant -= dot(tau, last.d) + norm_cost(tau)
    for stage, lam in zip(reversed(stages), reversed(multipliers), strict=True):
        lam = vector(lam, len(stage.y))
        btp = transpose_product(stage.B, p, len(stage.D))
        penalty = norm_cost(tuple(b/d for b, d in zip(btp, stage.D)))
        constant += dot(p, stage.a)-dot(lam, stage.y)-norm_cost(lam)-penalty
        atp = transpose_product(stage.A, p, len(x))
        htl = transpose_product(stage.H, lam, len(x))
        p = tuple(a+b for a, b in zip(atp, htl))
    return dot(p, x)+constant


def assess(stages, x0, first, cap, price, chosen, actions, candidates, prefix_duals):
    """Certify a feasible horizon only when every competing region is resolved.

    candidates[t] is (running multipliers, terminal multiplier) at that endpoint.
    All bounds are reconstructed here; no solver-supplied cost is trusted.
    """
    first, cap, chosen = map(index, (first, cap, chosen))
    scanned = len(stages)
    if not 1 <= first <= chosen <= scanned <= cap:
        raise ValueError("expected first <= chosen <= inspected stages <= cap")
    price = rational(price)
    if price < 0 or any(len(s.a) != len(x0) for s in stages):
        raise ValueError("require nonnegative price and consistent state dimension")
    upper = chosen*price + primal_cost(stages[:chosen], x0, actions)
    lower = {}
    for t in range(first, scanned+1):
        lam, tau = candidates[t]
        if tau is None:
            raise ValueError("supply a terminal multiplier, including zeros when unused")
        lower[t] = t*price + dual_lower(stages[:t], x0, lam, tau)
    suffix = None
    global_lower = min(lower.values())
    if scanned < cap:
        free = dual_lower(stages, x0, prefix_duals)
        suffix = (scanned+1)*price + max(F(0), free)
        global_lower = min(global_lower, suffix)
    before = all(lower[t] > upper for t in lower if t < chosen)
    after = all(lower[t] >= upper for t in lower if t > chosen)
    return dict(horizon=chosen, feasible_upper=upper, global_lower=global_lower,
                suffix_lower=suffix, suffix_excluded=suffix is None or suffix >= upper,
                earlier_excluded=before, later_seen_excluded=after,
                earliest_certified=before and after and (suffix is None or suffix >= upper))


def examples():
    # x2 stays 1 for every command. Stage cost is 1/2 + 2u².
    # At steps 1 and 2 the terminal penalty targets unreachable x2=-1 and 0.
    def fixed_axis(target):
        return Stage(((1, 0), (0, 1)), ((1,), (0,)), (0, 0), ((0, 1),), (0,),
                     (2,), ((0, 1),), (target,))

    stages = [fixed_axis(d) for d in (-1, 0, 1)]
    x0 = (0, 1)
    residuals = [(1,)]*3
    candidates = {t: (residuals[:t], (tau,)) for t, tau in [(1, 2), (2, 1), (3, 0)]}
    def run(chosen, witness):
        return assess(stages, x0, 1, 4, 0, chosen, [(0,)]*chosen, witness, residuals)

    tied = run(2, candidates)
    wrong_tie = run(3, candidates)
    weak = run(2, {**candidates, 1: ([(0,)], (0,))})
    assert tied["earliest_certified"] and tied["global_lower"] == tied["feasible_upper"] == tied["suffix_lower"] == F(3, 2)
    assert not wrong_tie["earliest_certified"] and wrong_tie["global_lower"] == wrong_tie["feasible_upper"]
    assert weak["suffix_excluded"] and not weak["earliest_certified"] and weak["global_lower"] == 0

    # One nonzero affine offset and optimal nonzero input exercise the B' p term.
    step = Stage(((1,),), ((1,),), (F(1, 2),), ((2,),), (F(1, 2),), (2,), ((1,),), (0,))
    active = assess([step], (1,), 1, 1, F(1, 5), 1, [(F(-3, 10),)],
                    {1: ([(F(3, 2),)], (F(6, 5),))}, [])
    assert active["earliest_certified"] and active["global_lower"] == active["feasible_upper"] == F(89, 40)
    return dict(earliest_at_a_tie=tied, later_member_of_tie=wrong_tie,
                weak_earlier_evidence=weak, affine_controlled=active)


if __name__ == "__main__":
    print(json.dumps(examples(), default=str, indent=2))
