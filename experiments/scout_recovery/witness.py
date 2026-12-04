"""Independently certify three recovery horizon choices for the stored binary64 predictor."""

import argparse
from dataclasses import replace
from fractions import Fraction as F
import gzip
import json
import math
from pathlib import Path

import clarabel
import numpy as np

from experiments.adaptive_reach import gate
from experiments.adaptive_reach.closed_loop import tracking_state
from experiments.multistep_reach import common, scout


def select_requests(path):
    """Select by observation and prior status, independent of the new solver."""
    with gzip.open(path, "rt") as stream:
        records = [(ep, p) for ep in map(json.loads, stream) for p in ep["plans"]]
    failures = [(ep, p) for ep, p in records if p["status"] == "error"]

    def speed(record):
        return max(map(abs, record[1]["observation"][3:5]))

    return {
        "largest_measured_overspeed": max(failures, key=speed),
        "first_in_box_rejection": next(r for r in failures if speed(r) <= .75),
        "first_delivered_request": next(r for r in records if r[1]["status"] == "on_time"),
    }


def squared_cost(w, x):
    return sum(q*v*v for q, v in zip(w, x, strict=True)) / 2


def matvec(A, x):
    return [sum(a*v for a, v in zip(row, x, strict=True) if a) for row in A]


def minimum(w, c, box):
    """Exact minimum of w*x²/2 + c*x over an interval with optional infinite ends."""
    lo, hi = box
    if w:
        x = -c / w
        if lo is not None:
            x = max(x, lo)
        if hi is not None:
            x = min(x, hi)
    else:
        if not c:
            return 0
        x = lo if c > 0 else hi
        if x is None:
            raise ValueError("No finite dual bound")
    return w*x*x/2 + c*x


def boxes(lower, upper):
    return [(F(a) if np.isfinite(a) else None, F(b) if np.isfinite(b) else None)
            for a, b in zip(lower, upper, strict=True)]


class RationalModel:
    def __init__(self, case):
        self.case = case
        self.A = [list(map(F, row)) for row in case.A]
        self.B = [list(map(F, row)) for row in case.B]
        self.q, self.qf, self.r = [list(map(F, weights)) for weights in (case.q, case.qf, case.r)]
        self.x0 = list(map(F, case.x0))
        self.price = F(case.price)
        self.X, self.U = boxes(case.xmin, case.xmax), boxes(case.umin, case.umax)

    def feasible_cost(self, queue):
        # The rational witness may need an adjustment at an exactly active face.
        x = self.x0
        cost = self.price * len(queue)
        correction = F(0)
        for target in queue:
            controls = []
            for j, d in enumerate(target):
                v = x[2+j]
                h, g = self.B[2+j][j], self.B[4+j][j]
                lo = max(self.U[j][0], (self.X[2+j][0]-v)/h, (self.X[4+j][0]-v)/g)
                hi = min(self.U[j][1], (self.X[2+j][1]-v)/h, (self.X[4+j][1]-v)/g)
                if lo > hi:
                    raise ValueError("No one-step witness")
                a = min(hi, max(lo, (F(d)-v)/g))
                correction = max(correction, abs(v+g*a-F(d)))
                controls.append(a)
            cost += squared_cost(self.q, x) + squared_cost(self.r, controls)
            x = [a+b for a,b in zip(matvec(self.A,x), matvec(self.B,controls), strict=True)]
            for value,(lo,hi) in zip(x,self.X,strict=True):
                if (lo is not None and value < lo) or (hi is not None and value > hi):
                    raise ArithmeticError("Invalid rational primal trajectory")
        return cost+squared_cost(self.qf,x), correction

    def lower(self, t, tables):
        # The equality multipliers can be arbitrary. Floating-point values here
        # supply a witness; all costs, linear coefficients and box minima below
        # are evaluated as rational numbers for the exact stored dynamics.
        c = self.case
        P, linear, M, rhs, cones = tables.tables[t]
        rhs = rhs.copy()
        n = len(c.x0)
        rhs[:n] = c.A @ c.x0
        sol = clarabel.DefaultSolver(P, linear, M, rhs, cones, tables.options).solve()
        if str(sol.status) not in {"Solved", "AlmostSolved"}:
            raise ValueError(f"Missing dual witness at horizon {t}: {sol.status}")
        lam = [list(map(F, sol.z[k*n:(k+1)*n])) for k in range(t)]
        total = squared_cost(self.q,self.x0) + self.price*t
        total -= sum(a*b for a,b in zip(lam[0],matvec(self.A,self.x0),strict=True))
        AT, BT = list(zip(*self.A)), list(zip(*self.B))
        for k,y in enumerate(lam):
            coeff_u = matvec(BT, y)
            total += sum(minimum(r,-b,box) for r,b,box in zip(self.r,coeff_u,self.U,strict=True))
            final = k+1 == t
            nxt = [0]*n if final else matvec(AT,lam[k+1])
            weights = self.qf if final else self.q
            total += sum(minimum(q,a-b,box) for q,a,b,box in zip(weights,y,nxt,self.X,strict=True))
        return total


def verify(archive):
    from .planner import RecoveryPrepared

    template = next(c for c in scout.cases() if c.umax[0] == 1)
    planner = RecoveryPrepared(template, scout)
    tables = common.HorizonQPs(template)
    records = {}
    for label,(ep,req) in select_requests(archive).items():
        c = replace(template, x0=tracking_state(req["observation"]))
        result = planner.plan(c,"adaptive",gate=gate.enable)
        model = RationalModel(c)
        upper, correction = model.feasible_cost(result["queue"])
        lower = {t:model.lower(t,tables) for t in range(c.first,c.cap+1)}
        chosen = result["T"]
        rival = min((t for t in lower if t != chosen), key=lower.get)
        slack, gap = lower[rival]-upper, upper-lower[chosen]
        if slack <= 0 or gap < 0:
            raise ArithmeticError(f"Uncertified horizon for {label}: {float(slack)}, {float(gap)}")
        records[label] = dict(seed=ep["seed"],budget_ms=ep["budget_ms"],mode=ep["mode"],
                              release=req["cycle"],T=chosen,rival_T=rival,horizons_checked=len(lower),
                              feasible_upper=math.nextafter(float(upper),math.inf),
                              optimality_gap_upper=math.nextafter(float(gap),math.inf),
                              runner_up_gap_lower=math.nextafter(float(slack),-math.inf),
                              witness_target_change_mps_upper=math.nextafter(float(correction),math.inf)
                                if correction else 0.)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("experiments/adaptive_reach/closed_loop_data/episodes.jsonl.gz"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="Check the release identities and horizons against published certificates")
    args = parser.parse_args()
    result = verify(args.archive)
    if args.compare:
        expected = json.loads(args.compare.read_text())
        fields = ("seed", "budget_ms", "mode", "release", "T", "horizons_checked")
        if expected.keys() != result.keys() or any(result[key][f] != expected[key][f]
                                                    for key in result for f in fields):
            raise ValueError("Certified releases or horizons differ from the reference")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
