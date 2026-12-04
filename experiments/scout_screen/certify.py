"""Exact offline horizon certificates for the four previously missed Scout starts.

Only multipliers from horizons visited by the screen may be used. No QP at an
eliminated horizon is solved by this audit.
"""

import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path

import numpy as np

from experiments.scout_recovery.witness import RationalModel, matvec, minimum, squared_cost
from .paired import HERE, load_bank
from .planner import ScreenPrepared


def enclosing_boxes(model):
    """Propagate exact interval hulls and intersect at k>=1 with physical limits."""
    boxes = [[(x,x) for x in model.x0]]
    for _ in range(model.case.cap):
        current = []
        for A, B, (xmin,xmax) in zip(model.A,model.B,model.X,strict=True):
            lo = hi = F(0)
            for row,interval in ((A,boxes[-1]),(B,model.U)):
                for coef,(a,b) in zip(row,interval,strict=True):
                    if coef:
                        aa, bb = coef*a, coef*b
                        lo += min(aa,bb)
                        hi += max(aa,bb)
            lo = lo if xmin is None else max(lo,xmin)
            hi = hi if xmax is None else min(hi,xmax)
            if lo > hi:
                raise ValueError("Empty interval in a recoverable trajectory")
            current.append((lo,hi))
        boxes.append(current)
    return boxes


def rational_dual(model, tube, y):
    """Weak duality, evaluated exactly for an arbitrary multiplier sequence."""
    T = len(y)
    A, B = list(zip(*model.A)), list(zip(*model.B))
    fixed = matvec(model.A,model.x0)
    total = squared_cost(model.q,model.x0) + T*model.price - sum(v*w for v,w in zip(y[0],fixed,strict=True))
    for k, row in enumerate(y):
        b = matvec(B,row)
        total += sum(minimum(w,-c,box) for w,c,box in zip(model.r,b,model.U,strict=True))
        final = k+1 == T
        next_a = [0]*len(row) if final else matvec(A,y[k+1])
        weights = model.qf if final else model.q
        total += sum(minimum(w,c-d,box) for w,c,d,box in zip(weights,row,next_a,tube[k+1],strict=True))
    return total


def aligned_rows(y, horizon):
    """Both alignments are unrestricted equality-multiplier witnesses."""
    pivot, n = len(y), len(y[0])
    if horizon <= pivot:
        yield y[:horizon]
        if horizon < pivot:
            yield y[-horizon:]
    else:
        pad = horizon - pivot
        yield y+[[F(0)]*n]*pad
        yield [y[0]]*pad+y
        if pivot > 1:
            slope = [a-b for a,b in zip(y[0],y[1],strict=True)]
            yield [[a+j*b for a,b in zip(y[0],slope,strict=True)] for j in range(pad,0,-1)]+y


def as_rationals(array):
    return [list(map(F,row)) for row in array]


def certify(case, context):
    screen = context.plan(case,"screen")
    model = RationalModel(case)
    tube = enclosing_boxes(model)
    chosen = screen["T"]
    upper, adjustment = model.feasible_cost(screen["queue"])
    multipliers = {}
    for t in screen["candidates"]:
        raw = context.templates.raw_solution(case,t,case.A @ case.x0)
        multipliers[t] = as_rationals(np.array(raw.z[:6*t]).reshape(t,6))
    gaps = {}
    for t in range(case.first,case.cap+1):
        # Try the candidate's own witness first, when its QP was visited.
        order = sorted(multipliers, key=lambda p:(p!=t,p!=case.cap,abs(p-t)))
        lower = None
        for pivot in order:
            for y in aligned_rows(multipliers[pivot],t):
                value = rational_dual(model,tube,y)
                lower = value if lower is None else max(value,lower)
                if t != chosen and lower > upper:
                    break
            if lower > upper or t == chosen:
                break
        if t != chosen and lower <= upper:
            # The Riccati trajectories are fixed-model algebra, without a QP.
            i = context.maps.start[t]
            riccati = -(context.maps.adjoint[i+1:i+1+t] @ case.x0)
            lower = max(lower,rational_dual(model,tube,as_rationals(riccati)))
        gaps[t] = lower-upper
    rivals = [delta for t,delta in gaps.items() if t!=chosen]
    if gaps[chosen] > 0:
        raise ArithmeticError("Chosen witness contradicts its feasible upper bound")
    return dict(T=chosen, qp_horizons=list(multipliers), rivals=len(rivals),
                rivals_certified=sum(g>0 for g in rivals),
                weakest_rival_margin_lower=math.nextafter(float(min(rivals)),-math.inf),
                chosen_cost_gap_upper=math.nextafter(-float(gaps[chosen]),math.inf),
                maximum_adjustment_mps=0. if not adjustment else math.nextafter(float(adjustment),math.inf))


def audit(out):
    bank=load_bank(HERE/"frozen")
    previous = {"start-9900","start-9901","start-9904","start-9906"}
    cases = [case for meta,case in bank if meta["id"] in previous]
    if len(cases) != len(previous):
        raise ValueError("Expected the four previous 50 ms delivery failures")
    context = ScreenPrepared(cases[0])
    results = {case.name:certify(case,context) for case in cases}
    if any(row["rivals_certified"] != row["rivals"] for row in results.values()):
        raise ArithmeticError("Some rival horizons could not be excluded in exact arithmetic")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    audit(parser.parse_args().out)
