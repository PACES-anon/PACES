"""Offline rigorous PACES decisions for the supplied binary64 affine-LQ prefix.

Python integers enclose arithmetic on a dyadic grid. The NumPy Riccati
routine only proposes controls and dual multipliers; all proof comparisons
use integer endpoints. Lr must be diagonal and nonsingular. Verification
assumes free controls, soft terminal costs, nonnegative unseen costs, and
shared prefix dynamics. Reuse the optional witness bundle to skip proposals.
"""
from dataclasses import replace
from hashlib import sha256
from operator import index
import struct

import numpy as np

from reproduction.prefix_lqr import Stage, recover_trajectory


def ceildiv(a, b):
    return -((-a)//b)


def add(a, b):
    return a[0]+b[0], a[1]+b[1]


def sub(a, b):
    return a[0]-b[1], a[1]-b[0]


def product(a, b):
    """Return unscaled endpoints; caller divides by the common denominator."""
    if a[0] == a[1]:
        first, last = a[0]*b[0], a[0]*b[1]
    elif b[0] == b[1]:
        first, last = a[0]*b[0], a[1]*b[0]
    else:
        values = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
        return min(values), max(values)
    return (first, last) if first <= last else (last, first)


class Grid:
    def __init__(self, precision_bits):
        self.scale = 1 << precision_bits

    def scalar(self, value):
        # as_integer_ratio gives the exact rational value of the binary64 input.
        num, den = float(value).as_integer_ratio()
        return num*self.scale//den, ceildiv(num*self.scale, den)

    def vector(self, values):
        return tuple(self.scalar(v) for v in values)

    def matrix(self, rows):
        return tuple(self.vector(row) for row in rows)

    def dot(self, a, b):
        lo = hi = 0
        for x, y in zip(a, b, strict=True):
            left, right = product(x, y)
            lo += left
            hi += right
        return lo//self.scale, ceildiv(hi, self.scale)

    def matvec(self, mat, v):
        return tuple(self.dot(row, v) for row in mat)

    def multiply(self, a, b):
        lo, hi = product(a, b)
        return lo//self.scale, ceildiv(hi, self.scale)

    def divide_positive(self, a, b):
        if b[0] <= 0:
            raise ValueError("increase precision_bits to resolve the input factor")
        pairs = [(num*self.scale, den) for num in a for den in b]
        return min(n//d for n,d in pairs), max(ceildiv(n,d) for n,d in pairs)

    def square_cost(self, v):
        """Enclose half the sum of squared components."""
        lo = hi = 0
        for left, right in v:
            squares = left*left, right*right
            if left > 0 or right < 0:
                lo += min(squares)
            hi += max(squares)
        return lo//(2*self.scale), ceildiv(hi, 2*self.scale)


class IntervalStage:
    def __init__(self, stage, g):
        for key in ("A", "B", "H", "C"):
            array = getattr(stage, key)
            setattr(self, key, g.matrix(array))
            setattr(self, key+"t", g.matrix(array.T))
        self.a, self.y, self.d = (g.vector(v) for v in (stage.a, stage.y, stage.d))
        # Both squared control cost and the dual penalty depend on |diag(Lr)|.
        self.D = g.vector(abs(np.diag(stage.Lr)))


def array64(value, shape):
    arr = np.array(value, dtype="<f8", order="C", copy=True)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"expected a finite binary64 array of shape {shape}")
    return arr


def snapshot(stages, x0, count):
    raw = []
    n = len(x0)
    for k in range(count):
        s = stages[k]
        nr, nc = len(s.y), len(s.d)
        m = len(s.Lr)
        shapes = (("A", (n,n)), ("B", (n,m)), ("a", (n,)), ("H", (nr,n)), ("y", (nr,)),
                  ("C", (nc,n)), ("d", (nc,)), ("Lr", (m,m)))
        values = {key: array64(getattr(s, key), shape) for key,shape in shapes}
        diag = np.diag(values["Lr"])
        if not m or not np.array_equal(values["Lr"], np.diag(diag)) or np.any(diag == 0):
            raise ValueError("the witness verifier requires a nonsingular diagonal input factor")
        raw.append(Stage(**values))
    return raw


def propose(raw, x0, first, chosen, count, needs_suffix):
    """Propose witnesses using approximate optimal residuals and controls."""
    def recover(stages, include_terminal):
        X, U = recover_trajectory(x0, stages)
        lam = [(s.H@x - s.y).tolist() for s,x in zip(stages,X[:-1],strict=True)]
        terminal = (stages[-1].C@X[-1] - stages[-1].d).tolist() if include_terminal else None
        return lam, terminal, U.tolist()

    candidates = {}
    for t in range(first, count+1):
        running, terminal, policy = recover(raw[:t], True)
        candidates[str(t)] = dict(running=running, terminal=terminal)
        if t == chosen:
            chosen_controls = policy
    suffix_running = []
    if needs_suffix:
        free_last = replace(raw[-1], C=np.zeros((0,len(x0))), d=np.empty(0))
        suffix_running, _, _ = recover([*raw[:-1], free_last], False)
    return dict(candidates=candidates, chosen_controls=chosen_controls, suffix_running=suffix_running)


def vecadd(u, v):
    return tuple(add(a,b) for a,b in zip(u,v,strict=True))


def vecsub(u, v):
    return tuple(sub(a,b) for a,b in zip(u,v,strict=True))


def witness_vec(values, size, grid):
    return grid.vector(array64(values, (size,)))


def lower_bound(stages, x, running, terminal, g):
    # At the terminal substitute 1/2||Cx-d||² >= tau'(Cx-d)-1/2||tau||².
    last = stages[-1]
    p = ((0,0),)*len(x)
    constant = (0,0)
    if terminal is not None:
        tau = witness_vec(terminal, len(last.d), g)
        p = g.matvec(last.Ct, tau)
        constant = sub(constant, add(g.dot(tau,last.d), g.square_cost(tau)))
    for s, dual in zip(reversed(stages),reversed(running),strict=True):
        lam = witness_vec(dual, len(s.y), g)
        # Minimize 1/2||D u||² + p' B u over u; propagate p to the previous state.
        weighted = tuple(g.divide_positive(v,d) for v,d in zip(g.matvec(s.Bt,p), s.D, strict=True))
        constant = add(constant, g.dot(p,s.a))
        for term in (g.dot(lam,s.y), g.square_cost(lam), g.square_cost(weighted)):
            constant = sub(constant, term)
        p = vecadd(g.matvec(s.At,p), g.matvec(s.Ht,lam))
    return max(0, add(g.dot(p,x),constant)[0])


def feasible_upper(stages, x, controls, g):
    cost = (0,0)
    for s, nominal in zip(stages, controls, strict=True):
        u = witness_vec(nominal, len(s.D), g)
        cost = add(cost, g.square_cost(vecsub(g.matvec(s.H,x),s.y)))
        cost = add(cost, g.square_cost(tuple(g.multiply(d,v) for d,v in zip(s.D,u,strict=True))))
        x = vecadd(vecadd(g.matvec(s.A,x),g.matvec(s.B,u)),s.a)
    return add(cost, g.square_cost(vecsub(g.matvec(stages[-1].C,x),stages[-1].d)))[1]


def certify_local(x0, stages, *, min_horizon, horizon_cap, chosen, scanned,
                  time_price, precision_bits=112, witnesses=None, include_witnesses=False):
    """Verify the earliest horizon; supply JSON-decoded witnesses to skip Riccati."""
    first, cap, chosen, count, bits = map(index, (min_horizon,horizon_cap,chosen,scanned,precision_bits))
    if not 1 <= first <= chosen <= count <= cap or count > len(stages) or bits < 1:
        raise ValueError("invalid horizon indices or precision")
    w = float(time_price)
    if not np.isfinite(w) or w < 0 or len(x0)==0:
        raise ValueError("need a finite nonnegative price and a nonempty initial state")
    x0 = array64(x0, (len(x0),))
    raw = snapshot(stages, x0, count)
    # Fingerprint includes array shapes, order, binary64 bytes and declared domain.
    digest = sha256(struct.pack("<qqqd",first,count,cap,w))
    def feed(a):
        digest.update(struct.pack("<B",a.ndim))
        digest.update(struct.pack("<"+"q"*a.ndim,*a.shape))
        digest.update(a.tobytes(order="C"))
    feed(x0)
    for stage in raw:
        for key in Stage.__dataclass_fields__:
            feed(getattr(stage,key))
    if witnesses is None:
        witnesses = propose(raw, x0, first, chosen, count, count < cap)
    g = Grid(bits)
    interval_stages = [IntervalStage(stage,g) for stage in raw]
    x = g.vector(x0)
    wlo, whi = g.scalar(w)
    upper = feasible_upper(interval_stages[:chosen],x,witnesses["chosen_controls"],g) + chosen*whi
    bounds = {}
    for t in range(first,count+1):
        proof = witnesses["candidates"][str(t)]
        if proof["terminal"] is None:
            raise ValueError("supply terminal multipliers for every inspected candidate")
        bounds[t] = lower_bound(interval_stages[:t],x,proof["running"],proof["terminal"],g) + t*wlo
    suffix = None
    if count < cap:
        suffix = lower_bound(interval_stages,x,witnesses["suffix_running"],None,g) + (count+1)*wlo
    earlier = min((lb-upper for t,lb in bounds.items() if t < chosen), default=None)
    later = min((lb-upper for t,lb in bounds.items() if t > chosen), default=None)
    tail = suffix-upper if suffix is not None else None
    global_lo = min([*bounds.values(), *([] if suffix is None else [suffix])])
    def units(n):
        if n is None:
            return None
        try:
            approximate = n / g.scale
        except OverflowError:
            approximate = None
        return {"grid_integer":str(n), "approx":approximate}
    result = dict(earliest_certified=(earlier is None or earlier > 0) and
                  (later is None or later >= 0) and (tail is None or tail >= 0),
                  suffix_excluded=tail is None or tail >= 0,
                  chosen=chosen, scanned=count, horizon_cap=cap, min_horizon=first,
                  prefix_model_sha256=digest.hexdigest(), precision_bits=bits,
                  denominator=str(g.scale), chosen_primal_upper=units(upper),
                  global_lower=units(global_lo), global_gap_upper=units(upper-global_lo),
                  suffix_lower=units(suffix), margins=dict(earlier=units(earlier),later_seen=units(later),
                                                          suffix=units(tail)),
                  candidate_lowers={str(t):units(lb) for t,lb in bounds.items()})
    if include_witnesses:
        result["witnesses"] = witnesses
    return result
