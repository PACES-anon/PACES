"""Crossed LTV stress test. Run with Python 3 + NumPy; files go in --output."""
import argparse
import csv
import gzip
import itertools
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from prefix_lqr import Stage, recover_trajectory, search

SIZES = (4, 12, 24)
FAMILIES = ("damped", "weak_unstable")
CAPS = (40, 100, 250, 500)
PRICES = (0.0, 0.001, 0.03, 0.3)
METHODS = ("off", "time", "prefix")
MINIMUM = 5


def orthogonal(rng, dimension):
    q, r = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    return q * np.sign(np.diag(r))


def system(n, family, seed):
    """Time-varying stiffness/gain, same draws for each paired family."""
    rng = np.random.default_rng(np.random.SeedSequence([20261109, n, seed]))
    d = n // 2
    directions = orthogonal(rng, d)
    inputs = orthogonal(rng, d)
    stiffness = rng.uniform(0.5, 2, d)
    phase = rng.uniform(0, 2 * np.pi, d)
    input_phase = rng.uniform(0, 2 * np.pi, d)
    q, v = rng.normal(size=(2, d))
    x0 = np.r_[q / np.linalg.norm(q), 0.2 * v / np.linalg.norm(v)]
    weak = family == "weak_unstable"
    if weak:
        stiffness[0] = -0.35
    m = (d + 1) // 2 if weak else d
    damping = 0.10 if weak else 0.25
    strength = 0.35 if weak else 1.0
    h = 0.05
    H = np.diag(np.repeat([1.0, np.sqrt(0.1)], d))
    C = np.diag(np.repeat(np.sqrt([60.0, 15.0]), d))
    D = np.sqrt(0.02) * np.eye(m)
    z = np.zeros(n)
    data = []
    for k in range(max(CAPS)):
        lam = stiffness * (1.0 + 0.18 * np.sin(0.11 * k + phase))
        K = (directions * lam) @ directions.T
        gain = strength * (1.0 + 0.15 * np.cos(0.07 * k + input_phase[:m]))
        A = np.eye(n)
        A[:d, d:] = h * np.eye(d)
        A[d:, :d] = -h * K
        A[d:, d:] *= 1.0 - h * damping
        B = np.zeros((n, m))
        B[d:, :] = h * inputs[:, :m] * gain
        data.append(Stage(A, B, z, H, z, C, z, D))
    return x0, data


def reference_value(x0, stages):
    """Backward gains + forward controls + physical objective (no prefix factors)."""
    X, U = recover_trajectory(x0, stages)
    total = 0.0
    for x, u, s in zip(X, U, stages):
        ex, eu = s.H @ x - s.y, s.Lr @ u
        total += 0.5 * (ex @ ex + eu @ eu)
    terminal = stages[-1].C @ X[-1] - stages[-1].d
    return total + 0.5 * terminal @ terminal


def evaluate(trace, cap, price):
    t, b, q = trace[:cap - MINIMUM + 1].T
    costs = b + price * t + q
    incumbent = np.minimum.accumulate(costs)
    best = int(np.argmin(costs))
    tol = 1.e-10 * max(1.0, abs(costs[best]))
    near = abs(costs - costs[best]) <= tol
    row = dict(cap=cap, w=price, T_full=int(t[best]), J_full=costs[best],
               near_optimal_horizons=int(near.sum()))
    for method, bounds in (("time", price * (t + 1)), ("prefix", b + price * (t + 1))):
        margin = 1.e-11 * np.maximum.reduce([np.ones_like(t), abs(incumbent), abs(bounds)])
        stop = np.where(bounds > incumbent + margin)[0]
        ix = int(stop[0]) if len(stop) else len(t) - 1
        chosen = int(np.argmin(costs[:ix + 1]))
        row.update({f"K_{method}":int(t[ix]), f"T_{method}":int(t[chosen]), f"J_{method}":costs[chosen]})
    # An interruption after one quarter of the available model stages (if possible).
    ix = max(MINIMUM, cap // 4) - MINIMUM
    bound = b[ix] + price * (t[ix] + 1)
    row.update(deadline_t=int(t[ix]), deadline_gap=max(0.0, incumbent[ix] - bound),
               deadline_regret=incumbent[ix] - costs[best])
    return row


def write_csv(file, rows):
    opener = gzip.open if file.suffix == ".gz" else open
    with opener(file, "wt", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results, timings, oracles, traces = [], [], [], []
    for n, family, seed in itertools.product(SIZES, FAMILIES, range(12)):
        x0, stages = system(n, family, seed)
        point = dict(n=n, family=family, seed=seed)
        entries = []
        search(x0, stages, MINIMUM, 0.0, stopping="off",
               record=lambda t, b, q: entries.append((t, b, q)))
        trace = np.array(entries)
        traces.extend(dict(**point, t=t, prefix=b, terminal=q) for t, b, q in entries)
        reference = None
        if seed in (0, 11):
            reference = np.array([reference_value(x0, stages[:t]) for t in range(MINIMUM, min(CAPS)+1)])
        for cap, w in itertools.product(CAPS, PRICES):
            result = dict(**point, **evaluate(trace, cap, w))
            results.append(result)
            if reference is not None and cap == min(CAPS):
                t, b, q = trace[:len(reference)].T
                curvediff = np.max(abs((reference + t*w) - (b + t*w + q)))
                oracle = int(np.argmin(reference + t*w))
                oracles.append(dict(**point, w=w, max_abs_curve_error=curvediff,
                                    T_oracle=int(t[oracle]), T_prefix=result["T_prefix"],
                                    Jmin_abs_error=abs((reference+t*w)[oracle]-result["J_prefix"])))
            if seed not in (0, 11) or n not in (4, 24) or cap not in (40, 500) or w not in (0.0, 0.03):
                continue
            # Precomputed stage sequence shared by all solvers; exclude model construction.
            batch = stages[:cap]
            for rep in range(3):
                for method in METHODS[rep:] + METHODS[:rep]:
                    start = perf_counter()
                    timed = search(x0, batch, MINIMUM, w, stopping=method)
                    elapsed = perf_counter() - start
                    ref_k = cap if method == "off" else result["K_" + method]
                    timings.append(dict(**point, cap=cap, w=w, rep=rep, method=method,
                                        seconds=elapsed, K=timed.scanned, T=timed.horizon,
                                        J=timed.cost, trace_K_match=timed.scanned==ref_k,
                                        trace_T_match=timed.horizon==result["T_full"],
                                        trace_abs_J_diff=abs(timed.cost-result["J_full"])))
    for file, rows in [("design.csv",results),("timings.csv",timings),("oracle.csv",oracles),
                       ("traces.csv.gz", traces)]:
        write_csv(args.output / file, rows)
    metadata = dict(python=platform.python_version(), numpy=np.__version__,
                    platform=platform.platform(), machine=platform.machine(),
                    threading={k:os.getenv(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS")})
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Completed {len(results)} design cells, {len(oracles)} oracle cells, {len(timings)} timed solves.")


if __name__ == "__main__":
    main()
