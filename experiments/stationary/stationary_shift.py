"""Test the Section III stationary-LQR time-shift baseline against generic QR."""
import argparse
import csv
from itertools import product
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns

import numpy as np


def system(n, seed):
    d = n // 2
    dt = 0.08
    eye = np.eye(d)
    a = np.block([[eye, dt * eye], [np.zeros_like(eye), 0.985 * eye]])
    b = np.vstack((0.5 * dt**2 * eye, dt * eye))
    # Coupled positive-definite costs on position and control in the multiaxis case.
    q = np.diag(np.r_[np.linspace(0.8, 1.2, d), np.linspace(0.12, 0.18, d)])
    q[:d, :d] += 0.06 * np.ones((d, d))
    r = 0.04 * eye + 0.008 * np.ones((d, d))
    qf = np.diag(np.r_[np.full(d, 45.0), np.full(d, 15.0)])
    rng = np.random.default_rng(seed)
    x0 = np.r_[rng.uniform(-2, 2, d), rng.uniform(-0.25, 0.25, d)]
    return a, b, q, r, qf, x0


def value_step(a, b, q, r, p):
    g = b.T @ p @ a
    gain = -np.linalg.solve(r + b.T @ p @ b, g)
    new = q + a.T @ p @ a + g.T @ gain
    return 0.5 * (new + new.T), gain


def stationary_shift(model, lo, cap, price, stopping="off"):
    a, b, q, r, qf, x0 = model
    p = qf
    p_free = np.zeros_like(qf) if stopping == "prefix" else None
    incumbent = np.inf
    costs = []
    for t in range(1, cap + 1):
        p, _ = value_step(a, b, q, r, p)
        if stopping == "prefix":
            p_free, _ = value_step(a, b, q, r, p_free)
        if t >= lo:
            value = 0.5 * x0 @ p @ x0 + price * t
            costs.append(value)
            incumbent = min(incumbent, value)
            if stopping != "off":
                bound = (t + 1) * price
                if stopping == "prefix":
                    bound += 0.5 * x0 @ p_free @ x0
                eps = 1e-11 * max(1.0, abs(incumbent), abs(bound))
                if bound > incumbent + eps:
                    break
    i = int(np.argmin(costs))
    return i + lo, costs[i], t, np.array(costs)


def direct_rollout(model, lo, cap, price):
    # Each admissible T starts afresh and replays the resulting controls.
    a, b, q, r, qf, x0 = model
    costs = []
    for t in range(lo, cap + 1):
        p = qf
        backward_gains = []
        for _ in range(t):
            p, gain = value_step(a, b, q, r, p)
            backward_gains.append(gain)
        x = x0.copy()
        value = price * t
        for gain in reversed(backward_gains):
            u = gain @ x
            value += 0.5 * (x @ q @ x + u @ r @ u)
            x = a @ x + b @ u
        costs.append(value + 0.5 * x @ qf @ x)
    i = int(np.argmin(costs))
    return i + lo, costs[i], cap, np.array(costs)


def write(path, rows):
    with path.open("w", newline="") as stream:
        out = csv.DictWriter(stream, rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduction", type=Path, required=True, help="Folder containing prefix_lqr.py")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(args.reproduction.resolve()))
    from prefix_lqr import Stage, search
    rows, raw, curves = [], [], []
    cases = product((2, 6), range(2201, 2205), (40, 120), (0.01, 0.20))
    lo = 6
    for c, (n, seed, cap, price) in enumerate(cases):
        model = system(n, seed)
        a, b, q, r, qf, x0 = model
        zero = np.zeros(n)
        stage = Stage(a, b, zero, np.linalg.cholesky(q).T, zero, np.linalg.cholesky(qf).T,
                      zero, np.linalg.cholesky(r).T)
        stages = [stage] * cap
        def forward(rule):
            res = search(x0, stages, lo, price, stopping=rule)
            return res.horizon, res.cost, res.scanned, None
        methods = [("shift", lambda: stationary_shift(model, lo, cap, price)),
                   ("shift_time", lambda: stationary_shift(model, lo, cap, price, "time")),
                   ("shift_prefix", lambda: stationary_shift(model, lo, cap, price, "prefix")),
                   ("qr_full", lambda: forward("off")), ("qr_prefix", lambda: forward("prefix"))]
        # Reference is for correctness, not timed against the horizon-only kernels.
        t_ref, j_ref, _, ref_curve = direct_rollout(model, lo, cap, price)
        base = dict(n=n, m=n//2, seed=seed, lo=lo, cap=cap, price=price)
        work = sum(range(lo,cap+1))
        rows.append(dict(**base, method="exhaustive_rollout", T=t_ref, J=j_ref,
                         J_error=0.0, last_prefix=cap, candidates=cap-lo+1, riccati_updates=work,
                         forward_summary_updates=0, trajectory_steps=work, wall_median_ms=""))
        # One untimed warm-up per configuration, equality checks outside timed regions.
        for _, fn in methods:
            fn()
        timings = {name: [] for name, _ in methods}
        final = {}
        for rep in range(args.repeats):
            start = (c + rep) % len(methods)
            for name, fn in methods[start:] + methods[:start]:
                tic = perf_counter_ns()
                result = fn()
                elapsed_ms = (perf_counter_ns() - tic) / 1e6
                timings[name].append(elapsed_ms)
                raw.append(dict(**base, rep=rep, method=name, wall_ms=elapsed_ms))
                t, j, k, curve = result
                assert t == t_ref, (base, name, result, t_ref)
                np.testing.assert_allclose(j,j_ref,rtol=1e-10,atol=1e-10)
                final[name] = (t,j,k,curve)
        for name, _ in methods:
            t,j,k,curve = final[name]
            if curve is not None:
                exact = ref_curve[:len(curve)]
                np.testing.assert_allclose(curve,exact,rtol=1e-10,atol=1e-10)
                curves.append(dict(**base, method=name, endpoints=len(curve),
                                   worst_shift_vs_rollout=float(np.max(np.abs(curve-exact)))))
            riccati_count = (2*k if name=="shift_prefix" else k) if name.startswith("shift") else 0
            rows.append(dict(**base, method=name, T=t, J=j, J_error=abs(j-j_ref),
                             last_prefix=k, candidates=k-lo+1, riccati_updates=riccati_count,
                             forward_summary_updates=0 if name.startswith("shift") else k,
                             trajectory_steps=0, wall_median_ms=statistics.median(timings[name])))
        assert final["shift_prefix"][2] == final["qr_prefix"][2]
    write(args.out / "stationary_results.csv", rows)
    write(args.out / "stationary_times.csv", raw)
    write(args.out / "stationary_curves.csv", curves)
    for cap in (40,120):
        subset = [r for r in rows if r["cap"] == cap]
        for method in ("shift","shift_time","shift_prefix","qr_full","qr_prefix"):
            g=[r for r in subset if r["method"] == method]
            k=[r["last_prefix"] for r in g]
            times=[r["wall_median_ms"] for r in g]
            print(f"cap {cap}, {method}: K={min(k)}..{max(k)}, median K={statistics.median(k)}, median over case medians={statistics.median(times):.4f} ms")
    print("Max abs cost discrepancy at selected horizon:", max(r["J_error"] for r in rows))
    print("Max abs shift vs rollout discrepancy across all admissible horizons:",
          max(r["worst_shift_vs_rollout"] for r in curves))


if __name__ == "__main__":
    main()
