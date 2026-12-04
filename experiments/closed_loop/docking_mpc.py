"""Closed-loop receding-horizon docking with independently simulated robot episodes.

Place beside quadrotor_benchmark.py and prefix_lqr.py. Set BLAS to one thread,
then run python docking_mpc.py --hop ./public_HOP_horizon_optimal_tutorial
--out docking.jsonl.gz. No plotting packages or external data are needed.
"""
import argparse
from functools import partial
import gzip
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

DT, REPLANS, APPLIED = 0.1, 24, 2
N, HMIN, TIME_COST = 40, 3, 0.035
Q = np.diag([3.0, 3.0, 0.6, 0.4])
R = np.diag([0.08, 0.06])
QF = np.diag([45.0, 45.0, 10.0, 8.0])
GOAL, ZERO_INPUT = np.zeros(4), np.zeros(2)


def model(x, u):
    px, py, theta, v = x
    a, r = u
    return np.array([px + DT * v * math.cos(theta),
                     py + DT * v * math.sin(theta),
                     theta + DT * 1.5 * math.tanh(r / 1.5),
                     v + DT * (2 * math.tanh(a / 2) - 0.1 * v)])


def physical_step(x, u, disturbed, slip):
    if not disturbed:
        return model(x, u)
    px, py, theta, v = x
    a, r = u
    cos, sin = math.cos(theta), math.sin(theta)
    return np.array([px + DT * (v * cos - slip * sin),
                     py + DT * (v * sin + slip * cos),
                     theta + DT * 1.08 * 1.5 * math.tanh(r / 1.5),
                     v + DT * (0.9 * 2 * math.tanh(a / 2) - 0.23 * v)])


def exogenous(seed):
    rng = np.random.default_rng(np.random.SeedSequence([2026, seed]))
    x0 = rng.uniform([-2.25, -0.55, -0.75, 0.1], [-1, 0.55, 0.75, 0.4])
    slip_bias = rng.uniform(-0.045, 0.045)
    slip = slip_bias + rng.normal(0, 0.025, REPLANS * APPLIED)
    noise = rng.normal(size=(REPLANS, 4)) * np.array([0.01, 0.01, 0.012, 0.013])
    return x0, slip, noise


def wrapped(x):
    x = np.array(x, copy=True)
    x[..., 2] = (x[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return x


def episode(seed, disturbed, name, solver):
    x0, slip, noise = exogenous(seed)
    x = x0.copy()
    states, commands, records = [x.copy()], [], []
    total = 0.0
    for cycle in range(REPLANS):
        z = x + noise[cycle] if disturbed else x.copy()
        calls = 0

        def counted_model(state, u):
            nonlocal calls
            calls += 1
            return model(state, u)

        start = perf_counter()
        try:
            plan = solver(counted_model, z, GOAL, ZERO_INPUT, Q, R, QF, TIME_COST,
                          N, HMIN, N, max_iter=1, wrap_idx=[2])
            plan_time = perf_counter() - start
            u_applied = np.asarray(plan["U"][:APPLIED])
            if not np.isfinite(u_applied).all():
                raise FloatingPointError("nonfinite planned input")
            rec = {"wall": plan_time, "calls": calls, "T": int(plan["T_star"]),
                   "scanned": list(map(int, plan.get("scanned", [N, N]))),
                   "accepted": list(map(int, plan["T_hist"]))}
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            rec = {"wall": perf_counter() - start, "calls": calls, "error": repr(exc)}
            u_applied = np.zeros((APPLIED, 2))
        records.append(rec)
        for i, u in enumerate(u_applied):
            e = wrapped(x)
            total += 0.5 * (e @ Q @ e + u @ R @ u) + TIME_COST
            x = physical_step(x, u, disturbed, slip[APPLIED * cycle + i])
            states.append(x.copy())
            commands.append(u.copy())
    states, commands = np.array(states), np.array(commands)
    terminal = wrapped(x)
    total += 0.5 * terminal @ QF @ terminal

    # Independent deterministic reroll and vectorized offline score audit.
    replay = x0.copy()
    for i, u in enumerate(commands):
        replay = physical_step(replay, u, disturbed, slip[i])
        np.testing.assert_allclose(replay, states[i + 1], rtol=0, atol=1e-12)
    errors = wrapped(states)
    check = (np.sum((errors[:-1] @ Q) * errors[:-1]) + np.sum((commands @ R) * commands)
             + errors[-1] @ QF @ errors[-1]) / 2 + len(commands) * TIME_COST
    np.testing.assert_allclose(total, check, rtol=1e-12, atol=1e-12)
    pos, yaw, speed = float(np.linalg.norm(terminal[:2])), abs(terminal[2]), abs(terminal[3])
    failures = sum("error" in rec for rec in records)
    return {"seed": seed, "condition": "disturbed" if disturbed else "nominal",
            "method": name, "x0": x0.tolist(), "states": states.tolist(),
            "commands": commands.tolist(), "plans": records, "plan_failures": failures,
            "true_cost": float(total), "pos_error": pos, "yaw_error": float(yaw),
            "speed_error": float(speed),
            "success": bool(pos <= 0.12 and yaw <= 0.15 and speed <= 0.15 and failures == 0)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hop", required=True, type=Path)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--campaign", choices=("variable", "fixed"), default="variable")
    a = p.parse_args()
    if a.seeds < 1:
        p.error("--seeds must be positive")
    sys.path.insert(0, str(a.hop.resolve()))
    from ddp import solve_hop
    from quadrotor_benchmark import solve_prefix

    if a.campaign == "fixed":
        from fixed_ilqr import solve_fixed
        methods = [(f"fixed_{h}", partial(solve_fixed, horizon=h)) for h in (12, 30)]
    else:
        methods = [("HOP", solve_hop), ("full_scan", partial(solve_prefix, stopping="off")),
                   ("prefix", solve_prefix)]
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        for seed in range(a.seeds):
            conditions = (False, True) if seed % 2 == 0 else (True, False)
            for disturbed in conditions:
                shift = (seed + int(disturbed)) % len(methods)
                for name, solver in methods[shift:] + methods[:shift]:
                    row = episode(seed, disturbed, name, solver)
                    f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                f.flush()
            print(f"Finished paired seed {seed + 1}/{a.seeds}", flush=True)


if __name__ == "__main__":
    main()
