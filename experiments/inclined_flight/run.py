"""Compare three motor-bounded sampled-data controllers on a nonplanar figure eight.

From the repository root:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -B experiments/inclined_flight/run.py --hop upstream_hop --out rerun/inclined_flight
The upstream checkout must match the pinned HOP commit in the root README.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np

HOP_COMMIT = "6efd35e2b468b1e4e07f1c177b15129a9d56516f"

DT = 0.05
DURATION = 10.0
SETTLE = 0.8
STRIDE = 4
LOOKAHEAD = 1.5
CAP = 60
MINIMUM = 6
PASSES = 4
PRICE = 0.2
Q = np.diag([12.0, 12.0, 16.0, 1.5, 1.5, 2.0, 0.5, 0.5, 0.6, 0.12, 0.12, 0.12, 0.00001])
QF = np.diag([160.0, 160.0, 200.0, 30.0, 30.0, 30.0, 6.0, 6.0, 6.0, 4.0, 4.0, 4.0, 30.0])
R = np.eye(4) * 0.08
WRAP = [6, 7, 8]
CURVE_RELEASE = 5.0


@lru_cache(maxsize=8192)
def reference(time):
    # Minimum-jerk phase with stationary endpoints followed by a hover.
    u = np.clip(time / DURATION, 0, 1)
    phase = 2 * np.pi * (10 * u**3 - 15 * u**4 + 6 * u**5)
    rate = 2 * np.pi * (30 * u**2 - 60 * u**3 + 30 * u**4) / DURATION if 0 < u < 1 else 0.0
    state = np.zeros(12)
    state[:3] = [
        -3 * np.cos(phase),
        1.5 * np.sin(2 * phase),
        2.25 - 1.2 * np.cos(phase) + 0.55 * np.sin(phase),
    ]
    state[3:6] = (
        np.array(
            [3 * np.sin(phase), 3 * np.cos(2 * phase), 1.2 * np.sin(phase) + 0.55 * np.cos(phase)]
        )
        * rate
    )
    return state


def ref(t):
    return reference(round(t, 10))


def refdot(t):
    return (ref(t + 1e-4) - ref(t - 1e-4)) / (2e-4)


def disturbance(t):
    # Unmodeled lateral acceleration applied only to the independent execution plant.
    return np.array([0.0, 0.35, 0.0]) if 3.0 <= t < 4.0 else np.zeros(3)


def make_model(plant, mix, forces, mid, physical_jacobian, preview_time):
    def absolute(z):
        return z[:-1] + ref(z[-1] + preview_time)

    def dynamics(z, u):
        actual = plant(absolute(z), mix @ forces(u))
        t = z[-1] + preview_time
        return np.r_[actual - ref(t + DT), z[-1] + DT]

    def linearize(f, X, U):
        aa, bb = [], []
        for z, u in zip(X, U):
            a, b = physical_jacobian(absolute(z), mix @ forces(u), DT)
            t = z[-1] + preview_time
            az = np.eye(13)
            az[:12, :12] = a
            az[:12, 12] = a @ refdot(t) - refdot(t + DT)
            bz = np.zeros((13, 4))
            bz[:12] = (b @ mix) * (mid * (1 - np.tanh(u) ** 2))
            aa.append(az)
            bb.append(bz)
        return aa, bb

    return dynamics, linearize, absolute


def audit_curve(file, F, linearize, X, U, expected, stage_type, search, recover, wrap):
    H = np.linalg.cholesky(Q).T
    C = np.linalg.cholesky(QF).T
    L = np.linalg.cholesky(R).T
    stages = []
    aa, bb = linearize(F, X, U)
    for k, (a, b) in enumerate(zip(aa, bb)):
        stages.append(
            stage_type(
                a,
                b,
                F(X[k], U[k]) - X[k + 1] - b @ U[k],
                H,
                -H @ wrap(X[k], WRAP),
                C,
                -C @ wrap(X[k + 1], WRAP),
                L,
            )
        )
    result = search(np.zeros(13), stages, MINIMUM, PRICE, "prefix")
    assert result.horizon == expected
    max_oracle_residual = 0.0
    with file.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "release_s",
                "t",
                "endpoint_cost",
                "free_prefix_cost",
                "future_lower_bound",
                "incumbent",
                "prefix_stopped_at",
                "selected_T",
            ]
        )
        best = np.inf
        for k in range(MINIMUM, CAP + 1):
            local = search(np.zeros(13), stages[:k], k, PRICE, "off")
            # Independent backward Riccati solve followed by a physical-cost rollout
            # of the SAME fixed affine tracking subproblem at this horizon.
            states, actions = recover(np.zeros(13), stages[:k])
            residuals = []
            for stage, state, action in zip(stages[:k], states[:-1], actions):
                residuals.extend((stage.H @ state - stage.y, stage.Lr @ action))
            residuals.append(stages[k - 1].C @ states[-1] - stages[k - 1].d)
            oracle = PRICE * k + 0.5 * sum(vector @ vector for vector in residuals)
            max_oracle_residual = max(max_oracle_residual, abs(oracle - local.cost))
            assert np.isclose(oracle, local.cost, atol=1e-9, rtol=1e-10)
            best = min(best, local.cost)
            writer.writerow(
                [
                    CURVE_RELEASE,
                    k,
                    local.cost,
                    local.prefix_cost,
                    local.future_lower_bound,
                    best,
                    result.scanned,
                    result.horizon,
                ]
            )
    return {
        "release_s": CURVE_RELEASE,
        "T": result.horizon,
        "K": result.scanned,
        "N": CAP,
        "max_backward_value_residual": float(max_oracle_residual),
    }


def crossing(x):
    """Find the two flights through a common horizontal point near the loop center."""
    for i in range(len(x) - 1):
        a = x[i, :2]
        da = x[i + 1, :2] - a
        if np.linalg.norm(a) > 0.8:
            continue
        for j in range(i + round(1.0 / DT), len(x) - 1):
            b = x[j, :2]
            db = x[j + 1, :2] - b
            if np.linalg.norm(b) > 0.8:
                continue
            matrix = np.column_stack((da, -db))
            if abs(np.linalg.det(matrix)) < 1e-12:
                continue
            t, u = np.linalg.solve(matrix, b - a)
            if 0 <= t <= 1 and 0 <= u <= 1:
                z1 = x[i, 2] + t * (x[i + 1, 2] - x[i, 2])
                z2 = x[j, 2] + u * (x[j + 1, 2] - x[j, 2])
                return {
                    "xy_m": (a + t * da).tolist(),
                    "times_s": [(i + t) * DT, (j + u) * DT],
                    "altitudes_m": [float(z1), float(z2)],
                    "vertical_separation_m": float(abs(z1 - z2)),
                }
    raise ValueError("No central crossing found in recorded horizontal trajectory.")


def solve_query(ddp, qb, F, z, jac, label, stop):
    """Run the original solver with observation-only hooks for work and line-search records."""
    trials = []
    jacobians_formed = 0

    def counted_jacobians(f, X, U):
        nonlocal jacobians_formed
        aa, bb = jac(f, X, U)
        jacobians_formed += len(aa)
        return aa, bb

    upstream_forward = ddp.forward_pass

    def record_forward(*args, **kwargs):
        plan = upstream_forward(*args, **kwargs)
        trials.append((args[1], args[2], args[9], bool(plan[3])))
        return plan

    with (
        patch.object(ddp, "linearize_trajectory", counted_jacobians),
        patch.object(ddp, "forward_pass", record_forward),
    ):
        args = (F, z, np.zeros(13), np.zeros(4), Q, R, QF, PRICE, CAP, MINIMUM, CAP)
        if label == "Full HOP":
            full_scans = []
            upstream_search = ddp.hop_horizon_search

            def record_full_scan(*scan_args, **scan_kwargs):
                curve = upstream_search(*scan_args, **scan_kwargs)
                full_scans.append(len(curve))
                return curve

            with patch.object(ddp, "hop_horizon_search", record_full_scan):
                plan = ddp.solve_hop(*args, max_iter=PASSES - 1, wrap_idx=WRAP)
            assert full_scans == [CAP] * PASSES
            plan["scanned"] = full_scans
            plan["attempted_horizons"] = [trial[2] for trial in trials]
        else:
            plan = qb.solve_prefix(*args, max_iter=PASSES - 1, wrap_idx=WRAP, stopping=stop)
    assert jacobians_formed == sum(plan["scanned"])
    return plan, trials, jacobians_formed


def run(root, hop, out):
    commit = subprocess.check_output(
        ["git", "-C", str(hop), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != HOP_COMMIT:
        raise ValueError(f"Pinned upstream HOP is {HOP_COMMIT}, found {commit}.")
    sys.path[:0] = [str(root / "reproduction"), str(root), str(hop)]
    import ddp
    import quadrotor_benchmark as qb
    from prefix_lqr import Stage, recover_trajectory, search
    from quadrotor_derivatives import quad_jacobian
    from systems import make_quadrotor
    from utils import _wrap

    from experiments.bounded_quad.bounded_quad import MAX_MOTOR, MID, MIX, forces

    out.mkdir(parents=True, exist_ok=True)
    plant = make_quadrotor(dt=DT, N=CAP)[0]
    total = round((DURATION + SETTLE) / DT)
    assert total % STRIDE == 0
    runs = {}
    histories = {}
    for label, stop, slug in [
        ("PACES", "prefix", "prefix"),
        ("Full QR", "off", "full"),
        ("Full HOP", "hop", "hop"),
    ]:
        states = [ref(0).copy()]
        controls = []
        audited = []
        plans = []
        for step in range(0, total, STRIDE):
            now = step * DT
            preview = min(now + LOOKAHEAD, DURATION)
            F, jac, absolute = make_model(plant, MIX, forces, MID, quad_jacobian, preview)
            z = np.r_[states[-1] - ref(now), now - preview]
            np.testing.assert_allclose(absolute(z), states[-1], atol=1e-12)
            if step in (0, 60, 100, 160):
                u_test = np.array([0.1, -0.15, -0.02, 0.01])
                z_test = z.copy()
                # Audit away from the piecewise phase boundary.
                z_test[-1] += 0.003
                a, b = jac(F, [z_test], [u_test])
                an, bn = ddp.linearize_trajectory(F, z_test[None], u_test[None], eps=1e-5)
                err = max(np.max(np.abs(a[0] - an[0])), np.max(np.abs(b[0] - bn[0])))
                assert err < 1e-6, err
                audited.append(float(err))
            plan, trials, jacobians_formed = solve_query(ddp, qb, F, z, jac, label, stop)
            T = int(plan["T_star"])
            assert plan["T_hist"] and T >= STRIDE and len(trials) == PASSES
            best_pass = max(i for i, v in enumerate(trials) if v[-1])
            if label == "PACES" and step == round(CURVE_RELEASE / DT):
                X, U, chosen, _ = trials[best_pass]
                selected = audit_curve(
                    out / "certificate.csv",
                    F,
                    jac,
                    X,
                    U,
                    chosen,
                    Stage,
                    search,
                    recover_trajectory,
                    _wrap,
                )
                assert selected["T"] == T and selected["K"] == plan["scanned"][best_pass]
                selected["accepted_pass"] = best_pass + 1
            query_cost = ddp.cost_true(
                plan["X"], plan["U"], np.zeros(13), np.zeros(4), Q, R, QF, PRICE, T, WRAP
            )
            for i in range(STRIDE):
                t = (step + i) * DT
                u = plan["U"][i]
                next_state = plant(states[-1], MIX @ forces(u))
                next_state[3:6] += DT * disturbance(t)
                controls.append(u.copy())
                states.append(next_state)
            plans.append(
                {
                    "release_s": now,
                    "T": T,
                    "jacobians_formed": jacobians_formed,
                    "scanned": plan["scanned"],
                    "attempted": plan["attempted_horizons"],
                    "accepted": plan["T_hist"],
                    "accepted_pass": best_pass + 1,
                    "selected_nonlinear_cost": float(query_cost),
                }
            )
        x = np.array(states)
        us = np.array(controls)
        f = forces(us)
        assert np.all(np.isfinite(x)) and np.all((f >= 0) & (f <= MAX_MOTOR))
        tt = np.arange(total + 1) * DT
        targets = np.array([ref(t) for t in tt])
        err = np.linalg.norm(x[:, :3] - targets[:, :3], axis=1)
        # Independently replay all recorded motor commands and disturbed physical states.
        replay = ref(0).copy()
        for k, u in enumerate(us):
            replay = plant(replay, MIX @ forces(u))
            replay[3:6] += DT * disturbance(k * DT)
            np.testing.assert_allclose(replay, x[k + 1], atol=1e-12, rtol=0)
        with (out / (slug + ".csv")).open("w", newline="") as stream:
            wr = csv.writer(stream, lineterminator="\n")
            wr.writerow(
                [
                    "k",
                    "time_s",
                    "x",
                    "y",
                    "z",
                    "vx",
                    "vy",
                    "vz",
                    "roll",
                    "pitch",
                    "yaw",
                    "p",
                    "q",
                    "r",
                    "ref_x",
                    "ref_y",
                    "ref_z",
                    "u0",
                    "u1",
                    "u2",
                    "u3",
                    "f0_N",
                    "f1_N",
                    "f2_N",
                    "f3_N",
                    "disturbance_ay_m_s2",
                ]
            )
            for k, t in enumerate(tt):
                cmd = [""] * 9 if k == total else [*us[k], *f[k], disturbance(t)[1]]
                wr.writerow([k, t, *x[k], *targets[k, :3], *cmd])
        with (out / (slug + "_releases.json")).open("w") as stream:
            json.dump(plans, stream, indent=1)
        jac_count = sum(p["jacobians_formed"] for p in plans)
        runs[label] = {
            "releases": len(plans),
            "steps": total,
            "jacobian_pairs": jac_count,
            "duration_s": float(tt[-1]),
            "length_m": float(np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1).sum()),
            "max_speed_m_s": float(np.linalg.norm(x[:, 3:6], axis=1).max()),
            "rmse_position_m": float(np.sqrt(np.mean(err**2))),
            "max_position_error_m": float(err.max()),
            "lap_end_displacement_m": float(
                np.linalg.norm(x[round(DURATION / DT), :3] - x[0, :3])
            ),
            "lap_end_speed_m_s": float(np.linalg.norm(x[round(DURATION / DT), 3:6])),
            "end_displacement_m": float(np.linalg.norm(x[-1, :3] - x[0, :3])),
            "final_speed_m_s": float(np.linalg.norm(x[-1, 3:6])),
            "min_alt_m": float(x[:, 2].min()),
            "max_alt_m": float(x[:, 2].max()),
            "min_motor_N": float(f.min()),
            "max_motor_N": float(f.max()),
            "upper_motor_bound_N": MAX_MOTOR,
            "max_derivative_check_error": max(audited),
            "crossing": crossing(x),
            "start_position_m": x[0, :3].tolist(),
            "rightmost_position_m": x[np.argmax(x[:, 0]), :3].tolist(),
            "rightmost_rise_from_start_m": float(x[np.argmax(x[:, 0]), 2] - x[0, 2]),
        }
        histories[label] = (x, us, plans)
        print(label, runs[label], flush=True)
    x, u, p = histories["PACES"]
    xf, uf, pf = histories["Full QR"]
    assert all(
        a["T"] == b["T"] and a["attempted"] == b["attempted"] and a["accepted"] == b["accepted"]
        for a, b in zip(p, pf)
    )
    np.testing.assert_allclose(x, xf, atol=1e-9, rtol=0)
    np.testing.assert_allclose(u, uf, atol=1e-9, rtol=0)
    xh, uh, ph = histories["Full HOP"]
    assert all(
        a["T"] == b["T"] and a["attempted"] == b["attempted"] and a["accepted"] == b["accepted"]
        for a, b in zip(p, ph)
    )
    np.testing.assert_allclose(x, xh, atol=1e-9, rtol=0)
    np.testing.assert_allclose(u, uh, atol=1e-9, rtol=0)
    summary = {
        "hop_commit": HOP_COMMIT,
        "dt": DT,
        "horizon_cap": CAP,
        "horizon_min": MINIMUM,
        "release_period_s": STRIDE * DT,
        "preview_s": LOOKAHEAD,
        "reference_duration_s": DURATION,
        "passes": PASSES,
        "time_price": PRICE,
        "running_diagonal": Q.diagonal().tolist(),
        "terminal_diagonal": QF.diagonal().tolist(),
        "control_diagonal": R.diagonal().tolist(),
        "max_paired_state_difference": float(np.max(abs(x - xf))),
        "max_paired_control_difference": float(np.max(abs(u - uf))),
        "max_paired_hop_state_difference": float(np.max(abs(x - xh))),
        "max_paired_hop_control_difference": float(np.max(abs(u - uh))),
        "validated_release_pairs": len(p),
        "selected_certificate": selected,
        "runs": runs,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(selected), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.hop.resolve(), args.out)
