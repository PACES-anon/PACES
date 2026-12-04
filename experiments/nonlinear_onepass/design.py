"""Declared development data and a separately seeded nonlinear validation set."""

import numpy as np

METHODS = ("HOP", "PACES", "OnePass")
MAX_ITER = 31  # The tutorial runs max_iter + 1 outer passes.
WINDOWS = (5, 10, 20, 40, 80, 160)
VALIDATION_SEED = 20261112
PENDULUM_ANGLES = (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)


def random_quad_states(seed, count):
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(count):
        x = np.zeros(12)
        x[:3] = rng.uniform(-3, 3, 3)
        x[3:6] = rng.uniform(-0.25, 0.25, 3)
        x[6:9] = rng.uniform(-0.12, 0.12, 3)
        result.append(x.tolist())
    return result


def development_cases():
    original = np.zeros(12)
    original[:3] = 2
    return [
        {"case_id": name, "task": "quadrotor", "role": "development", "x0": x}
        for name, x in zip(
            ("tutorial", "old_seed2026_00", "old_seed2026_01"),
            [original.tolist(), *random_quad_states(2026, 2)],
            strict=True,
        )
    ]


def validation_cases():
    result = [
        {
            "case_id": f"quad_{i:02d}",
            "task": "quadrotor",
            "role": "new_seeded_validation",
            "x0": x,
        }
        for i, x in enumerate(random_quad_states(VALIDATION_SEED, 12))
    ]
    result += [
        {
            "case_id": f"pendulum_{i:02d}",
            "task": "pendulum",
            "role": "reused_secondary_validation",
            "x0": [angle, 0.0],
        }
        for i, angle in enumerate(PENDULUM_ANGLES)
    ]
    return result


def make_problem(case):
    if case["task"] == "quadrotor":
        from systems import make_quadrotor

        problem = list(make_quadrotor())
    elif case["task"] == "pendulum":
        from reproduction.pendulum_benchmark import make_pendulum

        problem = list(make_pendulum(case["x0"][0]))
    else:
        raise ValueError(f"Unknown task: {case['task']}")
    problem[1] = np.asarray(case["x0"], dtype=float)
    return problem


def success_metrics(task, error):
    if task == "quadrotor":
        fields = {
            "position_error_m": float(np.linalg.norm(error[:3])),
            "velocity_error_m_s": float(np.linalg.norm(error[3:6])),
            "attitude_error_rad": float(np.linalg.norm(error[6:9])),
            "angular_rate_error_rad_s": float(np.linalg.norm(error[9:])),
        }
        success = all(value <= 0.1 for value in fields.values())
    else:
        fields = {
            "angle_error_rad": float(abs(error[0])),
            "angular_rate_error_rad_s": float(abs(error[1])),
        }
        success = all(value <= 0.1 for value in fields.values())
    return {
        **fields,
        "success": success,
        "terminal_error_norm": float(np.linalg.norm(error)),
    }


def schedule(cases, methods=METHODS):
    primary = []
    for i, case in enumerate(cases):
        shifted = methods[i % len(methods) :] + methods[: i % len(methods)]
        primary.extend((case, method) for method in shifted)
    return [
        (order, case, method)
        for order, jobs in (("primary", primary), ("reverse", reversed(primary)))
        for case, method in jobs
    ]
