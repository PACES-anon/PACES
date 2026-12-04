"""Prespecified mild and demanding hover states and counterbalanced method order."""
import numpy as np

PRICES = (0.05, 0.20)
METHODS = ("full", "actuator_fresh", "actuator_reused", "combined_fresh", "combined_reused",
           "actuator_condensed", "combined_condensed", "combined_canonical")
N_STARTS = 24
SEED_NAMESPACE = (20261111, 817)
COST_RTOL = 1e-8
QUEUE_ATOL_N = 1e-6


def states():
    values = []
    for i in range(N_STARTS):
        rng = np.random.default_rng(np.random.SeedSequence([*SEED_NAMESPACE, i]))
        mild = i < N_STARTS // 2
        xy, z, speed, tilt, yaw = ((0.2, 0.6), (0.25, 0.65), 0.1, 0.04, 0.08) if mild else (
            (1.1, 2.2), (1.1, 2.2), 0.3, 0.12, 0.12
        )
        state = np.zeros(12)
        state[:2] = rng.choice([-1., 1.], 2) * rng.uniform(*xy, 2)
        state[2] = rng.uniform(*z)
        state[3:6] = rng.uniform(-speed, speed, 3)
        state[6:8] = rng.uniform(-tilt, tilt, 2)
        state[8] = rng.uniform(-yaw, yaw)
        values.append(state)
    return values


def schedule():
    forward = []
    for i in range(N_STARTS):
        prices = (0, 1) if i % 2 == 0 else (1, 0)
        for j in prices:
            shift = (2 * i + j) % len(METHODS)
            forward.extend((i, j, arm) for arm in METHODS[shift:] + METHODS[:shift])
    return forward + forward[::-1]
