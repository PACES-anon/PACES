"""Fixed initial states and crossed schedule for nonlinear hover capture."""
import numpy as np

BUDGETS = (50, 100)
ARMS = ("fresh", "canonical")
TICK_NS = 5_000_000
PERIOD = 40
SLOT = 10
RELEASES = 20
N = 12


def starts():
    states = []
    for i in range(N):
        rng = np.random.default_rng(np.random.SeedSequence((20261111, 931, i)))
        lo, hi, zlo, zhi, vel, tilt, yaw = ((.2, .6, .25, .65, .1, .04, .08) if i < 6
                                             else (1.1, 2.2, 1.1, 2.2, .3, .12, .12))
        x = np.zeros(12)
        x[:2] = rng.choice([-1., 1.], 2) * rng.uniform(lo, hi, 2)
        x[2] = 1. + rng.uniform(zlo, zhi)
        x[3:6] = rng.uniform(-vel, vel, 3)
        x[6:8] = rng.uniform(-tilt, tilt, 2)
        x[8] = rng.uniform(-yaw, yaw)
        states.append(x)
    return states


def schedule(cohort):
    order = []
    for i in range(N):
        budgets = BUDGETS if i % 2 == 0 else BUDGETS[::-1]
        for budget in budgets:
            arms = ARMS if (i + BUDGETS.index(budget)) % 2 == 0 else ARMS[::-1]
            order.extend((i, budget, arm) for arm in arms)
    if cohort == "primary":
        return order
    if cohort == "reverse":
        return [item for item in reversed(order) if item[1] == 50]
    raise ValueError("Unknown cohort")
