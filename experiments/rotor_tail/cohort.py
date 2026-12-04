"""Fresh motor-limited hover states and paired native-sweep order."""
from dataclasses import replace

import numpy as np

from experiments.persson_ldl.problem import Input
from experiments.adaptive_reach.planner import model_key
from experiments.multistep_reach import flight
from experiments.rotor_reuse.cohort import PRICES

METHODS = ("full", "previous", "tightened", "restart_full", "window_old", "window")
STARTS = 24
SEED_NAMESPACE = (20261111, 1523)


def inputs():
    template = flight.cases()[0]
    items = []
    for i in range(STARTS):
        gen = np.random.default_rng(np.random.SeedSequence([*SEED_NAMESPACE, i]))
        state = np.zeros(12)
        state[:2] = gen.choice([-1., 1.], 2) * gen.uniform(1.1, 2.2, 2)
        state[2] = gen.uniform(1.1, 2.2)
        state[3:6] = gen.uniform(-.3, .3, 3)
        state[6:8] = gen.uniform(-.12, .12, 2)
        state[8] = gen.uniform(-.12, .12)
        for price in PRICES:
            label = f"demanding-{i:02d}-w{price:g}"
            case = replace(template, name=label, price=price, x0=state.copy())
            items.append(Input("rotor", label, "demanding", case, model_key(case)))
    return items


def schedule(count):
    """Rotate arm order across inputs, reverse each complete sequence."""
    jobs = []
    for block in range(2):
        forward = []
        for i in range(count):
            offset = (i+block) % len(METHODS)
            arms = METHODS[offset:] + METHODS[:offset]
            if (i//len(METHODS)+block) % 2:
                arms = arms[::-1]
            forward.extend((i,arm) for arm in arms)
        jobs.extend((i,arm,2*block+1) for i,arm in forward)
        jobs.extend((i,arm,2*block+2) for i,arm in reversed(forward))
    return jobs
