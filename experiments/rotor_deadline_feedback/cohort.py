"""Frozen physical starts and order for the deadline-coupled hover study."""
import numpy as np
from experiments.rotor_feedback import cohort as old

MODES = ("full", "window", "fast")
BUDGETS = (50, 100)
NEW_NAMESPACE = (20261113, 5149)
PHASES = ("primary", "reverse")
GROUPS = ("historical", "heldout")


def states():
    heldout = []
    for i in range(12):
        gen = np.random.default_rng(np.random.SeedSequence((*NEW_NAMESPACE, i)))
        x = np.zeros(12)
        x[:2] = gen.choice([-1., 1.], 2) * gen.uniform(1.1, 2.2, 2)
        x[2] = 1. + gen.uniform(1.1, 2.2)
        x[3:6] = gen.uniform(-.3, .3, 3)
        x[6:8] = gen.uniform(-.12, .12, 2)
        x[8] = gen.uniform(-.12, .12)
        heldout.append(x)
    return {"historical":old.starts(), "heldout":heldout}


def family(group, index):
    return "mild" if group=="historical" and index<6 else "demanding"


def schedule(phase):
    order = []
    for i in range(12):
        # Keep comparator episodes close in wall time; alternate dataset order.
        groups = GROUPS if i%2==0 else GROUPS[::-1]
        for group in groups:
            g = GROUPS.index(group)
            budgets = BUDGETS if (i+g)%2==0 else BUDGETS[::-1]
            for budget in budgets:
                b = BUDGETS.index(budget)
                shift = (i+b+g)%3
                modes = MODES[shift:] + MODES[:shift]
                if (i//3+b+g)%2:
                    modes = modes[::-1]
                order.extend((group,i,budget,m) for m in modes)
    if phase=="primary":
        return order
    if phase=="reverse":
        return [item for item in reversed(order) if item[2]==50]
    raise ValueError(f"Unknown timing phase {phase}")
