"""Arm labels only: reuse every previously frozen numerical controller."""
from copy import deepcopy

from experiments.certificate_budget import controller as budget
from experiments.numerical_certification import controller as strict

MODES = ("fixed_refined", "previous_paces", "full", "paces")
FACTORY = "experiments.certificate_closed_loop.factory:make_controller"
SEARCH_MODES = {"full": "full", "previous_paces": "paces", "paces": "combined"}


def configuration(config):
    return budget.configuration(config)


def make_controller(mode, config, generated):
    """Keep the canonical declaration, initialization, constraints and precision."""
    value = configuration(config)
    if mode == "fixed_refined":
        active = strict.make_controller(mode, value, generated)
    elif mode in SEARCH_MODES:
        active = budget.make_controller(SEARCH_MODES[mode], value, generated)
    else:
        raise ValueError("Unregistered strict closed-loop arm: " + str(mode))
    active.metadata.update(closed_loop_arm=mode, closed_loop_config=deepcopy(value),
                           closed_loop_factory=FACTORY,
                           closed_loop_frozen_backend=("fixed_refined" if mode == "fixed_refined"
                                                       else SEARCH_MODES[mode]))
    return active
