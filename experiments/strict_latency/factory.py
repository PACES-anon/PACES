"""Shared frozen numerical policy with faster verified interval endpoints.

Historical sources remain immutable. Every candidate uses the same QP/SQP
options, initialization, constraints and full output checks as the preceding
study. Only interval implementation and runtime ownership may change.
"""
from copy import deepcopy
from pathlib import Path

from experiments.certificate_budget import controller as budget
from experiments.certificate_reuse.controller import RequestVerifier
from experiments.numerical_certification import controller as strict
from . import interval_bounds

MODES = ("fixed_refined", "previous_paces", "full", "paces")
FACTORY = "experiments.strict_latency.factory:make_controller"
SEARCH_MODES = {"full": "full", "previous_paces": "combined", "paces": "combined"}
COLD_ORDERING_ENABLED = True


def configuration(config):
    return budget.configuration(config)


def make_controller(mode, config, generated):
    value = configuration(config)
    if mode == "fixed_refined":
        active = strict.make_controller(mode, value, generated)
    elif mode == "paces" and COLD_ORDERING_ENABLED:
        from . import search
        active = search.make_controller(value, generated, cold_bootstrap=True)
    elif mode in SEARCH_MODES:
        active = budget.make_controller(SEARCH_MODES[mode], value, generated)
    else:
        raise ValueError("Unregistered strict latency arm: " + str(mode))
    if mode in ("full", "paces"):
        engine = interval_bounds.prepare(Path(generated) / "endpoint_runtime", variant="neighbors")
        active.verifier = RequestVerifier(engine)
        active.metadata["numerical_certificate"] = deepcopy(engine.metadata)
    if mode != "previous_paces":
        from .backend import install_runtime_ownership
        install_runtime_ownership(active)
    active.metadata.update(
        closed_loop_arm=mode, closed_loop_config=deepcopy(value),
        closed_loop_factory=FACTORY,
        closed_loop_frozen_backend=("fixed_refined" if mode == "fixed_refined" else SEARCH_MODES[mode]),
        strict_latency_policy="unchanged per-horizon candidate and SQP policy; cold proposal ordering declared separately",
        strict_latency_cold_ordering=bool(mode == "paces" and COLD_ORDERING_ENABLED),
        strict_latency_interval=("checked_binary64_neighbors" if mode in ("full", "paces") else "frozen"),
    )
    return active
