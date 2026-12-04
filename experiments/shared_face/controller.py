"""Admitted shared-face prefixes in the otherwise frozen dispatch planner.

All arms use the same AVX dependency. The previous arm is dispatch PACES
itself, not dispatch's historical GENERIC comparator. No solver is changed.
"""
from copy import deepcopy
from pathlib import Path

from experiments.dispatch_latency import controller as previous
from .engineering.bounder import NativeBounds

PREVIOUS_CONFIG = deepcopy(previous.DISPATCH_CONFIG)
SHARED_FACE_CONFIG = PREVIOUS_CONFIG | {"certificate_implementation": "shared_face_prefix"}


def configuration(config):
    value = deepcopy(dict(config))
    if value != SHARED_FACE_CONFIG or type(value.get("refinement_qp_warm_start")) is not int:
        raise ValueError("Use the single registered shared-face configuration")
    if previous.configuration({key:value[key] for key in PREVIOUS_CONFIG}) != PREVIOUS_CONFIG:
        raise ValueError("Frozen objective, constraints, precision or solver settings changed")
    return value


class Controller(previous.Controller):
    def __init__(self, mode, config, generated):
        value = configuration(config)
        super().__init__(mode, deepcopy(PREVIOUS_CONFIG), generated)
        if mode == "paces":
            self.bounder = NativeBounds(generated, bound_engine="multirhs",
                                       stop_on_exclusion=True, pointer_mode="address")
        self.config = value
        self.metadata.update(config=deepcopy(value),
            study="shared first-face prefix propagation with unchanged AVX solvers",
            bounds=None if self.bounder is None else self.bounder.metadata,
            request_algorithm="inherited frozen dispatch request; only PACES bounder replaced",
            previous_controller="experiments.dispatch_latency.controller.Controller")


def make_controller(mode, config, generated):
    if mode == "previous_paces":
        if config != PREVIOUS_CONFIG:
            raise ValueError("Prior arm must be the complete frozen dispatch AVX PACES")
        return previous.make_controller("paces", deepcopy(PREVIOUS_CONFIG), generated)
    value = configuration(config)
    if mode == "fixed_refined":
        return previous.make_controller(mode, deepcopy(PREVIOUS_CONFIG), generated)
    if mode not in ("full", "paces"):
        raise ValueError(mode)
    return Controller(mode, value, Path(generated)/"shared")
