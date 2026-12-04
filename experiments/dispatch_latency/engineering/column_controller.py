"""Preserve the complete planner while changing independent certificate columns.

All numerical search, candidate QPs, refinement, fallback, tolerances and final
queue validation remain inherited. The optional dependency-runtime experiment
is selected by the process environment, never by changing numerical options.
"""
from copy import deepcopy
from pathlib import Path

from experiments.refinement_latency import controller as previous
from experiments.refinement_latency.backend import Refiner
from .column_bounds import NativeBounds

PREVIOUS_CONFIG = deepcopy(previous.REFINEMENT_CONFIG)
DISPATCH_CONFIG = PREVIOUS_CONFIG | {"bound_engine": "contiguous_columns"}


def configuration(config):
    value = deepcopy(dict(config))
    if value != DISPATCH_CONFIG or type(value.get("refinement_qp_warm_start")) is not int:
        raise ValueError("Use the registered dispatch implementation without changing numerical settings")
    inherited = value | {"bound_engine": PREVIOUS_CONFIG["bound_engine"]}
    if previous.configuration(inherited) != PREVIOUS_CONFIG:
        raise ValueError("Objective, constraints, initialization and precision must remain fixed")
    return value


class Controller(previous.Controller):
    def __init__(self, mode, config, generated):
        selected = configuration(config)
        super().__init__(mode, deepcopy(PREVIOUS_CONFIG), generated)
        self.config = selected
        if mode == "paces":
            self.bounder = NativeBounds(generated, bound_engine="contiguous_columns",
                                       stop_on_exclusion=True, pointer_mode="address")
        self.metadata.update(config=selected,
            bounds=None if self.bounder is None else self.bounder.metadata,
            study="first-command dispatch and independent certificate-column scheduling",
            request_algorithm="inherited immutable runtime_tail.Controller.request",
            numerical_contract="unchanged proposal QPs, exact SQP and original-seed fallback; identical complete queue required")


def make_controller(mode, config, generated):
    directory = Path(generated) / "shared"
    if mode == "previous_paces":
        if config != PREVIOUS_CONFIG:
            raise ValueError("Preceding PACES must retain its complete frozen configuration")
        return previous.Controller("paces", deepcopy(PREVIOUS_CONFIG), directory)
    value = configuration(config)
    if mode == "fixed_refined":
        return Refiner(30, generated=directory / "refinement", config=value["refiner"],
                       io_mode="batched", pointer_mode="address", output_mode="arrays")
    if mode not in ("full", "paces"):
        raise ValueError(mode)
    return Controller(mode, value, directory)
