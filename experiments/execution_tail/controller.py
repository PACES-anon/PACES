"""Reduce certificate work at the unchanged runtime-tail planning problem.

All canonical candidate QPs, nonlinear refinement and complete validation are
inherited unchanged. Only native certificate implementation and whether to stop
an already-excluded target's auxiliary witness work are configurable.
"""
from pathlib import Path

from experiments.runtime_tail import controller as previous
from experiments.runtime_tail.backend import Refiner
from .native_bounds import NativeBounds

PREVIOUS_CONFIG = previous.PREVIOUS_CONFIG | {"pointer_mode":"address", "output_mode":"arrays"}
DEVELOPMENT_CONFIGS = [PREVIOUS_CONFIG | {"bound_engine":engine,"stop_on_exclusion":stop}
                      for engine in ("reference","prepared","specialized") for stop in (False,True)]
CANDIDATE_MODES = tuple(f"candidate_{index:02d}" for index in range(len(DEVELOPMENT_CONFIGS)))


def configuration(config):
    value = dict(config)
    if set(value) != set(PREVIOUS_CONFIG) | {"bound_engine","stop_on_exclusion"}:
        raise ValueError("Declare only the registered certificate implementation settings")
    base = previous.configuration({key:value[key] for key in PREVIOUS_CONFIG})
    if base != PREVIOUS_CONFIG:
        raise ValueError("Objective, constraints, canonical solvers and precision must remain fixed")
    if value["bound_engine"] not in ("reference","prepared","specialized"):
        raise ValueError("Unknown certificate implementation")
    if type(value["stop_on_exclusion"]) is not bool:
        raise ValueError("stop_on_exclusion must be a boolean")
    return base | {"bound_engine":value["bound_engine"],"stop_on_exclusion":value["stop_on_exclusion"]}


class Controller(previous.Controller):
    def __init__(self, mode, config, generated):
        selected = configuration(config)
        super().__init__(mode, PREVIOUS_CONFIG, generated)
        self.config = selected
        if mode == "paces":
            self.bounder = NativeBounds(generated, bound_engine=selected["bound_engine"],
                                        stop_on_exclusion=selected["stop_on_exclusion"],
                                        pointer_mode="address")
        self.metadata.update(config=selected, bounds=None if self.bounder is None else self.bounder.metadata,
                             study="certificate preparation and constant-dimension kernels",
                             canonical_backend="unchanged runtime-tail QP condensing ten and exact-SQP condensing five",
                             output_identity="same canonical horizon and complete commands; certificate work can differ")


def make_controller(mode, config, generated):
    # Share dimension-only code/library artifacts, never opaque solver state or
    # request-dependent memories. Every controller owns its own native capsules.
    directory = Path(generated)/"shared"
    if mode == "previous_paces":
        if previous.configuration({key:config[key] for key in PREVIOUS_CONFIG}) != PREVIOUS_CONFIG:
            raise ValueError("Preceding PACES must retain its complete frozen configuration")
        return previous.Controller("paces", PREVIOUS_CONFIG, directory)
    value = configuration(config)
    if mode in CANDIDATE_MODES:
        expected = DEVELOPMENT_CONFIGS[CANDIDATE_MODES.index(mode)]
        if value != expected:
            raise ValueError("Candidate mode does not match the source-frozen registry")
        return Controller("paces", value, directory)
    if mode == "fixed_refined":
        return Refiner(30, generated=directory/"refinement", config=PREVIOUS_CONFIG["refiner"],
                       io_mode="prepared", pointer_mode="address", output_mode="arrays")
    if mode not in ("full","paces"):
        raise ValueError(mode)
    return Controller(mode, value, directory)
