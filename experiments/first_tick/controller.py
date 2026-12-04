"""Identical decisions with scalar-order multirhs bounds and batched SQP I/O.

The canonical request, search schedule, QP family, exact-SQP/fallback algorithm,
constraints, precision, and final queue validation remain unchanged. Only the
certificate kernel layout and public-acados-API dispatch are replaced.
"""
from pathlib import Path

from experiments.execution_tail import controller as previous
from experiments.runtime_tail.native_backend import NativeFlight, QpPool
from experiments.nonlinear_screen import controller as canonical
from .backend import Refiner
from .native_bounds import NativeBounds

PREVIOUS_CONFIG = previous.PREVIOUS_CONFIG | {"bound_engine":"prepared", "stop_on_exclusion":True}
FIRST_TICK_CONFIG = PREVIOUS_CONFIG | {"refinement_io":"batched", "bound_engine":"multirhs"}


def configuration(config):
    value = dict(config)
    if value != FIRST_TICK_CONFIG:
        raise ValueError("Use the single frozen first-tick implementation; numerical settings cannot change")
    canonical_config = value | {"refinement_io":"prepared", "bound_engine":"prepared"}
    if previous.configuration(canonical_config) != PREVIOUS_CONFIG:
        raise ValueError("Objective, constraints, initialization and precision must remain fixed")
    return value


class Controller(previous.Controller):
    def __init__(self, mode, config, generated):
        if mode not in ("full", "paces"):
            raise ValueError(mode)
        self.mode, self.config = mode, configuration(config)
        self.horizons, self.cap = tuple(range(30, 61, 5)), 60
        self.native = NativeFlight(generated, pointer_mode="address", output_mode="arrays")
        self.pool = QpPool(self.horizons, generated, native=self.native)
        self.gain = canonical.hover_gain()
        self.bounder = (NativeBounds(generated, bound_engine="multirhs", stop_on_exclusion=True,
                                    pointer_mode="address") if mode == "paces" else None)
        self.refiners = {n:Refiner(n, generated=Path(generated)/"refinement", native=self.native,
                                  config=self.config["refiner"], io_mode="batched",
                                  pointer_mode="address", output_mode="arrays") for n in self.horizons}
        self.metadata = {
            "mode":mode, "config":self.config, "horizons":self.horizons,
            "study":"first-command latency and cycle-balanced repeated tails",
            "scope":"canonical affine-QP selection followed by unchanged exact SQP and original-seed fallback",
            "physical_evaluation_price":.05,
            "postsolve_validation":"unchanged full nonlinear queue validation inside timed_request",
            "native":self.native.metadata, "pool":self.pool.metadata,
            "bounds":None if self.bounder is None else self.bounder.metadata,
            "refiners":{str(n):c.metadata for n,c in self.refiners.items()},
            "request_algorithm":"inherited immutable runtime_tail.Controller.request",
            "canonical_backend":"QP condensing ten; exact-SQP condensing five; unchanged tolerances and reset"}
        self.reset()


def make_controller(mode, config, generated):
    directory = Path(generated)/"shared"
    if mode == "previous_paces":
        if config != PREVIOUS_CONFIG:
            raise ValueError("Preceding PACES must retain its complete frozen configuration")
        return previous.Controller("paces", PREVIOUS_CONFIG, directory)
    value = configuration(config)
    if mode == "fixed_refined":
        return Refiner(30, generated=directory/"refinement", config=value["refiner"],
                       io_mode="batched", pointer_mode="address", output_mode="arrays")
    if mode not in ("full", "paces"):
        raise ValueError(mode)
    return Controller(mode, value, directory)
