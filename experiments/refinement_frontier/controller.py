"""Separate local-QP screening from the curvature used in nonlinear refinement.

The candidate objectives, lower bounds and canonical QP outputs are inherited
unchanged. Only the selected candidate is refined by the configured SQP solver.
The equally configured fixed-N anchor exposes benefits due to the SQP backend.
"""
from pathlib import Path

from experiments.nonlinear_screen import controller as previous
from experiments.nonlinear_screen.backend import FastNmpc, NativeFlight, QpPool
from experiments.nonlinear_screen.native_bounds import NativeBounds

from .backend import Refiner, configuration as refinement_configuration

DEVELOPMENT_CONFIGS = [
    previous.DEFAULT | {"refiner": {
        "hessian": hessian, "regularization": "NO_REGULARIZE",
        "condensing_horizon": condensed,
    }}
    for hessian, condensed in (("GAUSS_NEWTON", 10), ("EXACT", 5), ("EXACT", 10))
]


def configuration(config):
    value = previous.configuration(config)
    if value["strategy"] != "proposal" or value["n_min"] != 30:
        raise ValueError("This experiment keeps the selected proposal grid 30:5:60")
    if "refiner" not in value:
        raise ValueError("Declare the nonlinear refinement configuration")
    if set(value) != set(previous.DEFAULT) | {"refiner"}:
        raise ValueError("Unknown controller configuration option")
    value["refiner"] = refinement_configuration(value["refiner"])
    return value


class Controller(previous.Controller):
    def __init__(self, mode, config, generated):
        if mode not in ("full", "paces"):
            raise ValueError(mode)
        self.mode, self.config = mode, configuration(config)
        self.horizons = tuple(range(30, 61, 5))
        self.cap = max(self.horizons)
        self.native = NativeFlight(generated)
        self.pool = QpPool(self.horizons, generated, native=self.native)
        self.gain = previous.hover_gain()
        self.bounder = NativeBounds(generated) if mode == "paces" else None
        self.refiners = {n: Refiner(n, generated=Path(generated)/"refinement",
                                   native=self.native, config=self.config["refiner"])
                         for n in self.horizons}
        self.metadata = {
            "mode": mode, "config": self.config, "horizons": self.horizons,
            "scope": "unchanged certified local-QP proposals; configured nonlinear SQP refinement",
            "screening_source": "experiments.nonlinear_screen.controller.search",
            "nonlinear_update_source": "experiments.nonlinear_screen.controller.Controller.request",
            "claim": "full/PACES local selection and deterministic refined controls; not global NLP optimality",
            "native": self.native.metadata, "pool": self.pool.metadata,
            "bounds": self.bounder.metadata if self.bounder is not None else None,
            "refiners": {str(n): c.metadata for n, c in self.refiners.items()},
        }
        self.reset()


def make_controller(mode, config, generated):
    config = configuration(config)
    directory = Path(generated)/mode
    if mode == "native_sqp":
        return FastNmpc(30, generated=directory)
    if mode == "previous_paces":
        return previous.Controller("paces", previous.DEFAULT, directory)
    if mode == "fixed_refined":
        return Refiner(30, generated=directory, config=config["refiner"])
    return Controller(mode, config, directory)
