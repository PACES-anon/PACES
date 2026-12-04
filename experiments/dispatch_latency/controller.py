"""Frozen planner and certificate inside the process-isolated HPIPM runtime.

Only the HPIPM implementation target changes. Candidate order, multirhs bounds,
proposal QPs, nonlinear refinement, constraints, tolerances and validation remain
inherited. Every current Full/PACES/fixed arm uses the attested AVX runtime.
"""
from copy import deepcopy
from pathlib import Path

from experiments.refinement_latency import controller as previous
from experiments.first_tick.native_bounds import NativeBounds
from experiments.runtime_tail.native_backend import NativeFlight, QpPool
from experiments.nonlinear_screen import controller as canonical
from experiments.refinement_latency.codegen import FLAGS
from .backend import Refiner, QP_WARM_START_CONTRACT
from .runtime import verify_runtime

PREVIOUS_CONFIG = deepcopy(previous.REFINEMENT_CONFIG)
DISPATCH_CONFIG = PREVIOUS_CONFIG | {"hpipm_target": "AVX"}


def configuration(config):
    value = deepcopy(dict(config))
    if value != DISPATCH_CONFIG or type(value.get("refinement_qp_warm_start")) is not int:
        raise ValueError("Use the registered dispatch implementation without changing numerical settings")
    inherited = {key:value[key] for key in PREVIOUS_CONFIG}
    if previous.configuration(inherited) != PREVIOUS_CONFIG:
        raise ValueError("Objective, constraints, initialization and precision must remain fixed")
    return value


class Controller(previous.Controller):
    def __init__(self, mode, config, generated):
        if mode not in ("full", "paces"):
            raise ValueError(mode)
        self.mode, self.config = mode, configuration(config)
        verify_runtime("AVX", require_loaded=False)
        self.horizons, self.cap = tuple(range(30, 61, 5)), 60
        self.native = NativeFlight(generated, pointer_mode="address", output_mode="arrays")
        self.pool = QpPool(self.horizons, generated, native=self.native)
        self.gain = canonical.hover_gain()
        self.bounder = (NativeBounds(generated, bound_engine="multirhs", stop_on_exclusion=True,
                                    pointer_mode="address") if mode == "paces" else None)
        self.refiners = {n:Refiner(n, generated=Path(generated)/"refinement", native=self.native,
                                  config=self.config["refiner"], io_mode="batched",
                                  pointer_mode="address", output_mode="arrays") for n in self.horizons}
        if any(item.metadata.get("qp_warm_start_contract") != QP_WARM_START_CONTRACT
               for item in self.refiners.values()):
            raise ValueError("Generated refiners do not share the registered cold-QP contract")
        attestation = verify_runtime("AVX", require_loaded=True)
        self.metadata = {
            "mode":mode, "config":self.config, "horizons":self.horizons,
            "study":"first-command dispatch using isolated HPIPM vector kernels",
            "scope":"canonical affine-QP selection followed by unchanged exact SQP and original-seed fallback",
            "physical_evaluation_price":.05,
            "postsolve_validation":"unchanged full nonlinear queue validation inside timed_request",
            "native":self.native.metadata, "pool":self.pool.metadata,
            "bounds":None if self.bounder is None else self.bounder.metadata,
            "refiners":{str(n):c.metadata for n,c in self.refiners.items()},
            "request_algorithm":"inherited immutable runtime_tail.Controller.request",
            "canonical_backend":"QP condensing ten; exact-SQP condensing five; unchanged tolerances and reset",
            "refinement_codegen":{"flags":FLAGS, "scope":"generated C only; process-isolated attested dependencies"},
            "isolated_runtime":attestation,
            "qp_warm_start_contract":dict(QP_WARM_START_CONTRACT)}
        self.reset()


def make_controller(mode, config, generated):
    directory = Path(generated) / "shared"
    if mode == "previous_paces":
        if config != PREVIOUS_CONFIG:
            raise ValueError("Preceding PACES must retain its complete frozen configuration")
        verify_runtime("GENERIC", require_loaded=False)
        result = previous.Controller("paces", deepcopy(PREVIOUS_CONFIG), directory)
        result.metadata["isolated_runtime"] = verify_runtime("GENERIC", require_loaded=True)
        return result
    value = configuration(config)
    if mode == "fixed_refined":
        return Refiner(30, generated=directory / "refinement", config=value["refiner"],
                       io_mode="batched", pointer_mode="address", output_mode="arrays")
    if mode not in ("full", "paces"):
        raise ValueError(mode)
    return Controller(mode, value, directory)
