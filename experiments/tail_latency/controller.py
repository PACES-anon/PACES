"""Fixed-objective tail-latency study with common canonical candidate solves.

Arrival price, horizon family, constraints, accuracy and nonlinear acceptance
are inherited unchanged. Only certificate work and prepared solver I/O differ.
"""
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen import controller as canonical
from experiments.nonlinear_screen import bounds
from experiments.nonlinear_screen.backend import NativeFlight, QpPool
from experiments.nonlinear_screen.native_bounds import NativeBounds
from experiments.horizon_policy import controller as previous
from experiments.horizon_policy import screening as reference_screening

from .backend import Refiner
from .screening_bounds import NativeBounds as EfficientBounds
from . import screening

PREVIOUS_CONFIG = previous.PREVIOUS_CONFIG | {"arrival_price":1., "screening_policy":"lazy"}
DEVELOPMENT_CONFIGS = [PREVIOUS_CONFIG | {"certificate_engine":engine, "refinement_io":io}
                       for engine in ("reference", "forward", "stopped")
                       for io in ("reference", "prepared")]


def configuration(config):
    value = dict(config)
    if set(value) != set(PREVIOUS_CONFIG) | {"certificate_engine", "refinement_io"}:
        raise ValueError("Declare only the registered tail-latency parameters")
    base = previous.configuration({key:value[key] for key in PREVIOUS_CONFIG})
    if base != PREVIOUS_CONFIG:
        raise ValueError("Arrival price, refinement settings and horizon family must remain fixed")
    if value["certificate_engine"] not in ("reference", "forward", "stopped"):
        raise ValueError("Unknown certificate engine")
    if value["refinement_io"] not in ("reference", "prepared"):
        raise ValueError("Unknown solver I/O mode")
    return base | {"certificate_engine":value["certificate_engine"],
                   "refinement_io":value["refinement_io"]}


class Controller(canonical.Controller):
    def __init__(self, mode, config, generated):
        if mode not in ("full", "paces"):
            raise ValueError(mode)
        self.mode, self.config = mode, configuration(config)
        self.horizons, self.cap = tuple(range(30, 61, 5)), 60
        self.native = NativeFlight(generated)
        self.pool = QpPool(self.horizons, generated, native=self.native)
        self.gain = canonical.hover_gain()
        self.bounder = None
        if mode == "paces":
            self.bounder = (NativeBounds(generated) if self.config["certificate_engine"] == "reference"
                            else EfficientBounds(generated, stop_on_exclusion=self.config["certificate_engine"] == "stopped"))
        self.refiners = {n:Refiner(n, generated=Path(generated)/"refinement", native=self.native,
                                  config=self.config["refiner"], io_mode=self.config["refinement_io"])
                         for n in self.horizons}
        self.metadata = {
            "mode":mode, "config":self.config, "horizons":self.horizons,
            "scope":"exact selection within declared affine QP family, followed by shared nonlinear SQP",
            "claim":"identical full/PACES proposal and deterministic refined controls; no global NLP optimum",
            "physical_evaluation_price":.05,
            "postsolve_validation":"one common compiled full nonlinear rollout in timed_request",
            "native":self.native.metadata, "pool":self.pool.metadata,
            "bounds":None if self.bounder is None else self.bounder.metadata,
            "refiners":{str(n):c.metadata for n,c in self.refiners.items()}}
        self.reset()

    def request(self, state, elapsed_stages=4):
        began = perf_counter_ns()
        cpu_began = thread_time_ns()
        result = {"warm_started":self.previous is not None,
                  "episode_warm_started":self.previous is not None,
                  "elapsed_stages":elapsed_stages, "strategy":"proposal", "search_trace":[],
                  "line_search_rollouts":0, "planner_time_price":self.config["arrival_price"],
                  "previous_controls":None if self.previous is None else self.previous.tolist()}
        try:
            observed = physical.relative(np.array(state, dtype=float, copy=True))+physical.GOAL
            if not isinstance(elapsed_stages, (int, np.integer)) or elapsed_stages < 0:
                raise ValueError("Invalid actual warm-start shift")
            seed = 30 if self.previous is None else len(self.previous)
            seed = min(self.horizons, key=lambda n:(abs(n-seed), n))
            result["initial_horizon"] = seed
            nominal_u = canonical.extend_controls(self.previous, self.cap, elapsed_stages)
            result["initial_controls"] = nominal_u.tolist()
            try:
                nominal_x = self.native.rollout(observed, nominal_u)
            except ArithmeticError:
                nominal_u = np.zeros_like(nominal_u)
                nominal_x = self.native.rollout(observed, nominal_u)
                result["warm_rollout_reset"] = True
            initialized = perf_counter_ns()
            cpu_initialized = thread_time_ns()
            A, B, d = self.native.linearize(nominal_x, nominal_u)
            case = self.native.case
            model = bounds.LocalQuadraticModel(A, B, d, observed, physical.GOAL,
                                               case.q, case.r, case.qf, case.umin, case.umax,
                                               self.config["arrival_price"])
            linearized = perf_counter_ns()
            cpu_linearized = thread_time_ns()
            search = (reference_screening.search if self.config["certificate_engine"] == "reference"
                      else screening.search)
            found = search(model, self.pool, self.horizons, seed, self.mode,
                           self.gain, self.bounder, policy="lazy")
            searched = perf_counter_ns()
            cpu_searched = thread_time_ns()
            result["search_trace"].append(found.trace | {
                "nominal_controls":nominal_u, "screening_policy":"lazy",
                "certificate_engine":self.config["certificate_engine"]})
            N = found.horizon
            refined = self.refiners[N].request(observed, elapsed_stages=elapsed_stages,
                                               seed_u=found.solution["controls"], reset_memory=True)
            refined_at = perf_counter_ns()
            cpu_refined = thread_time_ns()
            result.update(refined)
            proposals = found.trace["candidate_solves"]
            refinement_qps = refined.get("qps", 0)
            result.update(qps=proposals+refinement_qps, proposal_qps=proposals,
                          refinement_qps=refinement_qps,
                          certificate_ns=found.trace["certificate_ns"])
            if "error" in refined:
                raise ArithmeticError(refined["error"])
            raw = np.asarray(refined["raw_controls"])
            if physical.motor_violation(raw) > physical.MAX_CORRECTION:
                raise ArithmeticError("Nonlinear refinement exceeds shared motor repair cap")
            controls = np.clip(raw, -physical.MID, physical.MID)
            self.previous = controls.copy()
            # The common timed wrapper validates every motor and rolls out the
            # complete nonlinear queue once, then assigns the repriced feasible J.
            result.update(T=N, queue=(controls+physical.MID).tolist(),
                          solver_nominal_J=refined["J"],
                          qps=proposals+refinement_qps, proposal_qps=proposals,
                          refinement_qps=refinement_qps, local_QP_J=found.trace["local_QP_J"],
                          outer_iterations=1, certificate_ns=found.trace["certificate_ns"],
                          policy_component_cpu_ns={"initialize":cpu_initialized-cpu_began,
                                                   "linearize":cpu_linearized-cpu_initialized,
                                                   "search":cpu_searched-cpu_linearized,
                                                   "refine":cpu_refined-cpu_searched,
                                                   "recover":thread_time_ns()-cpu_refined},
                          policy_component_ns={"initialize":initialized-began,
                                               "linearize":linearized-initialized,
                                               "search":searched-linearized,
                                               "refine":refined_at-searched,
                                               "recover":perf_counter_ns()-refined_at})
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.invalidate()
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["wall_ns"] = perf_counter_ns()-began
        return result


def make_controller(mode, config, generated):
    config = configuration(config)
    directory = Path(generated)/mode
    if mode in ("fixed_refined", "fixed_reference", "fixed_prepared"):
        io = (config["refinement_io"] if mode == "fixed_refined"
              else "reference" if mode == "fixed_reference" else "prepared")
        return Refiner(30, generated=directory, config=PREVIOUS_CONFIG["refiner"], io_mode=io)
    if mode == "previous_paces":
        return previous.Controller("paces", PREVIOUS_CONFIG, directory)
    return Controller(mode, config, directory)
