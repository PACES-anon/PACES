"""Allocation and recovery study with the frozen objective and numerical kernels.

Only native pointer ownership and array/list output representation change.
Every numerical check, canonical seed, tolerance and fallback remains timed.
"""
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen import controller as canonical
from experiments.nonlinear_screen import bounds
from experiments.tail_latency import controller as previous
from experiments.tail_latency import screening

from .backend import Refiner
from .native_backend import NativeFlight, QpPool
from .native_bounds import NativeBounds

PREVIOUS_CONFIG = previous.PREVIOUS_CONFIG | {"certificate_engine":"forward", "refinement_io":"prepared"}
DEVELOPMENT_CONFIGS = [PREVIOUS_CONFIG | {"pointer_mode":pointer, "output_mode":output}
                       for pointer in ("legacy", "address")
                       for output in ("legacy", "arrays")]
FIXED_ANCHORS = {f"fixed_{pointer}_{output}":(pointer, output)
                 for pointer in ("legacy", "address") for output in ("legacy", "arrays")}


def configuration(config):
    value = dict(config)
    if set(value) != set(PREVIOUS_CONFIG) | {"pointer_mode", "output_mode"}:
        raise ValueError("Declare only the registered runtime representation parameters")
    base = previous.configuration({key:value[key] for key in PREVIOUS_CONFIG})
    if base != PREVIOUS_CONFIG:
        raise ValueError("Objective, certificate engine and refinement settings must remain fixed")
    if value["pointer_mode"] not in ("legacy", "address"):
        raise ValueError("Unknown native pointer representation")
    if value["output_mode"] not in ("legacy", "arrays"):
        raise ValueError("Unknown return representation")
    return base | {"pointer_mode":value["pointer_mode"], "output_mode":value["output_mode"]}


class Controller(canonical.Controller):
    def __init__(self, mode, config, generated):
        if mode not in ("full", "paces"):
            raise ValueError(mode)
        self.mode, self.config = mode, configuration(config)
        self.horizons, self.cap = tuple(range(30, 61, 5)), 60
        self.native = NativeFlight(generated, pointer_mode=self.config["pointer_mode"],
                                   output_mode=self.config["output_mode"])
        self.pool = QpPool(self.horizons, generated, native=self.native)
        self.gain = canonical.hover_gain()
        self.bounder = None
        if mode == "paces":
            self.bounder = NativeBounds(generated, pointer_mode=self.config["pointer_mode"],
                                        stop_on_exclusion=False)
        self.refiners = {n:Refiner(n, generated=Path(generated)/"refinement", native=self.native,
                                  config=self.config["refiner"], io_mode="prepared",
                                  pointer_mode=self.config["pointer_mode"], output_mode=self.config["output_mode"])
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
                  "previous_controls":None if self.previous is None else (self.previous.copy() if self.config["output_mode"] == "arrays" else self.previous.tolist())}
        try:
            observed = physical.relative(np.array(state, dtype=float, copy=True))+physical.GOAL
            if not isinstance(elapsed_stages, (int, np.integer)) or elapsed_stages < 0:
                raise ValueError("Invalid actual warm-start shift")
            seed = 30 if self.previous is None else len(self.previous)
            seed = min(self.horizons, key=lambda n:(abs(n-seed), n))
            result["initial_horizon"] = seed
            nominal_u = canonical.extend_controls(self.previous, self.cap, elapsed_stages)
            result["initial_controls"] = (nominal_u.copy() if self.config["output_mode"] == "arrays" else nominal_u.tolist())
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
            found = screening.search(model, self.pool, self.horizons, seed, self.mode,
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
            result.update(T=N, queue=(controls+physical.MID) if self.config["output_mode"] == "arrays" else (controls+physical.MID).tolist(),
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
    if mode == "fixed_refined" or mode in FIXED_ANCHORS:
        pointer, output = (config["pointer_mode"], config["output_mode"]) if mode == "fixed_refined" else FIXED_ANCHORS[mode]
        return Refiner(30, generated=directory, config=PREVIOUS_CONFIG["refiner"],
                       io_mode="prepared", pointer_mode=pointer, output_mode=output)
    if mode == "previous_paces":
        return previous.Controller("paces", PREVIOUS_CONFIG, directory)
    return Controller(mode, config, directory)
