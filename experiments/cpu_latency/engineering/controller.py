"""Engineering controller: only fresh linearization ownership changes.

The request below is an explicit copy of frozen runtime_tail.Controller.request.
An AST audit permits precisely one change: its LocalQuadraticModel constructor
is replaced by model_from_owned_linearization. No old globals are patched and
no executable code is generated at runtime. All model construction work remains
between the original linearization/search clocks inside the complete request.
"""
import hashlib
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen import controller as canonical
from experiments.nonlinear_screen import bounds
from experiments.tail_latency import screening
from experiments.shared_face import controller as previous
from .owned_model import model_from_owned_linearization


class Controller(previous.Controller):
    def __init__(self, mode, config, generated):
        super().__init__(mode, config, generated)
        self.metadata["model_storage_engineering"] = {
            "candidate": "transfer_fresh_native_linearization",
            "fields": ["A", "B", "d"],
            "eligibility": "fresh native owns-data contiguous aligned writable float64; disjoint arrays",
            "fallback": "original complete LocalQuadraticModel copies",
            "validation": "all original finite, shape, positivity, bounds and price checks retained",
            "numerical_options": "unchanged",
            "scope": "not admitted; complete request time includes ownership checks",
            "controller_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_source_sha256": hashlib.sha256(Path(__file__).with_name("owned_model.py").read_bytes()).hexdigest()}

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
            model = model_from_owned_linearization(A, B, d, observed, physical.GOAL,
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
    """Shared-face baseline or owned-linearization candidate, same AVX runtime."""
    if mode == "previous_paces":
        return previous.make_controller("paces", config, generated)
    if mode == "fixed_refined":
        return previous.make_controller(mode, config, generated)
    if mode not in ("full", "paces"):
        raise ValueError(mode)
    return Controller(mode, config, Path(generated)/"shared")
