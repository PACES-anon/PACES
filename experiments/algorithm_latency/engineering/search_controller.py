"""Explicit frozen request with only the search scheduling call replaced.

The parent supplies the complete shared-face AVX candidate and SQP backends.
No old globals are patched and no code is dynamically evaluated at runtime.
"""
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen import controller as canonical, bounds
from experiments.shared_face import controller as frozen
from . import search_schedule as screening

SCHEDULES = ((3, 3), (1, 3), (1, 1))


def scheduling(free_min=3, face_min=3):
    if (type(free_min) is not int or type(face_min) is not int or
            (free_min, face_min) not in SCHEDULES):
        raise ValueError("Use a preregistered free/face scheduling pair")
    return free_min, face_min


class Controller(frozen.Controller):
    def __init__(self, mode, config, generated, *, free_min=3, face_min=3):
        self.search_schedule = scheduling(free_min, face_min)
        super().__init__(mode, config, generated)
        self.metadata.update(search_schedule={"free_min": free_min, "face_min": face_min},
            request_algorithm="Explicit frozen runtime_tail request; search call gains scheduling parameters",
            scheduling_scope="Original guards/solves/refinement; one existing free and one existing face callback")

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
                                     self.gain, self.bounder, policy="lazy",
                                     free_min=self.search_schedule[0], face_min=self.search_schedule[1])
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


def make_controller(mode, config, generated, *, free_min=3, face_min=3):
    scheduling(free_min, face_min)
    # Full and fixed use exactly the original factory; no altered search path.
    if mode == "previous_paces":
        # This engineering comparison's previous arm is shared-face PACES,
        # not the dispatch comparator from the historical shared-face study.
        return frozen.make_controller("paces", config, generated)
    if mode in ("full", "fixed_refined"):
        return frozen.make_controller(mode, config, generated)
    if mode != "paces":
        raise ValueError(mode)
    return Controller(mode, deepcopy(config), Path(generated)/"shared",
                      free_min=free_min, face_min=face_min)
