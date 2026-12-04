"""Development-declared algorithm updates with one shared Full/PACES problem.

Constraint data, objectives, horizon grid, solver tolerances/caps and fresh
validation are unchanged. Nominal continuation and SQP costate initialization
are explicitly declared algorithm changes; screening alone distinguishes the
current Full and PACES arms. Historical controllers remain immutable.
"""
from copy import deepcopy
from itertools import product
from pathlib import Path
from time import perf_counter_ns, thread_time_ns
import numpy as np

from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen import controller as canonical, bounds
from experiments.shared_face import controller as baseline
from .engineering import search_schedule as screening
from .engineering.sqp_backend import Refiner as CostateRefiner
from .engineering.nominal_tail import FeedbackTail

PREVIOUS_CONFIG = deepcopy(baseline.SHARED_FACE_CONFIG)
# Formal runs must obtain the selected complete configuration from its sealed
# engineering selection file. There is no implicit candidate chosen here.
ALGORITHM_CONFIG = None
SCHEDULES = ((3,3),(1,3),(1,1))
EXTRA_KEYS = {"certificate_schedule","proposal_costate_seed","nominal_tail"}


def configuration(config):
    value = deepcopy(dict(config))
    if set(value) != set(PREVIOUS_CONFIG) | EXTRA_KEYS:
        raise ValueError("Declare exactly the fixed base and three algorithm choices")
    if {k:value[k] for k in PREVIOUS_CONFIG} != PREVIOUS_CONFIG:
        raise ValueError("Original problem, constraints or numerical settings changed")
    baseline.configuration({k:value[k] for k in PREVIOUS_CONFIG})
    schedule = value["certificate_schedule"]
    if (not isinstance(schedule,dict) or set(schedule)!={"free_min","face_min"}
            or any(type(v) is not int for v in schedule.values())
            or (schedule["free_min"],schedule["face_min"]) not in SCHEDULES):
        raise ValueError("Unknown certificate scheduling choice")
    if type(value["proposal_costate_seed"]) is not bool or value["nominal_tail"] not in ("zero","feedback"):
        raise ValueError("Unknown costate/nominal choice")
    return value


def candidates():
    return {f"free{free}_face{face}_pi{int(pi)}_{tail}":
            configuration(PREVIOUS_CONFIG | {"certificate_schedule":{"free_min":free,"face_min":face},
                "proposal_costate_seed":pi,"nominal_tail":tail})
            for (free,face),pi,tail in product(SCHEDULES,(False,True),("zero","feedback"))}


class Controller(baseline.Controller):
    def __init__(self,mode,config,generated):
        value=configuration(config)
        super().__init__(mode,deepcopy(PREVIOUS_CONFIG),generated)
        if value["proposal_costate_seed"]:
            self.refiners={n:CostateRefiner(refiner) for n,refiner in self.refiners.items()}
        self.nominal_tail=(FeedbackTail(self.native,self.gain,generated)
                           if value["nominal_tail"]=="feedback" else None)
        self.config=value
        self.metadata.update(config=deepcopy(value),
            study="certificate scheduling, proposal costates and causal feedback continuation",
            request_algorithm="same Full/PACES nominal, selected canonical QP and nonlinear refinement",
            certificate_schedule=deepcopy(value["certificate_schedule"]),
            proposal_costate_seed=value["proposal_costate_seed"],
            nominal_tail=None if self.nominal_tail is None else self.nominal_tail.metadata,
            refiners={str(n):refiner.metadata for n,refiner in self.refiners.items()},
            previous_controller="frozen shared-face PACES on the same AVX runtime")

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
                if self.nominal_tail is None:
                    nominal_x = self.native.rollout(observed, nominal_u)
                else:
                    prefix = 0 if self.previous is None else max(0, min(self.cap, len(self.previous)-elapsed_stages))
                    nominal_u, nominal_x = self.nominal_tail.rollout(observed, nominal_u, prefix, physical.GOAL)
            except ArithmeticError:
                nominal_u = np.zeros_like(nominal_u)
                nominal_x = self.native.rollout(observed, nominal_u)
                result["warm_rollout_reset"] = True
            if self.nominal_tail is not None:
                result["initial_controls"] = nominal_u.copy()
                result["nominal_tail_policy"] = "saturated_feedback"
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
                                     free_min=self.config["certificate_schedule"]["free_min"],
                                     face_min=self.config["certificate_schedule"]["face_min"])
            searched = perf_counter_ns()
            cpu_searched = thread_time_ns()
            result["search_trace"].append(found.trace | {
                "nominal_controls":nominal_u, "screening_policy":"lazy",
                "certificate_engine":self.config["certificate_engine"]})
            N = found.horizon
            seed_options = ({"seed_pi": found.solution["multipliers"]}
                            if self.config["proposal_costate_seed"] else {})
            refined = self.refiners[N].request(observed, elapsed_stages=elapsed_stages,
                                               seed_u=found.solution["controls"], reset_memory=True,
                                               **seed_options)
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


def make_controller(mode,config,generated):
    if mode=="previous_paces":
        if config!=PREVIOUS_CONFIG:
            raise ValueError("Previous arm must use its complete frozen shared-face configuration")
        return baseline.make_controller("paces",deepcopy(PREVIOUS_CONFIG),generated)
    value=configuration(config)
    if mode=="fixed_refined":
        return baseline.make_controller(mode,deepcopy(PREVIOUS_CONFIG),generated)
    if mode not in ("paces","full"):
        raise ValueError(mode)
    return Controller(mode,value,Path(generated)/"shared")
