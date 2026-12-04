"""Development-only costate policies after the first grid failed closed P95.

No measured source is modified. This explicit request preserves the first-grid
request except for the declared refinement-options dispatch. Candidate factories
remain experimental until a separate source-bound selection has completed.
"""
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns, thread_time_ns
import numpy as np
from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen import controller as canonical, bounds
from experiments.algorithm_latency import controller as preceding
from experiments.algorithm_latency.engineering import search_schedule as screening

POLICIES=("none","qp_all","qp_skip_minimum_cold","qp_long","nonlinear")


def configuration(config):
    value=deepcopy(dict(config))
    if "costate_policy" not in value or value["costate_policy"] not in POLICIES:
        raise ValueError("Declare one experimental costate policy")
    base={k:v for k,v in value.items() if k!="costate_policy"}
    preceding.configuration(base)
    if base["proposal_costate_seed"]!=(value["costate_policy"]!="none"):
        raise ValueError("Costate activation and policy disagree")
    return value


class Controller(preceding.Controller):
    def __init__(self,mode,config,generated):
        value=configuration(config)
        base={k:v for k,v in value.items() if k!="costate_policy"}
        base["proposal_costate_seed"]=False
        super().__init__(mode,base,generated)
        if value["costate_policy"]!="none":
            from .nonlinear_costate import Refiner
            strategy="nonlinear" if value["costate_policy"]=="nonlinear" else "qp"
            self.refiners={n:Refiner(refiner,Path(generated)/"costate",strategy=strategy)
                           for n,refiner in self.refiners.items()}
        self.config=value
        self.metadata.update(config=deepcopy(value),
            study="Selective or nonlinear-trajectory costate initialization",
            costate_policy=value["costate_policy"],
            proposal_costate_seed=value["proposal_costate_seed"],
            refiners={str(n):refiner.metadata for n,refiner in self.refiners.items()},
            request_algorithm="First-grid request with explicit costate dispatch; original model, tolerances, resets, solve and recovery")

    def refinement_options(self,horizon,solution):
        policy=self.config["costate_policy"]
        if policy=="none":return {}
        if policy=="nonlinear":return {"compute_costates":True}
        if policy=="qp_skip_minimum_cold" and self.previous is None and horizon==self.horizons[0]:return {}
        if policy=="qp_long" and horizon==self.horizons[0]:return {}
        return {"seed_pi":solution["multipliers"]}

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
            seed_options = self.refinement_options(N, found.solution)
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
        return preceding.make_controller(mode,config,generated)
    value=configuration(config)
    if mode=="fixed_refined":
        return preceding.make_controller(mode,{k:v for k,v in value.items() if k!="costate_policy"},generated)
    if mode not in ("full","paces"):raise ValueError(mode)
    return Controller(mode,value,Path(generated)/"shared")
