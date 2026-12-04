"""Budget scheduling and multiplier-reuse variants of the frozen controller.

The current causal controller's model, solver, tolerance, recovery and costate
policy are retained. Only the local numerical reference ranking and certificate
interface change; both Full and PACES use verified feasible-cost upper scores.
Build interval kernels before requests and time all state-dependent validation.
"""
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns, thread_time_ns
import numpy as np
from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen import controller as canonical, bounds
from experiments.algorithm_latency.engineering import costate_variants as preceding
from experiments.algorithm_latency.engineering.causal_pilot import causal_lookahead_seed
from . import search as screening
from experiments.certificate_reuse import interval_bounds
from experiments.certificate_reuse.controller import RequestVerifier


def configuration(config):
    value=deepcopy(dict(config))
    if type(value.get("causal_pilot")) is not bool:
        raise ValueError("Declare the causal pilot as an explicit boolean")
    preceding.configuration({k:v for k,v in value.items() if k!="causal_pilot"})
    return value


def default_configuration():
    """Declared engineering starting point, not an admitted formal default."""
    value=preceding.preceding.candidates()["free3_face3_pi0_zero"]
    return configuration(value | {"costate_policy":"none","causal_pilot":True})


class Controller(preceding.Controller):
    def __init__(self,mode,config,generated,*,schedule_enabled=True,native_witness=False):
        value=configuration(config)
        super().__init__(mode,{k:v for k,v in value.items() if k!="causal_pilot"},generated)
        self.config=value
        self.verifier=RequestVerifier(interval_bounds.prepare(generated))
        self.schedule_enabled=bool(schedule_enabled)
        self.native_witness=bool(native_witness)
        if self.native_witness:
            from .witness import install_native_witnesses
            install_native_witnesses(self.bounder)
        self.verification_max_checks=2*len(self.horizons)+1
        self.metadata.update(config=deepcopy(value),
            study="Verified affine-QP certificate and upper-score numerical reference",
            numerical_certificate=self.verifier.engine.metadata,
            certificate_budget={"schedule_enabled":self.schedule_enabled,"native_witness":self.native_witness},
            verification_max_checks=self.verification_max_checks,
            candidate_ranking="verified feasible-cost upper then earliest horizon",
            causal_pilot=value["causal_pilot"],
            causal_pilot_history=["previous_controls length","actual elapsed_stages"],
            request_algorithm="Canonical candidate solves and refinement; strict verified exclusions; rank verified feasible-cost upper endpoints")

    def search_options(self,elapsed_stages):
        hint=(causal_lookahead_seed(None if self.previous is None else len(self.previous),
                                            elapsed_stages,self.horizons)
              if self.config["causal_pilot"] else None)
        return {"lookahead_seed":hint}

    def _request(self, state, elapsed_stages=4):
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
                                     self.gain, self.bounder, policy="verified",
                                     verifier=self.verifier,
                                     max_interval_checks=self.verification_max_checks,
                                     schedule_enabled=self.schedule_enabled,
                                     native_witness=self.native_witness,
                                     cold_start=self.previous is None,
                                     **self.search_options(elapsed_stages))
            searched = perf_counter_ns()
            cpu_searched = thread_time_ns()
            result["search_trace"].append(found.trace | {
                "nominal_controls":nominal_u, "screening_policy":"verified",
                "certificate_engine":"outward_binary64"})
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
                          verified_local_QP_upper=found.trace["selected_upper_score"],
                          numerical_reference=found.trace["ranking"],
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

    def request(self,state,elapsed_stages=4):
        began=perf_counter_ns()
        self.verifier.begin()
        try:
            result=self._request(state,elapsed_stages)
        finally:
            diagnostic=self.verifier.finish()
            witness_diagnostic=None
            if self.native_witness:
                from .witness import release_native_witnesses
                witness_diagnostic=release_native_witnesses(self.bounder)
        result["certificate_reuse"]=diagnostic
        if witness_diagnostic is not None:
            result["native_witness_reuse"]=witness_diagnostic
        for trace in result.get("search_trace",[]):
            trace["certificate_engine"]="outward_binary64_model_reuse"
        result["wall_ns"]=perf_counter_ns()-began
        return result


def make_controller(mode,config,generated):
    from experiments.certificate_reuse.controller import make_controller as cached
    if mode in ("full","paces"):
        return cached(mode,config,generated)
    if mode not in ("budget","witness","combined"):
        raise ValueError("Unknown certificate-budget experiment arm")
    return Controller("paces",config,Path(generated)/"shared",
                      schedule_enabled=mode in ("budget","combined"),
                      native_witness=mode in ("witness","combined"))
