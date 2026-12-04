"""Explicit arrival-price selection and demand-driven local-QP certificates.

Each fixed-N QP and nonlinear refinement keeps the preceding constraints,
curvature, solver tolerances, and acceptance rules. The cross-horizon price is
declared separately from the unchanged physical closed-loop evaluation cost.
"""
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen import controller as canonical
from experiments.nonlinear_screen import bounds
from experiments.nonlinear_screen.backend import NativeFlight, QpPool
from experiments.nonlinear_screen.native_bounds import NativeBounds
from experiments.refinement_frontier import controller as preceding
from experiments.refinement_frontier.backend import Refiner

from . import screening

PREVIOUS_CONFIG = canonical.DEFAULT | {"refiner": {
    "hessian": "EXACT", "condensing_horizon": 5, "regularization": "NO_REGULARIZE"}}
DEVELOPMENT_CONFIGS = [PREVIOUS_CONFIG | {"arrival_price": price, "screening_policy": policy}
                       for price in (.05, .1, .2, .5, 1.)
                       for policy in ("eager", "lazy", "adjoint")]


def configuration(config):
    value = dict(config)
    if set(value) != set(PREVIOUS_CONFIG) | {"arrival_price", "screening_policy"}:
        raise ValueError("Declare only the registered horizon-policy parameters")
    base = preceding.configuration({key:value[key] for key in PREVIOUS_CONFIG})
    if base != PREVIOUS_CONFIG:
        raise ValueError("Refinement backend and candidate grid must remain fixed")
    price = float(value["arrival_price"])
    if price not in (.05, .1, .2, .5, 1.):
        raise ValueError("Arrival price outside the registered development grid")
    if value["screening_policy"] not in ("eager", "lazy", "adjoint"):
        raise ValueError("Unknown certificate scheduling policy")
    return base | {"arrival_price": price, "screening_policy": value["screening_policy"]}


class Controller(canonical.Controller):
    def __init__(self, mode, config, generated):
        if mode not in ("full", "paces"):
            raise ValueError(mode)
        self.mode, self.config = mode, configuration(config)
        self.horizons, self.cap = tuple(range(30, 61, 5)), 60
        self.native = NativeFlight(generated)
        self.pool = QpPool(self.horizons, generated, native=self.native)
        self.gain = canonical.hover_gain()
        self.bounder = NativeBounds(generated) if mode == "paces" else None
        self.cheap_bounder = (screening.AdjointBounds(generated)
                              if mode == "paces" and self.config["screening_policy"] == "adjoint" else None)
        self.refiners = {n:Refiner(n, generated=Path(generated)/"refinement", native=self.native,
                                  config=self.config["refiner"]) for n in self.horizons}
        self.metadata = {
            "mode":mode, "config":self.config, "horizons":self.horizons,
            "scope":"exact selection within declared affine QP family, followed by shared nonlinear SQP",
            "claim":"identical full/PACES proposal and deterministic refined controls; no global NLP optimum",
            "physical_evaluation_price":.05,
            "postsolve_validation":"one common compiled full nonlinear rollout in timed_request",
            "native":self.native.metadata, "pool":self.pool.metadata,
            "bounds":None if self.bounder is None else self.bounder.metadata,
            "adjoints":None if self.cheap_bounder is None else self.cheap_bounder.metadata,
            "refiners":{str(n):c.metadata for n,c in self.refiners.items()}}
        self.reset()

    def request(self, state, elapsed_stages=4):
        began = perf_counter_ns()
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
            A, B, d = self.native.linearize(nominal_x, nominal_u)
            case = self.native.case
            model = bounds.LocalQuadraticModel(A, B, d, observed, physical.GOAL,
                                               case.q, case.r, case.qf, case.umin, case.umax,
                                               self.config["arrival_price"])
            linearized = perf_counter_ns()
            if self.config["screening_policy"] == "eager":
                found = canonical.search(model, self.pool, self.horizons, seed,
                                         self.mode, self.gain, self.bounder)
            else:
                found = screening.search(model, self.pool, self.horizons, seed, self.mode,
                                         self.gain, self.bounder, cheap_bounder=self.cheap_bounder,
                                         policy=self.config["screening_policy"])
            searched = perf_counter_ns()
            result["search_trace"].append(found.trace | {
                "nominal_controls":nominal_u, "screening_policy":self.config["screening_policy"]})
            N = found.horizon
            refined = self.refiners[N].request(observed, elapsed_stages=elapsed_stages,
                                               seed_u=found.solution["controls"], reset_memory=True)
            refined_at = perf_counter_ns()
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
    if mode == "fixed_refined":
        return Refiner(30, generated=directory, config=PREVIOUS_CONFIG["refiner"])
    if mode == "previous_paces":
        return preceding.Controller("paces", PREVIOUS_CONFIG, directory)
    return Controller(mode, config, directory)
