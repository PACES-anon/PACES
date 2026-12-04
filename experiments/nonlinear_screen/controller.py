"""Common nonlinear SQP controllers with certified local-QP horizon proposals.

Screening refers to one frozen affine SQP family, never independent nonlinear
optima. Full and screened controllers share canonical QP solves, initialization,
nonlinear acceptance and refinement. All observation-dependent work is timed by
the campaign's common request wrapper.
"""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.linalg import solve_discrete_are

from experiments.fixed_nmpc import backend as physical

from . import bounds

DEFAULT = {"strategy": "proposal", "n_min": 30, "n_max": 60,
           "horizon_step": 5, "max_outer": 20}
MARGIN = 1e-7


def configuration(config):
    value = DEFAULT | dict(config)
    if value["strategy"] not in ("joint", "proposal"):
        raise ValueError("Unknown nonlinear refinement strategy")
    if (value["n_min"] not in (20, 30) or value["n_max"] != 60
            or value["horizon_step"] != 5 or value["max_outer"] != 20):
        raise ValueError("Configuration outside the development grid")
    return value


def model_for(native, state, nominal_u, nominal_x=None):
    if nominal_x is None:
        nominal_x = native.rollout(state, nominal_u)
    A, B, d = native.linearize(nominal_x, nominal_u)
    case = native.case
    model = bounds.LocalQuadraticModel(A, B, d, state, physical.GOAL,
                                      case.q, case.r, case.qf,
                                      case.umin, case.umax, case.price)
    return model, nominal_x


def extend_controls(previous, cap, elapsed):
    controls = np.zeros((cap, 4))
    if previous is not None and elapsed < len(previous):
        suffix = previous[elapsed:]
        count = min(cap, len(suffix))
        controls[:count] = suffix[:count]
    return controls


def hover_gain():
    case = physical.case_for(30)
    P = solve_discrete_are(case.A, case.B, np.diag(case.q), np.diag(case.r))
    return np.linalg.solve(np.diag(case.r)+case.B.T@P@case.B, case.B.T@P@case.A)


def affine_tail(model, solved, gain):
    """Continue a solved affine trajectory; only used to propose dual witnesses."""
    X = np.empty((model.cap+1, len(model.q)))
    N = len(solved["controls"])
    X[:N+1] = solved["states"]
    for k in range(N, model.cap):
        u = np.clip(-gain@(X[k]-model.goal), model.umin, model.umax)
        X[k+1] = model.A[k]@X[k] + model.B[k]@u + model.d[k]
    return X


@dataclass
class SearchResult:
    horizon: int
    solution: dict
    trace: dict


def search(model, pool, horizons, seed, mode, gain, bounder=None):
    """Solve the same finite local-QP family, with optional valid exclusion."""
    if mode not in ("full", "paces"):
        raise ValueError("Unknown local search")
    horizons = tuple(sorted({int(n) for n in horizons}))
    if not horizons or min(horizons) < 1 or max(horizons) > model.cap:
        raise ValueError("Invalid local horizon domain")
    seed = min(horizons, key=lambda n: (abs(n-seed), n))
    # The fixed initial running-state charge is unavoidable; all other costs
    # are nonnegative. This cheap floor often suffices close to equilibrium.
    initial = .5*np.sum((model.x0-model.goal)**2*model.q)
    floors = {n: float(initial+model.price*n) for n in horizons}
    pending = set(horizons)
    solved = {}
    rejected = {}
    selected, upper = None, np.inf
    certificate_ns = 0
    next_horizon = seed
    order = []
    certificate_failures = []
    bound_evaluations = []
    face_evaluations = 0
    if mode == "paces" and bounder is not None:
        began = perf_counter_ns()
        try:
            evaluated = bounder.evaluate(model, horizons, face_passes=0)
            bound_evaluations.append(evaluated)
            for n, lower in zip(horizons, evaluated["values"], strict=True):
                floors[n] = max(floors[n], float(lower))
            next_horizon = min(pending, key=lambda n:(floors[n], n))
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            certificate_failures.append(f"{type(exc).__name__}: {exc}")
        certificate_ns += perf_counter_ns()-began
    while pending:
        N = next_horizon
        answer = pool.solve(model, N)
        if answer.get("error") or answer["status"] != 0:
            raise ArithmeticError(f"Unresolved local horizon {N}: {answer.get('error', answer['status'])}")
        J = float(answer["J"])
        if not np.isfinite(J):
            raise ArithmeticError("Nonfinite local-QP objective")
        solved[N] = answer
        order.append(N)
        pending.remove(N)
        # A fixed total order is independent of candidate visitation order.
        # Pairwise approximate ties are non-transitive and cannot be used here.
        if selected is None or (J, N) < (upper, selected):
            selected, upper = N, J
        began = perf_counter_ns()
        guard = MARGIN*max(1., abs(upper))
        if mode == "paces":
            for n in sorted(pending):
                if floors[n] > upper+guard:
                    rejected[n] = {"lower": floors[n], "upper": upper, "guard": guard}
            pending.difference_update(rejected)
            # One shared free-bound pass and at most one active-face transfer.
            # Small or persistently competitive sets are cheaper to enumerate.
            if pending and (bounder is None or (face_evaluations < 1 and len(pending) >= 3)):
                # Recompute terminal adjoints for every remaining target N;
                # truncating one source-horizon adjoint can be very weak.
                targets = sorted(pending)
                try:
                    if bounder is not None:
                        face_evaluations += 1
                        evaluated = bounder.evaluate(model, targets, answer["controls"])
                        bound_evaluations.append(evaluated)
                        duals = evaluated["values"]
                        prefix = np.full(model.cap, -np.inf)
                    else:
                        proposed = affine_tail(model, answer, gain)
                        duals = bounds.guarded(bounds.trajectory_duals(model, proposed, targets))
                        witness = bounds.adjoint_witness(model, proposed)
                        prefix = bounds.extend_prefix_floors(
                            model, bounds.guarded(bounds.dual_curve(model, witness, prefix=True)))
                except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    # A failed bound is unusable evidence, not a failed plan.
                    certificate_failures.append(f"{type(exc).__name__}: {exc}")
                    duals = np.full(len(targets), -np.inf)
                    prefix = np.full(model.cap, -np.inf)
                for n, dual in zip(targets, duals, strict=True):
                    floors[n] = max(floors[n], float(dual), float(prefix[n-1]))
                    if floors[n] > upper+guard:
                        rejected[n] = {"lower": floors[n], "upper": upper, "guard": guard}
                pending.difference_update(rejected)
        certificate_ns += perf_counter_ns()-began
        if pending:
            next_horizon = (min(pending, key=lambda n: (floors[n], n))
                            if mode == "paces" else min(pending))
    trace = {"horizons": horizons, "selected_horizon": selected, "local_QP_J": upper,
             "order": order, "candidate_solves": len(solved), "excluded": rejected,
             "certificate_ns": certificate_ns,
             "certificate_failures": certificate_failures,
             "bound_evaluations": bound_evaluations,
             "native_qp_ns": sum(v.get("wall_ns", 0) for v in solved.values()),
             "solved": [{"N": n, "J": solved[n]["J"], "iterations": solved[n]["iterations"],
                         "residuals": solved[n]["residuals"],
                         "raw_controls": np.asarray(solved[n]["raw_controls"]),
                         "controls": np.asarray(solved[n]["controls"])}
                        for n in order]}
    return SearchResult(selected, solved[selected], trace)


class Controller:
    def __init__(self, mode, config, generated):
        from .backend import FastNmpc, NativeFlight, QpPool
        from .native_bounds import NativeBounds
        if mode not in ("fixed_sqp", "full", "paces"):
            raise ValueError(mode)
        self.mode, self.config = mode, configuration(config)
        self.horizons = ((30,) if mode == "fixed_sqp" else
                         tuple(range(self.config["n_min"], self.config["n_max"]+1,
                                     self.config["horizon_step"])))
        self.cap = max(self.horizons)
        self.native = NativeFlight(generated)
        self.pool = QpPool(self.horizons, generated, native=self.native)
        self.gain = hover_gain()
        self.bounder = NativeBounds(generated) if mode == "paces" else None
        self.refiners = ({n: FastNmpc(n, generated=Path(generated)/"refinement", native=self.native)
                          for n in self.horizons} if self.config["strategy"] == "proposal" else {})
        self.metadata = {"mode": mode, "config": self.config, "horizons": self.horizons,
                         "scope": "common affine SQP proposals; no nonlinear global-optimality claim",
                         "search_policy": {"order":"exact (feasible J, horizon)", "relative_exclusion_margin":MARGIN,
                                           "free_bound_passes":1, "maximum_face_transfers":1,
                                           "minimum_pending_for_face_transfer":3},
                         "joint_termination": {"step_inf_tol":1e-5, "relative_decrease_tol":1e-10,
                                               "maximum_line_search_trials":16,
                                               "converged_semantics":"small proposed control step; not native KKT convergence"},
                         "native": self.native.metadata, "pool": self.pool.metadata,
                         "bounds": self.bounder.metadata if self.bounder is not None else None,
                         "refiners": {str(n): c.metadata for n, c in self.refiners.items()}}
        self.reset()

    def reset(self):
        self.previous = None
        for solver in self.refiners.values():
            solver.reset()

    def invalidate(self):
        self.previous = None
        for solver in self.refiners.values():
            solver.invalidate()

    def request(self, state, elapsed_stages=4):
        began = perf_counter_ns()
        result = {"warm_started": self.previous is not None, "episode_warm_started": self.previous is not None,
                  "elapsed_stages": elapsed_stages,
                  "strategy": self.config["strategy"], "search_trace": [],
                  "line_search_rollouts": 0,
                  "previous_controls": None if self.previous is None else self.previous.tolist()}
        try:
            observed = physical.relative(np.array(state, dtype=float, copy=True))+physical.GOAL
            if not isinstance(elapsed_stages, (int, np.integer)) or elapsed_stages < 0:
                raise ValueError("Invalid actual warm-start shift")
            initial_N = 30 if self.previous is None else len(self.previous)
            initial_N = min(self.horizons, key=lambda n: (abs(n-initial_N), n))
            result["initial_horizon"] = initial_N
            nominal_u = extend_controls(self.previous, self.cap, elapsed_stages)
            result["initial_controls"] = nominal_u.tolist()
            try:
                nominal_x = self.native.rollout(observed, nominal_u)
            except ArithmeticError:
                nominal_u = np.zeros_like(nominal_u)
                nominal_x = self.native.rollout(observed, nominal_u)
                result["warm_rollout_reset"] = True
            best_N = initial_N
            best_u, best_x = nominal_u[:best_N].copy(), nominal_x[:best_N+1].copy()
            best_J = self.native.cost(best_x, best_u)
            converged = False
            iterations = 1 if self.config["strategy"] == "proposal" else self.config["max_outer"]
            for iteration in range(iterations):
                model, _ = model_for(self.native, observed, nominal_u,
                                     nominal_x if iteration == 0 else None)
                found = search(model, self.pool, self.horizons, best_N,
                               "paces" if self.mode == "paces" else "full", self.gain, self.bounder)
                trace = found.trace | {"nominal_controls": nominal_u}
                result["search_trace"].append(trace)
                N, answer = found.horizon, found.solution
                if self.config["strategy"] == "proposal":
                    refined = self.refiners[N].request(observed, elapsed_stages=elapsed_stages,
                                                       seed_u=answer["controls"], reset_memory=True)
                    # Keep raw diagnostics even when refinement is rejected.
                    result.update(refined)
                    if "error" in refined:
                        raise ArithmeticError(refined["error"])
                    raw_refined = np.asarray(refined["raw_controls"])
                    if physical.motor_violation(raw_refined) > physical.MAX_CORRECTION:
                        raise ArithmeticError("Nonlinear refinement exceeds shared motor repair cap")
                    best_u = np.clip(raw_refined, -physical.MID, physical.MID)
                    best_x = self.native.rollout(observed, best_u)
                    best_N, best_J = N, self.native.cost(best_x, best_u)
                    # Solver J may include a residual shooting defect. Preserve
                    # it separately from the common feasible nonlinear cost.
                    result["solver_nominal_J"] = refined["J"]
                    converged = refined["converged"]
                    break
                candidates = [(N, answer)]
                accepted = False
                for attempt in range(2):
                    if attempt:
                        if N == best_N:
                            break
                        fallback = self.pool.solve(model, best_N)
                        if fallback.get("error") or fallback["status"] != 0:
                            raise ArithmeticError("Unresolved current-horizon fallback")
                        candidates.append((best_N, fallback))
                        trace["fallback"] = {"N": best_N, "J": fallback["J"],
                                             "controls": fallback["controls"],
                                             "raw_controls": fallback["raw_controls"],
                                             "status": fallback["status"], "residuals": fallback["residuals"]}
                    target, candidate = candidates[-1]
                    base = nominal_u[:target]
                    step = candidate["controls"]-base
                    for ls in range(16):
                        result["line_search_rollouts"] += 1
                        alpha = .5**ls
                        trial_u = np.clip(base+alpha*step, -physical.MID, physical.MID)
                        try:
                            trial_x = self.native.rollout(observed, trial_u)
                            trial_J = self.native.cost(trial_x, trial_u)
                        except ArithmeticError:
                            continue
                        if trial_J < best_J-1e-10*max(1., abs(best_J)):
                            trace.update(alpha=alpha, accepted_horizon=target, nonlinear_J=trial_J)
                            best_N, best_u, best_x, best_J = target, trial_u, trial_x, trial_J
                            nominal_u = extend_controls(best_u, self.cap, 0)
                            accepted = True
                            break
                    if accepted:
                        break
                if not accepted:
                    trace["accepted_horizon"] = None
                    converged = bool(N == best_N and np.max(np.abs(answer["controls"]-nominal_u[:N])) <= 1e-5)
                    break
            self.previous = best_u.copy()
            proposals = sum(v["candidate_solves"]+int("fallback" in v) for v in result["search_trace"])
            refinement_qps = result.get("qps", 0)
            result.update(T=best_N, J=best_J, queue=(best_u+physical.MID).tolist(),
                          raw_queue=(best_u+physical.MID).tolist(), raw_controls=best_u.tolist(),
                          nominal_states=best_x.tolist(), qps=proposals+refinement_qps,
                          proposal_qps=proposals, refinement_qps=refinement_qps,
                          local_QP_J=result["search_trace"][-1]["local_QP_J"],
                          outer_iterations=len(result["search_trace"]), converged=converged,
                          certificate_ns=sum(v["certificate_ns"] for v in result["search_trace"]))
            if self.config["strategy"] == "proposal":
                result.update(raw_queue=refined["raw_queue"], raw_controls=refined["raw_controls"],
                              nominal_states=refined["nominal_states"])
            if self.config["strategy"] == "joint":
                result.update(status=0 if converged else 2, iterations=len(result["search_trace"]),
                              iteration_limit=len(result["search_trace"]) == self.config["max_outer"], residuals=None)
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.invalidate()
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["wall_ns"] = perf_counter_ns()-began
        return result


def make_controller(mode, config, generated):
    from .backend import FastNmpc
    config = configuration(config)
    generated = Path(generated)/mode/f"{config['strategy']}_{config['n_min']}"
    if mode == "native_sqp":
        return FastNmpc(30, generated=generated)
    return Controller(mode, config, generated)
