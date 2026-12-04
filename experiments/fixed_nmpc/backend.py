"""Pinned acados NMPC and a one-solve Persson affine MPC on the hover plant.

The nonlinear model is the complete HOP 12-state Euler map, not its hover
linearization. RTI performs one SQP step; an iteration-limited SQP may deliver
a feasible control rollout, but is explicitly labelled unconverged. Setup and
code generation are separate; every observation-dependent operation is timed.
"""
import hashlib
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.bounded_quad import bounded_quad as physical_model
from experiments.multistep_reach import flight
from experiments.persson_ldl import problem
from experiments.persson_ldl.bench import SETTINGS
from experiments.persson_ldl.native import Sweep
from experiments.rotor_feedback.run import relative

from .bootstrap import ACADOS_COMMIT, CASADI_VERSION

DT = physical_model.DT
MID = physical_model.MID
MAX_MOTOR = physical_model.MAX_MOTOR
GOAL = physical_model.GOAL
MIX = physical_model.MIX
TOL = 1e-6
MAX_CORRECTION = problem.MAX_CONTROL_CORRECTION


def case_for(horizon):
    if not isinstance(horizon, (int, np.integer)) or not 6 <= horizon <= 60:
        raise ValueError("Expected an integer horizon in the shared [6, 60] domain")
    return replace(flight.cases()[0], first=int(horizon), cap=int(horizon), price=.05)


def discrete_step(state, increments, dt=DT):
    """NumPy implementation of the pinned nonlinear Euler plant, in SI units."""
    x = np.asarray(state, dtype=float)
    u = np.asarray(increments, dtype=float)
    if x.shape != (12,) or u.shape != (4,) or not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("Expected a finite 12-state and four motor increments")
    if np.linalg.norm(x) > 1e6 or abs(np.cos(x[7])) < 1e-3:
        raise ArithmeticError("Nonlinear prediction left the pinned Euler domain")
    phi, theta, psi = x[6:9]
    p, q, r = x[9:12]
    sf, cf, st, ct, sy, cy = np.sin(phi), np.cos(phi), np.sin(theta), np.cos(theta), np.sin(psi), np.cos(psi)
    wrench = MIX @ (u + MID)
    axis = np.array([cy * st * cf + sy * sf, sy * st * cf - cy * sf, ct * cf])
    acceleration = axis * wrench[0] - np.array([0., 0., 9.81]) - .05 * x[3:6]
    euler_rate = np.array([p + sf * st / ct * q + cf * st / ct * r,
                           cf * q - sf * r, sf / ct * q + cf / ct * r])
    omega_rate = wrench[1:] / np.array([.02, .02, .04]) + np.array([-q*r, p*r, 0.]) - .01*x[9:12]
    return x + dt * np.concatenate((x[3:6], acceleration, euler_rate, omega_rate))


def symbolic_dynamics():
    """Return CasADi symbols and the exact same discrete, fully nonlinear map."""
    import casadi as ca
    x, u = ca.SX.sym("x", 12), ca.SX.sym("u", 4)
    phi, theta, psi = x[6], x[7], x[8]
    p, q, r = x[9], x[10], x[11]
    sf, cf, st, ct, sy, cy = ca.sin(phi), ca.cos(phi), ca.sin(theta), ca.cos(theta), ca.sin(psi), ca.cos(psi)
    wrench = ca.DM(MIX) @ (u + MID)
    axis = ca.vertcat(cy*st*cf+sy*sf, sy*st*cf-cy*sf, ct*cf)
    acceleration = axis*wrench[0] - ca.DM([0., 0., 9.81]) - .05*x[3:6]
    euler_rate = ca.vertcat(p+sf*st/ct*q+cf*st/ct*r, cf*q-sf*r, sf/ct*q+cf/ct*r)
    omega_rate = ca.vertcat(wrench[1]/.02-q*r-.01*p,
                           wrench[2]/.02+p*r-.01*q, wrench[3]/.04-.01*r)
    return x, u, x + DT*ca.vertcat(x[3:6], acceleration, euler_rate, omega_rate)


def rollout(state, increments):
    states = np.empty((len(increments)+1, 12))
    states[0] = state
    for k, control in enumerate(increments):
        states[k+1] = discrete_step(states[k], control)
    if not np.isfinite(states).all() or np.linalg.norm(states[-1]) > 1e6 or abs(np.cos(states[-1, 7])) < 1e-3:
        raise ArithmeticError("Invalid full nonlinear prediction")
    return states


def shifted_controls(previous, horizon, elapsed_stages):
    if not isinstance(elapsed_stages, (int, np.integer)) or elapsed_stages < 0:
        raise ValueError("elapsed_stages must be the actual nonnegative release-time shift")
    controls = np.zeros((horizon, 4))
    if previous is not None and elapsed_stages < horizon:
        controls[:horizon-elapsed_stages] = previous[elapsed_stages:]
    return controls


def objective(case, states, controls):
    errors = states - GOAL
    return float(.5 * (np.sum(errors[:-1]**2, axis=0) @ case.q
                       + np.sum(controls**2, axis=0) @ case.r
                       + errors[-1]**2 @ case.qf) + case.price*len(controls))


def motor_violation(increments):
    return float(max(0., np.max(-MID-increments), np.max(increments-(MAX_MOTOR-MID))))


def _safe_numbers(values):
    return [float(v) if np.isfinite(v) else None for v in np.asarray(values).reshape(-1)]


class FixedAffine:
    """One fresh author-backend QP, using the PACES canonical solve tolerances."""
    def __init__(self, horizon):
        self.horizon = int(horizon)
        self.case = case_for(horizon)
        self.template = problem.Input("rotor", "fixed_affine", "hover", self.case, problem.model_key(self.case))
        self.metadata = {"predictor": "hover linearization", "horizon": self.horizon,
                             "settings": SETTINGS["rotor"], "warm_start": "fresh canonical QP"}

    def reset(self):
        pass

    def invalidate(self):
        pass

    def request(self, state, elapsed_stages=4):
        started = perf_counter_ns()
        result = {"T": self.horizon, "qps": 1, "elapsed_stages": int(elapsed_stages)}
        try:
            observed = np.array(state, dtype=float, copy=True)
            case = replace(self.case, x0=relative(observed))
            item = replace(self.template, case=case)
            with Sweep(case, **SETTINGS["rotor"]) as solver:
                raw = solver.solve(self.horizon)
            result.update(status=int(raw["status"]), iterations=int(raw["iterations"]),
                          residuals=_safe_numbers([raw["primal_residual"], raw["dual_residual"]]),
                          raw_box_violation=motor_violation(raw["controls"]))
            if raw["status"] != 1:
                raise ArithmeticError(f"Fixed affine solver status {raw['status']}")
            cost, queue = problem.recover(item, self.horizon, raw["controls"])
            controls = queue-MID
            nominal = np.empty((self.horizon+1, 12))
            nominal[0] = case.x0
            for k, command in enumerate(controls):
                nominal[k+1] = case.A @ nominal[k] + case.B @ command
            result.update(queue=queue.tolist(), raw_queue=(raw["controls"]+MID).tolist(),
                          raw_controls=raw["controls"].tolist(),
                          nominal_states=(nominal+GOAL).tolist(), J=cost,
                          converged=True, iteration_limit=False,
                          correction=float(np.max(np.abs(controls-raw["controls"]))),
                          initial_defect=0.)
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["wall_ns"] = perf_counter_ns()-started
        return result


def build_ocp(horizon, scheme, directory):
    """Describe the exact shared objective/model without compiling a solver."""
    from acados_template import AcadosModel, AcadosOcp
    if scheme not in ("SQP_RTI", "SQP"):
        raise ValueError("Expected SQP_RTI or SQP")
    case = case_for(horizon)
    directory = Path(directory).resolve()
    x, u, expression = symbolic_dynamics()
    model = AcadosModel()
    model.name = f"hover_{scheme.lower()}_{horizon}"
    model.x, model.u, model.disc_dyn_expr = x, u, expression
    ocp = AcadosOcp()
    ocp.model = model
    ocp.code_gen_options.code_export_directory = str(directory / "generated")
    ocp.code_gen_options.json_file = "ocp.json"
    options = ocp.solver_options
    options.N_horizon = int(horizon)
    options.tf = DT*horizon
    options.integrator_type = "DISCRETE"
    options.nlp_solver_type = scheme
    options.hessian_approx = "GAUSS_NEWTON"
    options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    options.qp_solver_cond_N = min(int(horizon), 10)
    options.qp_solver_iter_max = 100
    options.qp_tol = 1e-7
    options.nlp_solver_max_iter = 20
    options.tol = TOL
    options.cost_scaling = np.ones(horizon+1)
    options.print_level = 0
    # Primal NLP warm start is explicit below. HPIPM level 1 does not retain
    # useful delta-space primal information, so do not claim QP basis reuse.
    options.qp_solver_warm_start = 0
    if scheme == "SQP":
        options.globalization = "MERIT_BACKTRACKING"
        options.eval_residual_at_max_iter = True
    ocp.cost.cost_type = ocp.cost.cost_type_e = "LINEAR_LS"
    ocp.cost.W = np.diag(np.r_[case.q, case.r])
    ocp.cost.W_e = np.diag(case.qf)
    ocp.cost.Vx = np.vstack((np.eye(12), np.zeros((4, 12))))
    ocp.cost.Vu = np.vstack((np.zeros((12, 4)), np.eye(4)))
    ocp.cost.Vx_e = np.eye(12)
    ocp.cost.yref = np.r_[GOAL, np.zeros(4)]
    ocp.cost.yref_e = GOAL.copy()
    ocp.constraints.x0 = GOAL.copy()
    ocp.constraints.idxbu = np.arange(4)
    ocp.constraints.lbu = case.umin.copy()
    ocp.constraints.ubu = case.umax.copy()
    return ocp


class FixedNmpc:
    """Persistent generated nonlinear solver; reset each independent episode.

    Warm starts use the previous valid numerical solve (also if it was delivered
    too late), shifted by the actual release-time difference. No other arm's
    controls, horizons, or outcomes enter this solver.
    """
    def __init__(self, horizon, scheme="SQP_RTI", directory=None):
        import casadi as ca
        from acados_template import AcadosOcpSolver
        if scheme not in ("SQP_RTI", "SQP"):
            raise ValueError("Expected SQP_RTI or SQP")
        if ca.__version__ != CASADI_VERSION:
            raise ValueError(f"Use pinned CasADi {CASADI_VERSION}, got {ca.__version__}")
        source = Path(os.environ["ACADOS_SOURCE_DIR"])
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != ACADOS_COMMIT:
            raise ValueError("Use pinned acados v0.6.0 commit")
        self.horizon, self.scheme = int(horizon), scheme
        self.case = case_for(horizon)
        if directory is None:
            raise ValueError("Supply a persistent generated-code directory outside frozen sources")
        directory = Path(directory).resolve() / f"hover_{scheme.lower()}_{horizon}"
        directory.mkdir(parents=True, exist_ok=True)
        ocp = build_ocp(horizon, scheme, directory)
        config = Path(ocp.code_gen_options.code_export_directory) / "ocp.json"
        self.solver = AcadosOcpSolver(ocp, verbose=False)
        self.metadata = {"acados_commit": revision, "casadi": ca.__version__, "horizon": horizon,
                             "scheme": scheme, "model": "full 12-state pinned HOP Euler", "dt": DT,
                             "q": self.case.q.tolist(), "r": self.case.r.tolist(), "qf": self.case.qf.tolist(),
                             "cost_scaling": "one per stage; terminal one", "nlp_tol": TOL,
                             "qp_tol": 1e-7, "max_iterations": 20, "condensing_horizon": min(horizon, 10),
                             "maximum_motor_correction": MAX_CORRECTION,
                             "warm_start": "previous valid numerical solve; elapsed-time shift; nonlinear re-rollout",
                             "qp_warm_start": 0, "rti_phase": "full preparation and feedback",
                             "generated_configuration_sha256": hashlib.sha256(config.read_bytes()).hexdigest()}
        self.reset()

    def reset(self):
        self.solver.reset(reset_qp_solver_mem=1)
        self.previous = None

    def invalidate(self):
        """Discard a candidate rejected by the shared nonlinear queue validator."""
        self.previous = None

    def request(self, state, elapsed_stages=4):
        started = perf_counter_ns()
        result = {"T": self.horizon, "qps": 0, "scheme": self.scheme,
                      "elapsed_stages": int(elapsed_stages), "warm_started": self.previous is not None}
        try:
            observed = np.array(state, dtype=float, copy=True)
            if observed.shape != (12,) or not np.isfinite(observed).all():
                raise ValueError("Expected a finite 12-state observation")
            observed = relative(observed) + GOAL
            guess_u = shifted_controls(self.previous, self.horizon, elapsed_stages)
            result["warm_rollout_reset"] = False
            try:
                guess_x = rollout(observed, guess_u)
            except ArithmeticError:
                # A previously useful queue may be a bad guess at the new state.
                # This fallback is observation-dependent and stays in the timer.
                guess_u = np.zeros_like(guess_u)
                guess_x = rollout(observed, guess_u)
                result["warm_rollout_reset"] = True
            for k in range(self.horizon):
                self.solver.set(k, "x", guess_x[k])
                self.solver.set(k, "u", guess_u[k])
            self.solver.set(self.horizon, "x", guess_x[-1])
            self.solver.constraints_set(0, "lbx", observed)
            self.solver.constraints_set(0, "ubx", observed)
            if self.scheme == "SQP_RTI":
                self.solver.options_set("rti_phase", 0)
            status = int(self.solver.solve())
            raw_u = np.array([self.solver.get(k, "u") for k in range(self.horizon)])
            raw_x = np.array([self.solver.get(k, "x") for k in range(self.horizon+1)])
            residuals = np.asarray(self.solver.get_residuals(recompute=True))
            iterations = int(self.solver.get_stats("sqp_iter"))
            result.update(status=status, iterations=iterations,
                          qps=iterations if self.scheme == "SQP" else 1, residuals=_safe_numbers(residuals),
                          solver_time_s=float(self.solver.get_stats("time_tot")),
                          iteration_limit=status == 2,
                          converged=bool(status == 0 and np.isfinite(residuals).all() and np.max(residuals) <= TOL))
            if not np.isfinite(raw_u).all() or not np.isfinite(raw_x).all():
                raise ArithmeticError("Nonfinite nonlinear solver iterate")
            violation = motor_violation(raw_u)
            result["raw_box_violation"] = violation
            if status not in ((0, 2) if self.scheme == "SQP" else (0,)):
                raise ArithmeticError(f"acados returned unusable status {status}")
            controls = np.clip(raw_u, self.case.umin, self.case.umax)
            self.previous = controls.copy() if violation <= MAX_CORRECTION else None
            result.update(queue=(raw_u+MID).tolist(), raw_queue=(raw_u+MID).tolist(),
                          raw_controls=raw_u.tolist(), nominal_states=raw_x.tolist(),
                          J=objective(self.case, raw_x, raw_u),
                          correction=0.,
                          initial_defect=float(np.max(np.abs(raw_x[0]-observed))))
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            self.previous = None
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["wall_ns"] = perf_counter_ns()-started
        return result


def check_dynamics(hop, count=128):
    """Independent pinned-plant and analytic-Jacobian checks, never timed as a solve."""
    import importlib.util

    import casadi as ca

    from reproduction.flight_plant import SYSTEMS_SHA256
    from reproduction.quadrotor_derivatives import quad_jacobian
    path = Path(hop) / "systems.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SYSTEMS_SHA256:
        raise ValueError("Wrong pinned HOP dynamics source")
    spec = importlib.util.spec_from_file_location("_nmpc_check_hop", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.make_quadrotor(dt=DT)[0]
    x, u, expression = symbolic_dynamics()
    function = ca.Function("check", [x, u], [expression, ca.jacobian(expression, x), ca.jacobian(expression, u)])
    rng = np.random.default_rng(20261112)
    maximum = np.zeros(4)
    for _ in range(count):
        state = rng.uniform(-1., 1., 12)
        state[2] += 2.
        increments = rng.uniform(-MID, MID, 4)
        wrench = MIX @ (increments+MID)
        value, a, b = (np.asarray(v) for v in function(state, increments))
        ref = original(state, wrench)
        reference_a, reference_b = quad_jacobian(state, wrench, DT)
        maximum = np.maximum(maximum, [np.max(np.abs(value.ravel()-ref)),
                                      np.max(np.abs(discrete_step(state, increments)-ref)),
                                      np.max(np.abs(a-reference_a)), np.max(np.abs(b-reference_b@MIX))])
    if np.max(maximum) > 2e-13:
        raise AssertionError(f"Nonlinear dynamics check failed: {maximum}")
    return {"samples": count, "symbolic_step_error": maximum[0], "numpy_step_error": maximum[1],
                "state_jacobian_error": maximum[2], "motor_jacobian_error": maximum[3]}
