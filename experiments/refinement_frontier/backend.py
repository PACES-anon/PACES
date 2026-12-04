"""Nonlinear refinement options with unchanged model, objective and tolerances.

The baseline uses the frozen Gauss--Newton SQP and condensing horizon ten.
Alternative Hessians/condensing are development configurations, never hidden
changes to the comparator. Full search and PACES must use the same selection.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.fixed_nmpc import backend as reference
from experiments.nonlinear_screen.backend import FastNmpc, NativeFlight

DEFAULT = {"hessian": "GAUSS_NEWTON", "condensing_horizon": 10,
           "regularization": "NO_REGULARIZE"}


def configuration(value=None):
    result = DEFAULT | dict(value or {})
    if set(result) != set(DEFAULT):
        raise ValueError("Unknown refinement backend option")
    if result["hessian"] not in ("GAUSS_NEWTON", "EXACT"):
        raise ValueError("Unknown Hessian approximation")
    if result["condensing_horizon"] not in (1, 3, 5, 10, 20):
        raise ValueError("Condensing horizon outside declared development grid")
    if result["regularization"] not in ("NO_REGULARIZE", "PROJECT", "PROJECT_REDUC_HESS"):
        raise ValueError("Unknown Hessian regularization")
    if result["hessian"] == "GAUSS_NEWTON" and result["regularization"] != "NO_REGULARIZE":
        raise ValueError("Positive-definite GN costs do not require regularization")
    return result


def build_ocp(horizon, directory, config=None):
    config = configuration(config)
    ocp = reference.build_ocp(horizon, "SQP", directory)
    tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    ocp.model.name = f"refine_{tag}_{horizon}"
    options = ocp.solver_options
    options.hessian_approx = config["hessian"]
    options.regularize_method = config["regularization"]
    options.qp_solver_cond_N = min(int(horizon), config["condensing_horizon"])
    # Classical Riccati accepts positive reduced Hessians without requiring
    # every unreduced stage Hessian to be positive definite.
    classical = config["hessian"] == "EXACT" and config["regularization"] != "PROJECT"
    options.qp_solver_ric_alg = 0 if classical else 1
    options.qp_solver_cond_ric_alg = 0 if classical else 1
    return ocp


class Refiner(FastNmpc):
    """Frozen strong solver with explicitly declared development options.

    Request, status policy, explicit seeds, residual recomputation and all
    numerical validation are inherited unchanged from the preceding backend.
    """
    def __init__(self, horizon=30, generated=None, native=None, config=None):
        import casadi as ca
        from acados_template import AcadosOcpSolver
        if generated is None:
            raise ValueError("Supply a generated-code directory")
        if ca.__version__ != reference.CASADI_VERSION:
            raise ValueError("Use the common pinned CasADi version")
        source = Path(os.environ["ACADOS_SOURCE_DIR"])
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != reference.ACADOS_COMMIT:
            raise ValueError("Use the common pinned acados version")
        self.config = configuration(config)
        self.fallback = None
        self.native = native or NativeFlight(generated)
        self.horizon, self.scheme = int(horizon), "SQP"
        self.case = reference.case_for(horizon)
        tag = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()[:12]
        directory = Path(generated).resolve() / f"refine_{tag}_{horizon}"
        directory.mkdir(parents=True, exist_ok=True)
        ocp = build_ocp(horizon, directory, self.config)
        self.solver = AcadosOcpSolver(ocp, verbose=False)
        config_path = Path(ocp.code_gen_options.code_export_directory) / "ocp.json"
        self.metadata = {"acados_commit": revision, "casadi": ca.__version__, "horizon": horizon,
                         "scheme": self.scheme, "model": "full 12-state pinned HOP Euler", "dt": reference.DT,
                         "q": self.case.q.tolist(), "r": self.case.r.tolist(), "qf": self.case.qf.tolist(),
                         "cost_scaling": "one per stage; terminal one", "nlp_tol": reference.TOL,
                         "qp_tol": 1e-7, "max_iterations": 20,
                         "condensing_horizon": min(horizon, self.config["condensing_horizon"]),
                         "maximum_motor_correction": reference.MAX_CORRECTION,
                         "warm_start": "explicit seed or causal previous solve; nonlinear re-rollout",
                         "qp_warm_start": 0, "hessian": self.config["hessian"],
                         "regularization": self.config["regularization"],
                         "riccati_algorithm": ocp.solver_options.qp_solver_ric_alg,
                         "condensing_riccati_algorithm": ocp.solver_options.qp_solver_cond_ric_alg,
                         "regularization_epsilon": ocp.solver_options.reg_epsilon,
                         "implementation": "frozen flat I/O and native rollout; declared refinement options",
                         "native": self.native.metadata,
                         "generated_configuration_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest()}
        if self.config["hessian"] == "EXACT":
            # The dimension-only fallback is prepared outside request timing.
            # All observation-dependent reset/initialization and failed work
            # remain inside request() below.
            self.fallback = FastNmpc(horizon, generated=Path(generated)/"gn_fallback", native=self.native)
        self.metadata["fallback"] = {"policy": "only unusable exact-SQP returns; status 2 remains eligible",
                                     "backend": None if self.fallback is None else self.fallback.metadata,
                                     "max_iterations_per_attempt": 20,
                                     "maximum_attempts": 2 if self.fallback is not None else 1,
                                     "reset": "clear failed exact memory and canonical GN memory; restore original request seed/previous controls",
                                     "accounting": "failed and fallback work inside wall time and QP counts"}
        self.reset()

    def reset(self):
        super().reset()
        if self.fallback is not None:
            self.fallback.reset()

    def invalidate(self):
        super().invalidate()
        if self.fallback is not None:
            self.fallback.invalidate()

    @staticmethod
    def _unusable(result):
        return ("error" in result or result.get("status") not in (0, 2)
                or result.get("raw_box_violation", np.inf) > reference.MAX_CORRECTION)

    @staticmethod
    def _attempt_summary(result, backend):
        return {"backend": backend, "status": result.get("status"),
                "error": result.get("error"), "qps": result.get("qps", 0),
                "iterations": result.get("iterations"), "converged": result.get("converged", False),
                "iteration_limit": result.get("iteration_limit", False),
                "residuals": result.get("residuals"), "wall_ns": result.get("wall_ns", 0),
                "solver_time_s": result.get("solver_time_s", 0.),
                "raw_box_violation": result.get("raw_box_violation"),
                "work_recorded": "iterations" in result}

    def request(self, state, elapsed_stages=4, seed_u=None, reset_memory=False):
        started = perf_counter_ns()
        prior_controls = None if self.previous is None else self.previous.copy()
        first = super().request(state, elapsed_stages=elapsed_stages,
                                seed_u=seed_u, reset_memory=reset_memory)
        used_fallback = self.fallback is not None and self._unusable(first)
        if used_fallback:
            # Never seed the fallback from a failed exact iterate. This reset is
            # timed, and a causal previous queue is restored only for the
            # request's original implicit-primal initialization.
            self.solver.reset(reset_qp_solver_mem=1)
            self.fallback.reset()
            self.fallback.previous = prior_controls
            final = self.fallback.request(state, elapsed_stages=elapsed_stages,
                                          seed_u=seed_u, reset_memory=reset_memory)
            self.previous = None if self.fallback.previous is None else self.fallback.previous.copy()
            attempts = [self._attempt_summary(first, "EXACT"), self._attempt_summary(final, "GAUSS_NEWTON")]
            # The complete failed raw iterate and diagnostics remain observable.
            final["failed_refinement_attempt"] = first
            final["qps"] = sum(v["qps"] for v in attempts)
            final["iterations"] = sum(v["iterations"] or 0 for v in attempts)
            final["solver_time_s"] = sum(v["solver_time_s"] for v in attempts)
            components = [v.get("component_ns", {}) for v in (first, final)]
            final["component_ns"] = {key: sum(v.get(key, 0) for v in components)
                                      for key in ("initialize", "solve", "recover")}
            if self._unusable(final):
                self.previous = None
                final.setdefault("error", "Unusable GN refinement fallback")
        else:
            final = first
            attempts = [self._attempt_summary(first, self.config["hessian"])]
        final.update(refinement_fallback=used_fallback,
                     failed_exact_memory_reset=used_fallback,
                     refinement_attempts=attempts,
                     refinement_work_complete=all(v["work_recorded"] for v in attempts),
                     wall_ns=perf_counter_ns()-started)
        return final
