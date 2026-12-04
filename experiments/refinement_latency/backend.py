"""Same frozen exact-SQP requests with conservatively recompiled generated C.

Only constructor-time code generation differs. Request, residual recomputation,
complete output ownership, original-seed GN fallback, reset and invalidation are
inherited unchanged. Shared dependencies and all QP initialization options stay
frozen. Formal replay must verify complete old/new and Full/PACES identity.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from experiments.fixed_nmpc import backend as reference
from experiments.first_tick.backend import Refiner as ReferenceRefiner
from experiments.first_tick.native import BatchedIO, NativeIO
from experiments.nonlinear_screen.backend import FastNmpc
from experiments.refinement_frontier.backend import build_ocp, configuration
from experiments.runtime_tail.native_backend import NativeFlight

from .codegen import FLAGS, compiled_provenance, provenance, set_flags, sha256

COLD_OPTIONS = {"qp_solver_warm_start": 0, "nlp_solver_warm_start_first_qp": False,
                "nlp_solver_warm_start_first_qp_from_nlp": False}
QP_WARM_START_CONTRACT = {"first_qp": False, "from_nlp": False, "EXACT": 0,
                          "GAUSS_NEWTON": 0, "scope": "within-request"}


def warm_options(options):
    return {name: getattr(options, name) for name in COLD_OPTIONS}


def verify_cold_contract(ocp):
    actual = warm_options(ocp.solver_options)
    if (actual != COLD_OPTIONS or type(actual["qp_solver_warm_start"]) is not int or
            any(type(actual[name]) is not bool for name in COLD_OPTIONS if name != "qp_solver_warm_start")):
        raise ValueError("Formal generated-C backend must retain cold QP initialization for every attempt")
    return actual


def _metadata(owner, ocp, revision, casadi_version):
    actual_warm = verify_cold_contract(ocp)
    return {"acados_commit": revision, "casadi": casadi_version, "horizon": owner.horizon,
            "scheme": owner.scheme, "model": "full 12-state pinned HOP Euler", "dt": reference.DT,
            "q": owner.case.q.tolist(), "r": owner.case.r.tolist(), "qf": owner.case.qf.tolist(),
            "cost_scaling": "one per stage; terminal one", "nlp_tol": reference.TOL,
            "qp_tol": 1e-7, "max_iterations": 20,
            "condensing_horizon": ocp.solver_options.qp_solver_cond_N,
            "maximum_motor_correction": reference.MAX_CORRECTION,
            "warm_start": "explicit seed or causal previous solve; nonlinear re-rollout",
            "qp_warm_start": actual_warm["qp_solver_warm_start"],
            "qp_initialization": actual_warm, "qp_warm_start_contract": dict(QP_WARM_START_CONTRACT),
            "hessian": ocp.solver_options.hessian_approx,
            "regularization": ocp.solver_options.regularize_method,
            "riccati_algorithm": ocp.solver_options.qp_solver_ric_alg,
            "condensing_riccati_algorithm": ocp.solver_options.qp_solver_cond_ric_alg,
            "regularization_epsilon": ocp.solver_options.reg_epsilon,
            "implementation": "frozen batched I/O/request; conservative generated-C compilation",
            "native": owner.native.metadata,
            "generated_configuration_sha256": sha256(Path(ocp.code_gen_options.code_export_directory)/"ocp.json")}


class _CompiledGn(FastNmpc):
    """Original GN fallback model and condensing, only constructor flags differ."""
    def __init__(self, horizon, generated, native, bridge, compiler, revision, casadi_version):
        from acados_template import AcadosOcpSolver
        self.native = native
        self.horizon, self.scheme = int(horizon), "SQP"
        self.case = reference.case_for(horizon)
        directory = Path(generated)/f"hover_sqp_{horizon}"
        directory.mkdir(parents=True, exist_ok=True)
        # The original fallback is fixed.build_ocp (GN/cond10), never the
        # exact candidate's configuration (EXACT/cond5).
        ocp = reference.build_ocp(horizon, "SQP", directory)
        verify_cold_contract(ocp)
        if ocp.solver_options.qp_solver_cond_N != min(horizon, 10):
            raise ValueError("The original GN fallback condensing horizon changed")
        set_flags(ocp)
        solver = AcadosOcpSolver(ocp, verbose=False)
        self.metadata = _metadata(self, ocp, revision, casadi_version)
        self.metadata["compiled_generated_c"] = compiled_provenance(ocp, solver, compiler)
        self.solver = BatchedIO(solver, self.horizon, bridge)
        self.metadata.update(prepared_io=True, batched_io=bridge.metadata)
        self.reset()


class Refiner(ReferenceRefiner):
    """Drop-in frozen request policy for all new shared-backend arms.

    Restricting this factory to its declared array/batched/address
    mode prevents accidental comparisons against a different I/O policy.
    """
    def __init__(self, horizon=30, generated=None, native=None, config=None, *,
                 io_mode="batched", pointer_mode="address", output_mode="arrays"):
        if (io_mode, pointer_mode, output_mode) != ("batched", "address", "arrays"):
            raise ValueError("Compiled backend retains batched/address/arrays I/O")
        if generated is None:
            raise ValueError("Supply a generated-code directory")
        import casadi as ca
        from acados_template import AcadosOcpSolver
        if ca.__version__ != reference.CASADI_VERSION:
            raise ValueError("Use the common pinned CasADi version")
        source = Path(os.environ["ACADOS_SOURCE_DIR"])
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != reference.ACADOS_COMMIT:
            raise ValueError("Use the common pinned acados version")
        self.config = configuration(config)
        self.fallback = None
        self.io_mode, self.output_mode = io_mode, output_mode
        self.native = native or NativeFlight(generated, pointer_mode=pointer_mode, output_mode=output_mode)
        self.horizon, self.scheme = int(horizon), "SQP"
        self.case = reference.case_for(horizon)
        compiler = provenance()
        # Separate paths prevent the process loader from reusing an old -O2
        # binary. The model symbol names remain unchanged for byte-source audit.
        build_tag = hashlib.sha256(json.dumps({"flags": FLAGS, "compiler": compiler}, sort_keys=True).encode()).hexdigest()[:16]
        generated = Path(generated).resolve()/f"refinement_codegen_{build_tag}"
        tag = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()[:12]
        directory = generated/f"refine_{tag}_{horizon}"
        directory.mkdir(parents=True, exist_ok=True)
        ocp = build_ocp(horizon, directory, self.config)
        verify_cold_contract(ocp)
        set_flags(ocp)
        solver = AcadosOcpSolver(ocp, verbose=False)
        self.metadata = _metadata(self, ocp, revision, ca.__version__)
        self.metadata["compiled_generated_c"] = compiled_provenance(ocp, solver, compiler)
        bridge = NativeIO(generated)
        self.solver = BatchedIO(solver, self.horizon, bridge)
        if self.config["hessian"] == "EXACT":
            self.fallback = _CompiledGn(horizon, generated/"gn_fallback", self.native, bridge,
                                        compiler, revision, ca.__version__)
        self.metadata["fallback"] = {
            "policy": "only unusable exact-SQP returns; status 2 remains eligible",
            "backend": None if self.fallback is None else self.fallback.metadata,
            "max_iterations_per_attempt": 20,
            "maximum_attempts": 2 if self.fallback is not None else 1,
            "reset": "clear failed exact memory and canonical GN memory; restore original request seed/previous controls",
            "accounting": "failed and fallback work inside wall time and QP counts"}
        self.metadata["refinement_io"] = {
            "mode": io_mode, "public_dispatch": bridge.metadata,
            "prepared_data": "immutable dimensions and native API dispatch only",
            "reset": "original full primal/dual/QP reset, unchanged",
            "residuals": "original fresh residual recomputation, unchanged",
            "outputs": "new owned arrays; no cross-request output aliasing",
            "algorithm": "inherited frozen first_tick.Refiner.request and fallback",
            "shared_with_fixed_anchor": True}
        self.metadata["output_representation"] = {
            "mode": output_mode,
            "algorithm": "unchanged canonical exact-SQP attempt and original-seed GN fallback",
            "residuals": "fresh recomputation for every attempt, unchanged",
            "ownership": "new solver extraction storage, separate raw/returned queue and warm history",
            "serialization": "common safe_json archival boundary; numerical validation remains timed"}
        self.reset()
