"""Within-solve HPIPM dual reuse on the common compiled generated-C backend.

The first QP in every exact-SQP solve remains cold. Only subsequent QPs use
HPIPM level 2 (retained pi, lam and t with HPIPM's positivity clipping); the
pinned acados adapter still zeros delta-primal variables. The GN fallback stays
cold with its original condensing horizon. Iteration paths can change, so only
new Full/PACES equality is required bitwise, not old/new solver equivalence.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from experiments.fixed_nmpc import backend as reference
from experiments.first_tick.backend import Refiner as ReferenceRefiner
from experiments.first_tick.native import BatchedIO, NativeIO
from experiments.refinement_frontier.backend import build_ocp, configuration
from experiments.runtime_tail.native_backend import NativeFlight

from .alloc_backend import _CompiledGn, _metadata
from .alloc_build import FLAGS, compiled_provenance, provenance, set_flags

COLD_OPTIONS = {"qp_solver_warm_start": 0,
                "nlp_solver_warm_start_first_qp": False,
                "nlp_solver_warm_start_first_qp_from_nlp": False}
EXACT_OPTIONS = COLD_OPTIONS | {"qp_solver_warm_start": 2}
QP_WARM_START_CONTRACT = {"first_qp": False, "from_nlp": False,
                          "EXACT": 2, "GAUSS_NEWTON": 0, "scope": "within-request"}


def warm_options(options):
    """Read actual pinned SDK properties; missing attributes must fail."""
    return {name: getattr(options, name) for name in COLD_OPTIONS}


def apply_exact_policy(ocp):
    """Change only the three declared initialization options, on EXACT only."""
    options = ocp.solver_options
    if warm_options(options) != COLD_OPTIONS:
        raise ValueError("Expected the unchanged cold first-QP baseline options")
    if options.hessian_approx == "EXACT":
        for name, value in EXACT_OPTIONS.items():
            setattr(options, name, value)
    return warm_options(options)


def _warm_metadata(owner, ocp):
    actual = warm_options(ocp.solver_options)
    owner.metadata["qp_warm_start"] = actual["qp_solver_warm_start"]
    owner.metadata["qp_warm_start_contract"] = dict(QP_WARM_START_CONTRACT)
    owner.metadata["qp_initialization"] = actual | {
        "first_qp": "cold in every NLP solve; no cross-request QP seed",
        "subsequent_qps": ("HPIPM level 2: retain pi/lam/t, clip lam/t below at 0.1; delta-primal zeroed"
                           if actual["qp_solver_warm_start"] == 2 else "cold initialization"),
        "precision": "unchanged QP/NLP tolerances and iteration limits",
        "request_policy": "unchanged explicit reset, original primal seed and fresh residual recomputation"}


class Refiner(ReferenceRefiner):
    """Same request/validation policy, with explicitly changed internal QP starts."""
    def __init__(self, horizon=30, generated=None, native=None, config=None, *,
                 io_mode="batched", pointer_mode="address", output_mode="arrays"):
        if (io_mode, pointer_mode, output_mode) != ("batched", "address", "arrays"):
            raise ValueError("Dual candidate retains batched/address/arrays I/O")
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
        identity = {"flags": FLAGS, "compiler": compiler, "exact_qp_initialization": EXACT_OPTIONS}
        build_tag = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        # Neither the preceding -O2 nor compiled-only libraries can be replaced.
        generated = Path(generated).resolve()/f"dual_hot_start_{build_tag}"
        tag = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()[:12]
        directory = generated/f"refine_{tag}_{horizon}"
        directory.mkdir(parents=True, exist_ok=True)
        ocp = build_ocp(horizon, directory, self.config)
        apply_exact_policy(ocp)
        set_flags(ocp)
        solver = AcadosOcpSolver(ocp, verbose=False)
        self.metadata = _metadata(self, ocp, revision, ca.__version__)
        _warm_metadata(self, ocp)
        self.metadata["implementation"] = "compiled generated C; within-solve exact-QP dual reuse"
        self.metadata["compiled_generated_c"] = compiled_provenance(ocp, solver, compiler)
        bridge = NativeIO(generated)
        self.solver = BatchedIO(solver, self.horizon, bridge)
        if self.config["hessian"] == "EXACT":
            self.fallback = _CompiledGn(horizon, generated/"gn_fallback", self.native, bridge,
                                        compiler, revision, ca.__version__)
            fallback_ocp = self.fallback.solver.ocp
            if (warm_options(fallback_ocp.solver_options) != COLD_OPTIONS or
                    fallback_ocp.solver_options.qp_solver_cond_N != min(horizon, 10)):
                raise ValueError("GN fallback initialization or condensing differs from the original policy")
            _warm_metadata(self.fallback, fallback_ocp)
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
            "algorithm": "inherited first_tick.Refiner.request and fallback; changed subsequent exact-QP initialization",
            "shared_with_fixed_anchor": True}
        self.metadata["output_representation"] = {
            "mode": output_mode,
            "algorithm": "unchanged exact-SQP request policy and original-seed cold GN fallback",
            "residuals": "fresh recomputation for every attempt, unchanged",
            "ownership": "new solver extraction storage, separate raw/returned queue and warm history",
            "serialization": "common safe_json archival boundary; numerical validation remains timed"}
        self.reset()
