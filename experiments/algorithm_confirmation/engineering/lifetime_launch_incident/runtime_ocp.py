"""Independent static-lifetime candidate; no measured implementation is edited.

The generated native solver owns the numerical model. After construction, the
registered batched request requires only the Python OCP name and its *original*
complete solver-options object. Release the other Python construction objects,
retaining the original native owner/destructor and a deliberately narrow API.
This is not an admitted candidate and makes no latency or GC-pause claim.
"""
from dataclasses import dataclass
import gc
import hashlib
import inspect
from pathlib import Path

from experiments.algorithm_latency.engineering import causal_controller

PINNED_SOLVER_SHA256 = "0bb00015b1e514ddb273318c55bfbff33e00467d271176fecfb2e53b0d09b51e"
OCP_ATTRIBUTE = "_AcadosOcpSolver__ocp"
HANDLES = frozenset(("nlp_solver", "nlp_in", "nlp_out", "nlp_config", "nlp_dims",
                    "status", "acados_lib", "acados_lib_uses_omp"))
STATS = frozenset(("time_tot", "time_lin", "time_sim", "time_sim_ad", "time_sim_la",
    "time_qp", "time_qp_solver_call", "time_qp_xcond", "time_qpscaling", "time_glob",
    "time_reg", "time_preparation", "time_feedback", "sqp_iter", "nlp_iter",
    "stat_m", "stat_n", "qpscaling_status", "statistics", "qp_stat", "qp_iter",
    "alpha", "residuals", "res_eq_all", "res_stat_all"))


@dataclass(frozen=True, slots=True)
class RuntimeOcpView:
    name: str
    solver_options: object


class RuntimeSolver:
    """Own the original native capsule; reject unreviewed configuration APIs.

    Cached CostateIO.solve/reset calls remain bound to this same original owner.
    No native allocation is transferred and no destructor is reimplemented.
    """
    __slots__ = ("_owner",)

    def __init__(self, owner):
        if not isinstance(owner.ocp, RuntimeOcpView):
            raise ValueError("Install the checked static OCP view first")
        self._owner = owner

    @property
    def ocp(self):
        return self._owner.ocp

    def __getattr__(self, name):
        if name in HANDLES:
            return getattr(self._owner, name)
        raise AttributeError(f"Runtime-only SQP interface forbids {name!r}")

    def solve(self):
        return self._owner.solve()

    def reset(self, reset_qp_solver_mem=True):
        # Other reset flags can rebuild numerical values/options. They are not
        # part of the frozen request and are deliberately not accepted here.
        if not isinstance(reset_qp_solver_mem, (bool, int)) or reset_qp_solver_mem not in (0, 1):
            raise ValueError("Expected the original Boolean QP-memory reset")
        return self._owner.reset(reset_qp_solver_mem=reset_qp_solver_mem)

    def get_stats(self, field):
        if field not in STATS:
            raise ValueError(f"Unreviewed runtime statistic {field!r}")
        return self._owner.get_stats(field)

    def get_residuals(self, recompute=False):
        return self._owner.get_residuals(recompute=recompute)

    def get_flat(self, field):
        if field not in ("x", "u", "pi", "lam", "sl", "su"):
            raise ValueError(f"Unreviewed read-only runtime field {field!r}")
        return self._owner.get_flat(field)


def validate_owner(owner):
    """Fail closed on a different Python API or an already modified owner."""
    from acados_template import AcadosOcpSolver
    if type(owner) is not AcadosOcpSolver:
        raise TypeError("Require an original pinned AcadosOcpSolver owner")
    source = Path(inspect.getsourcefile(AcadosOcpSolver))
    if hashlib.sha256(source.read_bytes()).hexdigest() != PINNED_SOLVER_SHA256:
        raise ValueError("Pinned acados Python ownership/API source changed")
    ocp = getattr(owner, OCP_ATTRIBUTE)
    if owner.ocp is not ocp or isinstance(ocp, RuntimeOcpView):
        raise ValueError("Require an intact construction-time OCP reference")
    if owner.solver_created is not True or not isinstance(ocp.name, str) or not ocp.name:
        raise ValueError("Detach only after successful native solver creation")
    if ocp.solver_options.nlp_solver_type != "SQP":
        raise ValueError("Only the registered SQP backend has been reviewed")
    return RuntimeOcpView(ocp.name, ocp.solver_options)


def raw_interfaces(controller):
    """Explicit known ownership paths; never traverse arbitrary object graphs."""
    refiners = controller.refiners if hasattr(controller, "refiners") else {30: controller}
    result = []
    for horizon, wrapped in sorted(refiners.items()):
        # The admitted prepared-costate wrapper restores raw_io after each call.
        exact = wrapped.original if "original" in vars(wrapped) else wrapped
        if getattr(wrapped, "_active", False):
            raise ValueError("Never replace a Python owner during a request")
        for kind, attempt in (("exact", exact), ("fallback", exact.fallback)):
            if attempt is None:
                continue
            io = attempt.solver
            from experiments.first_tick.native import BatchedIO
            if type(io) is not BatchedIO:
                raise TypeError("Require the existing, unmodified batched I/O adapter")
            if kind == "exact" and "raw_io" in vars(wrapped) and wrapped.raw_io is not io:
                raise ValueError("Prepared costate wrapper is not on its raw interface")
            result.append((str(horizon)+"/"+kind, io))
    if len({id(io._solver) for _, io in result}) != len(result):
        raise ValueError("Unexpected shared native solver ownership")
    return result


def compact_controller(controller):
    """Static post-construction change, before any input-dependent request.

    Optional heap census is performed by the independent allocation probe.
    This function neither collects/freezes/disables GC nor changes thresholds.
    All original metadata/options remain available for before/after checks.
    """
    before_gc = (gc.isenabled(), gc.get_threshold())
    interfaces = raw_interfaces(controller)
    prepared = [(name, io, validate_owner(io._solver)) for name, io in interfaces]
    # All owners are checked before the first mutation. Native ownership stays
    # with the original object; only its Python formulation reference changes.
    for _, io, view in prepared:
        owner = io._solver
        setattr(owner, OCP_ATTRIBUTE, view)
        io._solver = RuntimeSolver(owner)
    if before_gc != (gc.isenabled(), gc.get_threshold()):
        raise RuntimeError("GC policy changed during static ownership preparation")
    metadata = {
        "role": "unadmitted_static_lifetime_candidate",
        "pinned_solver_python_sha256": PINNED_SOLVER_SHA256,
        "owners": [name for name, _, _ in prepared],
        "preserved": "original native owner/capsule/destructor, name and complete solver_options object",
        "released": "Python construction-time OCP model/cost/constraint/code-generation tree",
        "request": "original reset, batched public initialization, solve and fresh residual recovery",
        "scope": "Python object lifetime only; no C memory, numeric option, array or tolerance change",
        "gc_policy_unchanged": True,
        "unsupported_api": "construction/reconfiguration, parameters, solver options and sensitivities are forbidden",
    }
    controller.metadata["runtime_ocp_view"] = metadata
    return metadata


def make_controller(mode, config, generated):
    """New Full/PACES/fixed use one runtime view; historical PACES is intact."""
    controller = causal_controller.make_controller(mode, config, generated)
    if mode != "previous_paces":
        compact_controller(controller)
    return controller
