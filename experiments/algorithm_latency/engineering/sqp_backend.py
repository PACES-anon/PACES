"""Seed exact-SQP dynamics costates from the selected, same-request local QP.

This changes NLP initialization, not HPIPM's cold-start policy. Only the exact
attempt receives pi; the original fresh recovery and original-seed GN retry
execute in the frozen delegate without modification or global monkeypatching.
"""
from copy import deepcopy
from time import perf_counter_ns

import numpy as np


def owned_costates(value, horizon):
    """Own finite stage-major values for the synchronous public acados setter."""
    result=np.array(value,dtype=np.float64,order="C",copy=True)
    if result.shape!=(horizon,12) or not np.isfinite(result).all():
        raise ValueError("Selected-QP costates must be finite with shape (horizon,12)")
    return result


class CostateIO:
    """An instance-local extension of the existing batched initialization."""
    def __init__(self, original, horizon):
        self.original=original
        self.horizon=int(horizon)
        self.pending=None
        # Public dimension introspection, outside measured requests. No opaque
        # solver memory is read or retained; set_flat('pi') uses the public API.
        solver=original._solver
        dimension=original._lib.ocp_nlp_dims_get_total_from_attr(
            solver.nlp_config,solver.nlp_dims,solver.nlp_out,b"pi")
        if dimension!=self.horizon*12:
            raise ValueError("Unexpected exact-SQP dynamics-multiplier dimension")

    def __getattr__(self,name):
        return getattr(self.original,name)

    def initialize(self, states, controls, observed):
        self.original.initialize(states,controls,observed)
        if self.pending is not None:
            self.original.set_flat("pi",self.pending.reshape(-1))


class Refiner:
    """Wrap a newly constructed exact refiner; never share it with a baseline."""
    def __init__(self, original):
        if original.config["hessian"]!="EXACT":
            raise ValueError("Costate initialization is declared only for exact SQP")
        if isinstance(original.solver,CostateIO):
            raise ValueError("Do not wrap an exact refiner twice")
        self.original=original
        original.solver=CostateIO(original.solver,original.horizon)
        original.metadata=deepcopy(original.metadata)
        original.metadata["nlp_costate_initialization"]={
            "policy":"selected same-request affine-QP pi, copied without a sign change",
            "primal":"unchanged selected-QP controls followed by full nonlinear rollout",
            "multipliers":"only dynamics pi; original reset leaves all other NLP multipliers unchanged",
            "qp_initialization":"unchanged cold HPIPM, all warm-start flags remain zero/false",
            "fallback":"original GN retry and original primal seed; no pi transfer",
            "validation":"original fresh KKT recomputation, tolerances, caps and full nonlinear queue validation",
            "timing":"costate ownership, initialization and every failed attempt remain in request wall time"}

    def __getattr__(self,name):
        return getattr(self.original,name)

    @property
    def previous(self):return self.original.previous

    @previous.setter
    def previous(self,value):self.original.previous=value

    def request(self,state,elapsed_stages=4,seed_u=None,reset_memory=False,*,seed_pi=None):
        if seed_pi is None:
            return self.original.request(state,elapsed_stages=elapsed_stages,
                                         seed_u=seed_u,reset_memory=reset_memory)
        began=perf_counter_ns()
        if seed_u is None or reset_memory is not True:
            raise ValueError("Selected-QP pi requires its matching primal seed and full exact reset")
        io=self.original.solver
        if io.pending is not None:
            raise RuntimeError("A costate refiner cannot serve concurrent/reentrant requests")
        pi=owned_costates(seed_pi,self.original.horizon)
        prepared=perf_counter_ns()
        io.pending=pi
        try:
            result=self.original.request(state,elapsed_stages=elapsed_stages,
                                         seed_u=seed_u,reset_memory=reset_memory)
        finally:
            # Neither successful calls, GN fallbacks, nor raised errors can
            # contaminate a later unseeded request with this call's costates.
            io.pending=None
        result["initial_refinement_costates"]=pi
        result["refinement_seed_policy"]="selected_qp_costates"
        result["costate_prepare_ns"]=prepared-began
        if "component_ns" in result:
            result["component_ns"]["initialize"]+=prepared-began
        result["wall_ns"]=perf_counter_ns()-began
        return result


def costate_stationarity(model, solution):
    """Independent development check of the affine-QP multiplier sign.

    For L=sum(l)+pi_k^T(f_k-x_{k+1}), free interior states require
    q*(x_k-goal)+A_k.T*pi_k-pi_{k-1}=0 and terminal qf*(x_N-goal)-pi_{N-1}=0.
    No free-x0 condition is asserted because x0 is an equality-bound state.
    This diagnostic does not gate or shortcut production fresh NLP residuals.
    """
    states=np.asarray(solution["nominal_states"],dtype=float)
    pi=np.asarray(solution["multipliers"],dtype=float)
    n=len(model.q);N=len(pi)
    if states.shape!=(N+1,n) or pi.shape!=(N,n) or N<1 or N>model.cap:
        raise ValueError("Inconsistent primal/costate diagnostic dimensions")
    if not np.isfinite(states).all() or not np.isfinite(pi).all():
        raise ValueError("Nonfinite primal/costate diagnostic")
    residual=np.empty_like(pi)
    for k in range(1,N):
        residual[k-1]=model.q*(states[k]-model.goal)+model.A[k].T@pi[k]-pi[k-1]
    residual[-1]=model.qf*(states[-1]-model.goal)-pi[-1]
    return {"residual":residual,"max_abs":float(np.max(np.abs(residual))),
            "terminal_max_abs":float(np.max(np.abs(residual[-1])))}
