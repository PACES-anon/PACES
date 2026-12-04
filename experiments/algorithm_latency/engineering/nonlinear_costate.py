"""Independent candidate: exact-seed adjoints and prepared public pi transfer.

Only NLP initialization changes. The complete frozen SQP request, fresh KKT
recovery, motor constraints and original unseeded GN fallback remain delegated.
This module is not part of the already measured engineering source closure.
"""
from copy import deepcopy
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from experiments.fixed_nmpc import backend as reference
from .sqp_backend import owned_costates

DP = ct.POINTER(ct.c_double)
SOURCE = r'''
#include <math.h>
#include "nc_jtv.h"
static int valid(const double *x) {
  double n=0.; for(int j=0;j<12;++j){if(!isfinite(x[j]))return 0;n+=x[j]*x[j];}
  return n<=1e12 && fabs(cos(x[7]))>=1e-3;
}
int nc_adjoint(int N,const double *X,const double *U,const double *q,
               const double *qf,const double *goal,double *pi) {
  if(N<1)return -2;
  for(int k=0;k<=N;++k)if(!valid(X+12*k))return k+1;
  casadi_int iw[nc_jtv_SZ_IW+1]; double w[nc_jtv_SZ_W+1],product[12];
  double *res[]={product};
  for(int j=0;j<12;++j){
    pi[12*(N-1)+j]=qf[j]*(X[12*N+j]-goal[j]);
    if(!isfinite(pi[12*(N-1)+j]))return -3;
  }
  for(int k=N-1;k>=1;--k){
    const double *arg[]={X+12*k,U+4*k,pi+12*k};
    if(nc_jtv(arg,res,iw,w,0))return -1;
    for(int j=0;j<12;++j){
      pi[12*(k-1)+j]=q[j]*(X[12*k+j]-goal[j])+product[j];
      if(!isfinite(pi[12*(k-1)+j]))return -3;
    }
  }
  return 0;
}
'''


def array(value,shape):
    result=np.ascontiguousarray(value,dtype=np.float64)
    if result.shape!=shape or not np.isfinite(result).all():
        raise ValueError("Expected finite nonlinear-adjoint array with registered dimensions")
    return result


def pointer(value):
    return ct.cast(value.ctypes.data,DP)


class NonlinearCostates:
    """N-1 reverse products of the exact pinned discrete dynamics Jacobian."""
    def __init__(self,generated,q,qf,goal):
        import casadi as ca
        if ca.__version__!=reference.CASADI_VERSION:
            raise ValueError("Nonlinear costates require the pinned CasADi version")
        self.q=array(q,(12,)).copy();self.qf=array(qf,(12,)).copy()
        self.goal=array(goal,(12,)).copy()
        if np.any(self.q<0) or np.any(self.qf<0):
            raise ValueError("Expected the original nonnegative diagonal state weights")
        x,u,step=reference.symbolic_dynamics()
        vector=ca.SX.sym("costate",12)
        function=ca.Function("nc_jtv",[x,u,vector],[ca.jtimes(step,x,vector,True)])
        compiler=os.environ.get("CC","cc")
        version=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0]
        flags=["-std=c99","-O3","-ffp-contract=off","-fPIC"]
        fingerprint=hashlib.sha256((SOURCE+function.serialize()+version+str(flags)).encode()).hexdigest()
        directory=Path(generated).resolve()/("nonlinear_costate_"+fingerprint[:20])
        directory.mkdir(parents=True,exist_ok=True)
        library=directory/("adjoint.dylib" if sys.platform=="darwin" else "adjoint.so")
        if not library.exists():
            previous=Path.cwd()
            try:
                os.chdir(directory)
                function.generate("nc_jtv.c",{"with_header":True})
            finally:
                os.chdir(previous)
            (directory/"adjoint.c").write_text(SOURCE)
            temporary=directory/("adjoint-"+str(os.getpid())+library.suffix)
            try:
                subprocess.run([compiler,*flags,"-dynamiclib" if sys.platform=="darwin" else "-shared",
                    str(directory/"nc_jtv.c"),str(directory/"adjoint.c"),"-lm","-o",str(temporary)],
                    check=True,capture_output=True,text=True)
                temporary.replace(library)
            finally:
                temporary.unlink(missing_ok=True)
        self.lib=ct.CDLL(str(library))
        self.function=self.lib.nc_adjoint
        self.function.argtypes=[ct.c_int]+[DP]*6
        self.function.restype=ct.c_int
        self.metadata={"source_sha256":fingerprint,"library_sha256":hashlib.sha256(library.read_bytes()).hexdigest(),
            "generated_jtv_source_sha256":hashlib.sha256((directory/"nc_jtv.c").read_bytes()).hexdigest(),
            "model_source_sha256":hashlib.sha256(Path(reference.__file__).read_bytes()).hexdigest(),
            "compiler":version,"flags":" ".join(flags),"casadi":ca.__version__,
            "dynamics":"same pinned 12-state discrete step; exact reverse Jacobian-vector product",
            "algorithm":"terminal pi=qf*(xN-goal); pi[k-1]=q*(xk-goal)+A(xk,uk).T*pi[k]",
            "scope":"initial dynamics multipliers only; free-state stationarity, not input stationarity, a convergence guarantee, or a screening certificate",
            "work":"N-1 J-transpose-vector products; no complete A/B/d allocation or extra trajectory rollout"}

    def evaluate(self,states,controls):
        controls=np.ascontiguousarray(controls,dtype=np.float64)
        if controls.ndim!=2 or controls.shape[1]!=4 or len(controls)<1:
            raise ValueError("Expected a nonempty four-input seed")
        controls=array(controls,controls.shape)
        states=array(states,(len(controls)+1,12))
        pi=np.empty((len(controls),12),dtype=np.float64)
        code=self.function(len(controls),pointer(states),pointer(controls),pointer(self.q),pointer(self.qf),
                           pointer(self.goal),pointer(pi))
        if code or not np.isfinite(pi).all():
            raise ArithmeticError("Nonlinear seed adjoint left the finite/Euler domain: "+str(code))
        return pi


class PreparedCostateSetter:
    """Dimension-checked public acados transfer, with no per-call second copy."""
    def __init__(self,raw_io,horizon):
        self.horizon=int(horizon)
        solver=raw_io._solver
        library=raw_io._lib
        actual=library.ocp_nlp_dims_get_total_from_attr(
            solver.nlp_config,solver.nlp_dims,solver.nlp_out,b"pi")
        if actual!=12*self.horizon:
            raise ValueError("Unexpected prepared dynamics-costate dimension")
        self.function=library.ocp_nlp_set_all
        self.arguments=(solver.nlp_solver,solver.nlp_in,solver.nlp_out,b"pi")

    def set(self,value):
        pi=array(value,(self.horizon,12))
        # The caller retains the owned array throughout this synchronous public
        # API call. No pointer or mutable output buffer is retained by Python.
        self.function(*self.arguments,ct.c_void_p(pi.ctypes.data))


class CostateIO:
    """Installed only for a seeded request; the raw interface is restored."""
    def __init__(self,original,horizon,kernel=None):
        self.original=original;self.setter=PreparedCostateSetter(original,horizon)
        self.kernel=kernel;self.pending=None;self.computed=None;self.initialize_ns=0
        # Preserve the original bound calls without adding __getattr__ at the
        # reset, native solve and fresh recovery hot-path boundaries.
        self.reset=original.reset;self.solve=original.solve;self.recover=original.recover

    def __getattr__(self,name):return getattr(self.original,name)

    def initialize(self,states,controls,observed):
        self.original.initialize(states,controls,observed)
        began=perf_counter_ns()
        try:
            self.computed=(self.kernel.evaluate(states,controls) if self.kernel is not None else self.pending)
            if self.computed is None:
                raise RuntimeError("Temporary costate adapter requires an explicit seeded request")
            self.setter.set(self.computed)
        finally:
            self.initialize_ns=perf_counter_ns()-began


class Refiner:
    """Instance-local seed strategy around an otherwise unmodified raw refiner.

    qp: pass seed_pi=array, compute_costates=False.
    nonlinear: pass seed_pi=None, compute_costates=True.
    No requested seed: exactly delegate to the original raw solver interface.
    """
    def __init__(self,original,generated,strategy="nonlinear"):
        if strategy not in ("nonlinear","qp") or original.config["hessian"]!="EXACT":
            raise ValueError("Expected declared exact-SQP costate strategy")
        if hasattr(original.solver,"pending") or "nlp_costate_initialization" in original.metadata:
            raise ValueError("Wrap a fresh raw refiner, never an existing costate adapter")
        self.original=original;self.raw_io=original.solver;self.strategy=strategy;self._active=False
        kernel=(NonlinearCostates(generated,original.case.q,original.case.qf,reference.GOAL)
                if strategy=="nonlinear" else None)
        self.io=CostateIO(self.raw_io,original.horizon,kernel)
        self.metadata=deepcopy(original.metadata)
        self.metadata["nlp_costate_initialization"]={
            "policy":"nonlinear_seed_adjoint" if strategy=="nonlinear" else "selected_qp_costates_prepared",
            "strategy":strategy,"kernel":None if kernel is None else kernel.metadata,
            "transfer":"dimension checked once; synchronous public ocp_nlp_set_all(pi), no opaque memory access",
            "unseeded":"delegate with original raw IO; no permanent proxy",
            "fallback":"original unseeded GN attempt; original primal seed and fresh residual recomputation",
            "validation":"original fresh KKT, motor bounds, correction cap and complete queue validation unchanged",
            "timing":"ownership, adjoint, public setter and failed attempts all included"}

    def __getattr__(self,name):return getattr(self.original,name)

    @property
    def previous(self):return self.original.previous

    @previous.setter
    def previous(self,value):self.original.previous=value

    def request(self,state,elapsed_stages=4,seed_u=None,reset_memory=False,*,seed_pi=None,compute_costates=False):
        if type(compute_costates) is not bool:
            raise ValueError("compute_costates must be an explicit boolean")
        if self._active or self.original.solver is not self.raw_io:
            raise RuntimeError("Costate requests must be serial on their own raw refiner")
        if seed_pi is None and not compute_costates:
            return self.original.request(state,elapsed_stages=elapsed_stages,
                                         seed_u=seed_u,reset_memory=reset_memory)
        began=perf_counter_ns()
        if seed_u is None or reset_memory is not True:
            raise ValueError("Costate initialization requires matching primal seed and full exact reset")
        if ((self.strategy=="nonlinear" and (seed_pi is not None or not compute_costates)) or
                (self.strategy=="qp" and (seed_pi is None or compute_costates))):
            raise ValueError("Do not combine or silently ignore costate initialization inputs")
        self.io.pending=owned_costates(seed_pi,self.original.horizon) if self.strategy=="qp" else None
        self.io.computed=None;self.io.initialize_ns=0
        prepared=perf_counter_ns()
        self._active=True;self.original.solver=self.io
        try:
            result=self.original.request(state,elapsed_stages=elapsed_stages,
                                         seed_u=seed_u,reset_memory=reset_memory)
        finally:
            self.original.solver=self.raw_io;self._active=False;self.io.pending=None
        if self.io.computed is not None:
            result["initial_refinement_costates"]=self.io.computed
        result["refinement_seed_policy"]=("nonlinear_seed_adjoint" if self.strategy=="nonlinear"
                                          else "selected_qp_costates_prepared")
        result["costate_prepare_ns"]=prepared-began
        result["costate_initialize_ns"]=self.io.initialize_ns
        if "component_ns" in result:
            result["component_ns"]["initialize"]+=prepared-began
        result["wall_ns"]=perf_counter_ns()-began
        return result
