"""Batch unchanged public acados I/O calls without solver-layout assumptions.

The bridge performs no numerical arithmetic. It preserves getter/setter order,
including fresh residual evaluation after every attempted solve. All arrays
remain owned by the synchronous caller; nothing is borrowed across requests.
"""
import ctypes as ct
import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from experiments.tail_latency.backend import PreparedIO

VP = ct.c_void_p
DP = ct.POINTER(ct.c_double)
IP = ct.POINTER(ct.c_int)

SOURCE = r'''
/* Only pinned public function pointers; no acados object layout assumptions. */
typedef void (*all_fn)(void*,void*,void*,const char*,void*);
typedef void (*constraint_fn)(void*,void*,void*,void*,int,const char*,void*);
typedef void (*residual_fn)(void*,void*,void*);
typedef void (*stat_fn)(void*,const char*,void*);

void ft_initialize(void *set_address,void *constraint_address,
                   void *solver,void *input,void *output,void *config,void *dims,
                   const double *X,const double *U,const double *x0) {
  all_fn set=(all_fn)set_address;
  constraint_fn constraint=(constraint_fn)constraint_address;
  set(solver,input,output,"x",(void*)X);
  set(solver,input,output,"u",(void*)U);
  constraint(config,dims,input,output,0,"lbx",(void*)x0);
  constraint(config,dims,input,output,0,"ubx",(void*)x0);
}

void ft_recover(void *get_address,void *residual_address,void *stat_address,
                void *solver,void *input,void *output,
                double *U,double *X,double *residuals,int *iterations,double *time) {
  all_fn get=(all_fn)get_address;
  residual_fn evaluate=(residual_fn)residual_address;
  stat_fn stat=(stat_fn)stat_address;
  get(solver,input,output,"u",U);
  get(solver,input,output,"x",X);
  evaluate(solver,input,output);
  stat(solver,"res_stat",residuals);
  stat(solver,"res_eq",residuals+1);
  stat(solver,"res_ineq",residuals+2);
  stat(solver,"res_comp",residuals+3);
  stat(solver,"sqp_iter",iterations);
  stat(solver,"time_tot",time);
}
'''


def pointer(array):
    return ct.cast(array.ctypes.data,DP)


class NativeIO:
    """Dimension-independent C dispatch, compiled outside request timing."""
    def __init__(self, generated):
        if generated is None:
            raise ValueError("Supply a generated-code directory")
        compiler=os.environ.get("CC","cc")
        version=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0]
        flags=["-std=c99","-O3","-ffp-contract=off","-fPIC"]
        fingerprint=hashlib.sha256((SOURCE+version+str(flags)+platform.platform()).encode()).hexdigest()
        directory=Path(generated).resolve()/f"first_tick_io_{fingerprint[:20]}"
        directory.mkdir(parents=True,exist_ok=True)
        suffix=".dylib" if sys.platform=="darwin" else ".so"
        library=directory/("dispatch"+suffix)
        if not library.exists():
            source=directory/"dispatch.c"
            source.write_text(SOURCE)
            temporary=directory/(f"dispatch-{os.getpid()}"+suffix)
            try:
                subprocess.run([compiler,*flags,"-dynamiclib" if sys.platform=="darwin" else "-shared",
                                str(source),"-o",str(temporary)],check=True,capture_output=True,text=True)
                temporary.replace(library)
            finally:
                temporary.unlink(missing_ok=True)
        self.lib=ct.CDLL(str(library))
        self.lib.ft_initialize.argtypes=[VP]*7+[DP]*3
        self.lib.ft_initialize.restype=None
        self.lib.ft_recover.argtypes=[VP]*6+[DP]*3+[IP,DP]
        self.lib.ft_recover.restype=None
        self.metadata={"source_sha256":hashlib.sha256(SOURCE.encode()).hexdigest(),
                       "library_sha256":hashlib.sha256(library.read_bytes()).hexdigest(),
                       "compiler":version,"flags":" ".join(flags),
                       "algorithm":"public I/O dispatch only; no numerical arithmetic or changed solver option",
                       "native_call_order":"set x,u,lbx,ubx; get u,x; fresh residual; stat,eq,ineq,comp,iterations,time",
                       "ownership":"fresh independent output arrays; integer-address pointers only during synchronous calls"}


class BatchedIO(PreparedIO):
    """Explicit batch API; ordinary getters/setters retain their original API."""
    def __init__(self, solver, horizon, native):
        # Reuse the frozen dimension validation before preparing dispatch.
        super().__init__(solver,horizon)
        self.native=native
        self._horizon=int(horizon)
        address=lambda name:ct.cast(getattr(self._lib,name),VP)
        self._initialize_arguments=(address("ocp_nlp_set_all"),address("ocp_nlp_constraints_model_set"),
                                    solver.nlp_solver,solver.nlp_in,solver.nlp_out,solver.nlp_config,solver.nlp_dims)
        self._recover_arguments=(address("ocp_nlp_get_all"),address("ocp_nlp_eval_residuals"),address("ocp_nlp_get"),
                                 solver.nlp_solver,solver.nlp_in,solver.nlp_out)

    @staticmethod
    def _ready(value, shape):
        return (isinstance(value,np.ndarray) and value.dtype==np.dtype(np.float64)
                and value.shape==shape and value.flags.c_contiguous)

    def initialize(self, states, controls, observed):
        # The canonical request already owns finite contiguous float64 arrays.
        # Other inputs retain the original conversion, partial-write and error
        # order: e.g. a bad U must still follow the completed X write.
        if not (self._ready(states,(self._horizon+1,12)) and self._ready(controls,(self._horizon,4))
                and self._ready(observed,(12,))):
            self.set_flat("x",states.ravel())
            self.set_flat("u",controls.ravel())
            self.constraints_set(0,"lbx",observed)
            self.constraints_set(0,"ubx",observed)
            return
        self.native.lib.ft_initialize(*self._initialize_arguments,pointer(states),pointer(controls),pointer(observed))

    def recover(self):
        # Never reuse mutable solver extraction storage or a previous result.
        controls=np.empty((self._horizon,4),dtype=np.float64)
        states=np.empty((self._horizon+1,12),dtype=np.float64)
        residuals=np.empty(4,dtype=np.float64)
        self.native.lib.ft_recover(*self._recover_arguments,pointer(controls),pointer(states),pointer(residuals),
                                   ct.byref(self._integer),ct.byref(self._time))
        return controls,states,residuals,self._integer.value,self._time.value
