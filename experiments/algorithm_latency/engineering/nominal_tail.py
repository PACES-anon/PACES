"""Causal saturated-feedback continuation for the affine prediction nominal.

Preserve the delivered previous-control suffix, then close the rollout with the
existing hover LQR gain and original motor box. This changes the nominal used
by both Full and PACES, never the physical dynamics, objective, constraints or
nonlinear termination tolerances. It is an engineering candidate, not admitted.
"""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

_DP = ct.POINTER(ct.c_double)
SOURCE = r'''
#include <math.h>
#include <string.h>
#include "ns_step.h"
static int valid(const double *x) {
  double n=0.; for(int i=0;i<12;++i){if(!isfinite(x[i]))return 1;n+=x[i]*x[i];}
  return n>1e12 || fabs(cos(x[7]))<1e-3;
}
int al_feedback_tail(int N,int prefix,const double *x,const double *seed,
                     const double *K,const double *goal,const double *lo,
                     const double *hi,double *U,double *X) {
  if(N<1 || prefix<0 || prefix>N)return -2;
  casadi_int iw[ns_step_SZ_IW+1]; double w[ns_step_SZ_W+1];
  memcpy(X,x,12*sizeof(double));
  for(int k=0;k<N;++k){
    if(valid(X+12*k))return k+1;
    for(int i=0;i<4;++i){
      double u=seed[4*k+i];
      if(k>=prefix){u=0.;for(int j=0;j<12;++j)u-=K[12*i+j]*(X[12*k+j]-goal[j]);
        u=fmin(hi[i],fmax(lo[i],u));}
      if(!isfinite(u) || u<lo[i] || u>hi[i])return -3;
      U[4*k+i]=u;
    }
    const double *arg[]={X+12*k,U+4*k}; double *res[]={X+12*(k+1)};
    if(ns_step(arg,res,iw,w,0))return -1;
  }
  return valid(X+12*N)?N+1:0;
}
'''


def array(value, shape=None):
    result = np.ascontiguousarray(value, dtype=np.float64)
    if (shape is not None and result.shape != shape) or not np.isfinite(result).all():
        raise ValueError("Expected finite feedback-tail array with registered dimensions")
    return result


def pointer(value):
    return ct.cast(value.ctypes.data, _DP)


class FeedbackTail:
    def __init__(self, native, gain, generated):
        original = Path(native.lib._name).resolve().parent
        c_source, header = original/'ns_step.c', original/'ns_step.h'
        fingerprint = hashlib.sha256(SOURCE.encode()+c_source.read_bytes()+header.read_bytes()).hexdigest()
        directory = Path(generated).resolve()/('feedback_tail_'+fingerprint[:20])
        directory.mkdir(parents=True, exist_ok=True)
        library = directory/('tail.dylib' if sys.platform == 'darwin' else 'tail.so')
        compiler = os.environ.get('CC','cc')
        if not library.exists():
            (directory/'tail.c').write_text(SOURCE)
            subprocess.run([compiler,'-std=c99','-O3','-ffp-contract=off','-fPIC',
                '-dynamiclib' if sys.platform == 'darwin' else '-shared',
                '-I',str(original),str(c_source),str(directory/'tail.c'),'-lm','-o',str(library)],
                check=True,capture_output=True,text=True)
        self.lib = ct.CDLL(str(library))
        self.function = self.lib.al_feedback_tail
        self.function.argtypes = [ct.c_int,ct.c_int]+[_DP]*8
        self.function.restype = ct.c_int
        self.gain = array(gain,(4,12)).copy()
        self.low, self.high = array(native.case.umin,(4,)).copy(), array(native.case.umax,(4,)).copy()
        self.metadata = {'source_sha256':fingerprint,'library_sha256':hashlib.sha256(library.read_bytes()).hexdigest(),
            'step_source_sha256':hashlib.sha256(c_source.read_bytes()).hexdigest(),
            'flags':'-std=c99 -O3 -ffp-contract=off -fPIC',
            'policy':'preserve shifted previous-control prefix; original-box saturated hover feedback tail',
            'scope':'common Full/PACES prediction nominal; all state-dependent work inside request'}

    def rollout(self, observed, nominal_controls, prefix, goal):
        seed = array(nominal_controls)
        if seed.ndim != 2 or seed.shape[1] != 4 or len(seed)<1:
            raise ValueError('Expected a nonempty four-motor nominal')
        if not isinstance(prefix,(int,np.integer)) or not 0<=prefix<=len(seed):
            raise ValueError('Invalid preserved suffix length')
        x, goal = array(observed,(12,)), array(goal,(12,))
        controls, states = np.empty_like(seed), np.empty((len(seed)+1,12))
        rc = self.function(len(seed),int(prefix),*[pointer(v) for v in
            (x,seed,self.gain,goal,self.low,self.high,controls,states)])
        if rc or not np.isfinite(states).all() or not np.isfinite(controls).all():
            raise ArithmeticError(f'Feedback nominal left finite/input domain at code {rc}')
        return controls, states
