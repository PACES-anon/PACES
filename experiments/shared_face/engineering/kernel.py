"""Shared first-face prefix proposals repriced with the frozen original dual."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from experiments.first_tick.native_forward import source_text as forward_source
from experiments.runtime_tail.native_bounds import SOURCE as RICCATI_SOURCE

HERE=Path(__file__).resolve().parent
DP,IP=ct.POINTER(ct.c_double),ct.POINTER(ct.c_int)
FIELDS=('A','B','d','x0','goal','q','r','qf','umin','umax')


def namespace(text,names,prefix):
    for name in names:
        text=re.sub(r'\b'+re.escape(name)+r'\b',prefix+name,text)
    return text


def source_text():
    original=forward_source()
    old="        dual_pair(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,price,y,U,free_lower+t,box_lower+t);"
    new="""        /* Only proposal controls/costates are needed here. Restricted-model
         * objectives are never candidate bounds and are not evaluated. */
        for(int k=0;k<h;k++)for(int a=0;a<m;a++) {
            double c=0.;for(int i=0;i<n;i++)c+=B[(k*n+i)*m+a]*y[k*n+i];
            U[k*m+a]=-c/r[a];
        }
        free_lower[t]=box_lower[t]=-INFINITY;"""
    if original.count(old)!=1:raise ValueError('Frozen forward recovery source changed')
    forward=namespace(original.replace(old,new),('factor','solve','solve_columns','forward','dual_pair',
        'ns_forward_workspace_size','ns_forward_bounds'),'ff_')
    riccati=namespace(RICCATI_SOURCE.read_text(),('dot','clip','factor','triangular','riccati','adjoint',
        'dual','ns_riccati_bounds'),'rb_')
    return forward+'\n'+riccati+'\n'+(HERE/'shared_face.c').read_text()


def ptr(a):return ct.cast(a.ctypes.data,DP)
def iptr(a):return ct.cast(a.ctypes.data,IP)


class SharedFaceKernel:
    def __init__(self,generated,*,max_horizon=60,max_states=12,max_controls=4,max_targets=60):
        self.capacity=(max_horizon,max_states,max_controls,max_targets)
        if any(type(v) is not int or v<1 for v in self.capacity):
            raise ValueError('Positive integer workspace dimensions required')
        compiler=shutil.which(os.environ.get('CC','cc'))
        if compiler is None:raise RuntimeError('A C compiler is required')
        version=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0]
        flags=['-O3','-std=c11','-ffp-contract=off','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared']
        source=source_text();source_hash=hashlib.sha256(source.encode()).hexdigest()
        key=hashlib.sha256((source_hash+compiler+version+repr(flags)).encode()).hexdigest()[:20]
        directory=Path(generated).resolve()/'shared_face'/key;directory.mkdir(parents=True,exist_ok=True)
        cfile=directory/'kernel.c';library=directory/('kernel.dylib' if sys.platform=='darwin' else 'kernel.so')
        if cfile.exists() and cfile.read_text()!=source:raise ValueError('Generated source changed')
        cfile.write_text(source)
        if not library.exists():
            temporary=library.with_name('.'+library.name+'.'+str(os.getpid())+'.tmp')
            try:
                subprocess.run([compiler,*flags,str(cfile),'-o',str(temporary),'-lm'],check=True,capture_output=True,text=True)
                temporary.replace(library)
            finally:temporary.unlink(missing_ok=True)
        self.library=ct.CDLL(str(library))
        sizing=self.library.sf_extra_workspace_size;sizing.argtypes=[ct.c_int]*4;sizing.restype=ct.c_size_t
        cap,n,m,count=self.capacity
        self.workspace=np.empty(sizing(cap,n,m,count),dtype=np.float64)
        self.faces=np.empty(cap*m,dtype=np.int32)
        self.controls=np.empty((count,cap,m));self.multipliers=np.empty((count,cap,n))
        self.free_controls=np.empty((count,cap,m))
        self.function=self.library.sf_shared_face
        self.function.argtypes=([ct.c_int]*4+[IP]+[DP]*10+[ct.c_double,ct.c_int,DP,ct.c_int,ct.c_double,ct.c_double]
            +[DP,DP,IP,IP,IP,DP,DP,DP,ct.c_size_t,IP,ct.c_size_t])
        self.function.restype=ct.c_int
        self.metadata={'engine':'shared equality-face forward proposal and original-box dual repricing',
            'scope':'one unchanged affine local-QP model; no bound from the restricted primal objective',
            'source_sha256':source_hash,'compiler':compiler,'compiler_version':version,'flags':flags,
            'library_sha256':hashlib.sha256(library.read_bytes()).hexdigest(),
            'workspace_capacity':list(self.capacity),'thread_safe':False,
            'guard':'original downward relative 1e-10 and incumbent relative 1e-7 unchanged',
            'fallback':'original full face loop from original free controls/seed for pattern/factor/update failure',
            'stage_count_scope':'scheduled forward/backward coverage; failed propagation may stop early',
            'omitted_work':'discarded restricted-problem objective repricing; original-box dual remains complete'}

    def evaluate(self,model,horizons,seed,free_cache,passes,face_tolerance,cutoff,*,diagnostics=False):
        started=perf_counter_ns();hs=np.ascontiguousarray(horizons,dtype=np.int32)
        cap,n,m,count=model.cap,len(model.q),len(model.r),len(hs)
        if cap>self.capacity[0] or n>self.capacity[1] or m>self.capacity[2] or count>self.capacity[3]:
            raise ValueError('Shared-face kernel capacity exceeded')
        arrays=tuple(np.ascontiguousarray(getattr(model,key),dtype=np.float64) for key in FIELDS)
        # Packed strides use this model's actual dimensions, not capacity strides.
        free=self.free_controls.ravel()[:count*cap*m].reshape(count,cap,m)
        controls=self.controls.ravel()[:count*cap*m].reshape(count,cap,m)
        multipliers=self.multipliers.ravel()[:count*cap*n].reshape(count,cap,n)
        for i,h in enumerate(hs):free[i,:h]=free_cache[int(h)][2]
        values=np.empty(count);status=np.empty(count,dtype=np.int32);active=np.empty(count,dtype=np.int32)
        work=np.empty(5,dtype=np.int32)
        rc=self.function(cap,n,m,count,iptr(hs),*map(ptr,arrays),float(model.price),len(seed),ptr(seed),
            passes,face_tolerance,cutoff,ptr(free),ptr(values),iptr(status),iptr(active),iptr(work),
            ptr(controls),ptr(multipliers),ptr(self.workspace),len(self.workspace),iptr(self.faces),len(self.faces))
        if rc:raise ArithmeticError('Shared-face native interface failed: '+str(rc))
        result={'raw_face_dual':values,'shared_status':status,'active_faces':active,
            'counters':dict(zip(('forward_passes','forward_stages','terminal_factorizations',
                'backward_stages','original_box_dual_evaluations'),map(int,work),strict=True)),
            'wall_ns':perf_counter_ns()-started}
        if diagnostics:
            result['controls']=[controls[i,:h].copy() for i,h in enumerate(hs)]
            result['multipliers']=[multipliers[i,:h].copy() for i,h in enumerate(hs)]
            result['initial_common_faces']=self.faces[:cap*m].reshape(cap,m).copy()
        return result
