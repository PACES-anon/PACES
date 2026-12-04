"""Consecutive fixed-horizon solves on the authors' recursive LDL factorization."""
import ctypes as C
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
_D = C.POINTER(C.c_double)


@lru_cache(maxsize=4)
def _library(directory):
    d = Path(directory)
    path = d / ("libpersson.dylib" if sys.platform == "darwin" else "libpersson.so")
    meta = json.loads((d/"manifest.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["binary_sha256"]:
        raise ValueError("Native binary differs from build manifest")
    if hashlib.sha256(Path(__file__).with_name("bridge.cpp").read_bytes()).hexdigest()!=meta["adapter_sha256"]:
        raise ValueError("Rebuild the native bridge after changing its source")
    lib=C.CDLL(str(path))
    lib.ldl_open.argtypes=[C.c_int]*4+[_D]*12+[C.c_double,C.c_double,C.c_int,C.c_double,C.POINTER(C.c_int)]
    lib.ldl_open.restype=C.c_void_p
    lib.ldl_step.argtypes=[C.c_void_p,C.c_int,_D,_D]
    lib.ldl_step.restype=C.c_int
    lib.ldl_close.argtypes=[C.c_void_p]
    lib.ldl_close.restype=None
    return lib,meta


def _get():
    return _library(str(Path(os.environ.get("PERSSON_LDL_BUILD", _ROOT/"build/persson_ldl")).resolve()))


def native_info():
    return dict(_get()[1], sigma=1e-3, adaptive_rho=False, polishing=False,
                termination_period=25, termination_units="original",
                state_box_scaling="Sx=1/sqrt(max(1,q,qf)), Su=1/sqrt(r); identity for unbounded states",
                warm_start="append zero input and propagated terminal state at each +1 pivot")


class Sweep:
    """Fresh first-horizon factor, then one upstream pivot update per ascending candidate."""
    def __init__(self, case, *, eps_abs=1e-6, eps_rel=1e-6, max_iter=20000, rho=.1):
        self._handle = None
        self._lib = _get()[0]
        nx,nu = case.B.shape
        self.nu=nu
        self.next_horizon=int(case.first)
        self.cap=int(case.cap)
        arrays = [np.ascontiguousarray(getattr(case,k),dtype=np.float64) for k in
                  ("A","B","x0","q","r","qf","xmin","xmax","umin","umax")]
        shapes = [(nx,nx),(nx,nu),(nx,),(nx,),(nu,),(nx,),(nx,),(nx,),(nu,),(nu,)]
        if [a.shape for a in arrays] != shapes or not (2<=case.first<=case.cap):
            raise ValueError("Unexpected model shapes or horizon range")
        if not all(np.isfinite(a).all() for a in arrays[:6]) or any(np.isnan(a).any() for a in arrays[6:]):
            raise ValueError("Nonfinite model, state, or missing bounds")
        if (not np.isfinite(arrays[-2:]).all() or np.any(arrays[3]<0) or np.any(arrays[4]<=0)
                or np.any(arrays[5]<0) or np.any(arrays[6]>0) or np.any(arrays[7]<0)
                or np.any(arrays[8]>=arrays[9])):
            raise ValueError("Expected semidefinite state weights, definite input weights, finite input boxes, and state boxes containing zero")
        if not (eps_abs>0 and eps_rel>0 and rho>0 and max_iter>0):
            raise ValueError("Positive solver settings required")
        # A diagonal change of units preserves dynamics, boxes, and every horizon cost.
        # Finite future state boxes identify the Scout class; rotor inputs keep their units.
        sx, su = np.ones(nx), np.ones(nu)
        if np.isfinite(arrays[6:8]).any():
            A, B, x, q, r, qf, xl, xu, ul, uu = arrays
            sx = 1.0 / np.sqrt(np.maximum(1.0, np.maximum(q, qf)))
            su = 1.0 / np.sqrt(r)
            arrays = [np.ascontiguousarray(v) for v in
                      (A*sx[None,:]/sx[:,None], B*su[None,:]/sx[:,None], x/sx,
                       q*sx**2, r*su**2, qf*sx**2, xl/sx, xu/sx, ul/su, uu/su)]
        # The native bridge passes D and E to OSQP's original-unit residual test.
        arrays.extend((sx,su))
        err=C.c_int()
        handle=self._lib.ldl_open(nx,nu,case.first,case.cap,*[a.ctypes.data_as(_D) for a in arrays],
                                  eps_abs,eps_rel,max_iter,rho,C.byref(err))
        if not handle:
            raise RuntimeError(f"Recursive LDL setup error {err.value}")
        self._handle=handle

    def solve(self, horizon):
        if self._handle is None or horizon!=self.next_horizon or horizon>self.cap:
            raise ValueError("Expected an open sweep and its next consecutive horizon")
        controls=np.empty((horizon,self.nu))
        d=np.empty(6)
        rc=self._lib.ldl_step(self._handle,horizon,controls.ctypes.data_as(_D),d.ctypes.data_as(_D))
        if rc:
            self.close()
            raise ArithmeticError(f"Recursive LDL solve/update at {horizon} returned {rc}")
        self.next_horizon += 1
        return dict(controls=controls,status=int(d[0]),iterations=int(d[1]),
                    primal_residual=d[2], dual_residual=d[3],
                    solver_objective=d[4], recursive_updates=int(d[5]))

    def close(self):
        if self._handle:
            self._lib.ldl_close(self._handle)
            self._handle=None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
