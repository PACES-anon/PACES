"""Native nonlinear kernels and canonical HPIPM QPs for a shared GN-SQP loop.

All candidate-dependent model updates, initialization, solves and validation are
online work. Code generation and dimension-only solver setup are offline work.
The local-QP adapter is not an independent nonlinear optimization algorithm.
"""
import ctypes as ct
import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.fixed_nmpc import backend as reference
from experiments.fixed_nmpc.run import physical

from . import bounds

_DP = ct.POINTER(ct.c_double)
_VP = ct.c_void_p

_WRAPPER = r'''
#include <math.h>
#include <string.h>
#include "ns_step.h"
#include "ns_linear.h"
static int valid(const double *x) {
  double n=0.; for(int i=0;i<12;++i){if(!isfinite(x[i]))return 1;n+=x[i]*x[i];}
  return n>1e12 || fabs(cos(x[7]))<1e-3;
}
int ns_rollout(int N,const double *x,const double *u,double *X) {
  casadi_int iw[ns_step_SZ_IW+1]; double w[ns_step_SZ_W+1];
  memcpy(X,x,12*sizeof(double));
  for(int k=0;k<N;++k){
    if(valid(X+12*k))return k+1;
    const double *arg[]={X+12*k,u+4*k}; double *res[]={X+12*(k+1)};
    if(ns_step(arg,res,iw,w,0))return -1;
  }
  return valid(X+12*N)?N+1:0;
}
int ns_linearize(int N,const double *X,const double *U,double *A,double *B,double *d) {
  casadi_int iw[ns_linear_SZ_IW+1]; double w[ns_linear_SZ_W+1];
  double a[144],b[48],f[12]; double *res[]={a,b,f};
  for(int k=0;k<N;++k){
    if(valid(X+12*k))return k+1;
    const double *arg[]={X+12*k,U+4*k};
    if(ns_linear(arg,res,iw,w,0))return -1;
    for(int i=0;i<12;++i){
      double v=f[i];
      for(int j=0;j<12;++j){A[144*k+12*i+j]=a[i+12*j];v-=a[i+12*j]*X[12*k+j];}
      for(int j=0;j<4;++j){B[48*k+4*i+j]=b[i+12*j];v-=b[i+12*j]*U[4*k+j];}
      d[12*k+i]=v;
    }
  }
  return 0;
}
int ns_defect(int N,const double *X,const double *U,double *out) {
  casadi_int iw[ns_step_SZ_IW+1]; double w[ns_step_SZ_W+1],next[12];
  out[0]=0.; double *res[]={next};
  for(int k=0;k<N;++k){
    if(valid(X+12*k))return k+1;
    const double *arg[]={X+12*k,U+4*k}; if(ns_step(arg,res,iw,w,0))return -1;
    for(int i=0;i<12;++i)out[0]=fmax(out[0],fabs(next[i]-X[12*(k+1)+i]));
  }
  return 0;
}
void ns_affine(int N,int n,int m,const double *A,const double *B,const double *d,
               const double *x,const double *U,double *X) {
  memcpy(X,x,n*sizeof(double));
  for(int k=0;k<N;++k)for(int i=0;i<n;++i){
    double ax=0.,bu=0.;
    for(int j=0;j<n;++j)ax+=A[k*n*n+i*n+j]*X[k*n+j];
    for(int j=0;j<m;++j)bu+=B[k*n*m+i*m+j]*U[k*m+j];
    X[(k+1)*n+i]=ax+bu+d[k*n+i];
  }
}
/* Explicit public acados C API; no layout assumptions about opaque objects. */
typedef void (*setter)(void*,void*,int,const char*,void*);
typedef void (*getter)(void*,int,const char*,void*);
void ns_qp_update(void *set_address,void *config,void *input,int N,int n,int m,
                  const double *A,const double *B,const double *d,const double *x) {
  setter set=(setter)set_address; double a[n*n],b[n*m];
  for(int k=0;k<N;++k){
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)a[i+n*j]=A[k*n*n+i*n+j];
    for(int i=0;i<n;++i)for(int j=0;j<m;++j)b[i+n*j]=B[k*n*m+i*m+j];
    set(config,input,k,"A",a);set(config,input,k,"B",b);set(config,input,k,"b",(void*)(d+n*k));
  }
  set(config,input,0,"lbx",(void*)x);set(config,input,0,"ubx",(void*)x);
}
void ns_qp_get(void *get_address,void *output,int N,int n,int m,double *X,double *U,double *pi) {
  getter get=(getter)get_address;
  for(int k=0;k<N;++k){get(output,k,"x",X+n*k);get(output,k,"u",U+m*k);get(output,k,"pi",pi+n*k);}
  get(output,N,"x",X+n*N);
}
'''


def _array(value, shape=None):
    value = np.ascontiguousarray(value, dtype=np.float64)
    if (shape is not None and value.shape != shape) or not np.isfinite(value).all():
        raise ValueError("Invalid finite array shape")
    return value


def _ptr(value):
    return value.ctypes.data_as(_DP)


class NativeFlight:
    def __init__(self, generated):
        import casadi as ca
        if ca.__version__ != reference.CASADI_VERSION:
            raise ValueError("Use the common pinned CasADi version")
        x, u, expression = reference.symbolic_dynamics()
        step = ca.Function("ns_step", [x, u], [expression])
        linear = ca.Function("ns_linear", [x, u],
                             [ca.densify(ca.jacobian(expression, x)), ca.densify(ca.jacobian(expression, u)), expression])
        fingerprint = hashlib.sha256((_WRAPPER+step.serialize()+linear.serialize()).encode()).hexdigest()
        directory = Path(generated).resolve()/f"native_{fingerprint[:20]}"
        directory.mkdir(parents=True, exist_ok=True)
        library = directory/("runtime.dylib" if sys.platform == "darwin" else "runtime.so")
        if not library.exists():
            previous = Path.cwd()
            try:
                os.chdir(directory)
                step.generate("ns_step.c", {"with_header": True})
                linear.generate("ns_linear.c", {"with_header": True})
            finally:
                os.chdir(previous)
            (directory/"runtime.c").write_text(_WRAPPER)
            flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
            subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-O3", "-ffp-contract=off", "-fPIC",
                            *flags, "ns_step.c", "ns_linear.c", "runtime.c", "-lm", "-o", str(library)],
                           cwd=directory, check=True, capture_output=True, text=True)
        self.lib = ct.CDLL(str(library))
        self.lib.ns_rollout.argtypes = [ct.c_int, _DP, _DP, _DP]
        self.lib.ns_rollout.restype = ct.c_int
        self.lib.ns_linearize.argtypes = [ct.c_int, _DP, _DP, _DP, _DP, _DP]
        self.lib.ns_linearize.restype = ct.c_int
        self.lib.ns_defect.argtypes = [ct.c_int, _DP, _DP, _DP]
        self.lib.ns_defect.restype = ct.c_int
        self.lib.ns_affine.argtypes = [ct.c_int]*3+[_DP]*6
        self.lib.ns_affine.restype = None
        self.lib.ns_qp_update.argtypes = [_VP]*3+[ct.c_int]*3+[_DP]*4
        self.lib.ns_qp_update.restype = None
        self.lib.ns_qp_get.argtypes = [_VP]*2+[ct.c_int]*3+[_DP]*3
        self.lib.ns_qp_get.restype = None
        self.case = reference.case_for(30)
        self.metadata = {"source_sha256": fingerprint, "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
                         "compiler": subprocess.check_output([os.environ.get("CC", "cc"), "--version"], text=True).splitlines()[0],
                         "flags": "-std=c99 -O3 -ffp-contract=off -fPIC", "casadi": ca.__version__,
                         "platform": platform.platform()}

    def rollout(self, x0, U):
        U = _array(U)
        if U.ndim != 2 or U.shape[1] != 4 or not len(U):
            raise ValueError("Expected nonempty four-motor increments")
        x0 = _array(x0, (12,))
        X = np.empty((len(U)+1, 12))
        rc = self.lib.ns_rollout(len(U), _ptr(x0), _ptr(U), _ptr(X))
        if rc:
            raise ArithmeticError(f"Nonlinear prediction left Euler/finite domain at stage {rc-1}")
        return X

    def linearize(self, X, U):
        U = _array(U)
        if U.ndim != 2 or U.shape[1] != 4 or not len(U):
            raise ValueError("Expected nonempty four-motor increments")
        X = _array(X, (len(U)+1, 12))
        A, B, d = np.empty((len(U), 12, 12)), np.empty((len(U), 12, 4)), np.empty((len(U), 12))
        rc = self.lib.ns_linearize(len(U), _ptr(X), _ptr(U), _ptr(A), _ptr(B), _ptr(d))
        if rc or not all(np.isfinite(v).all() for v in (A, B, d)):
            raise ArithmeticError("Invalid native stage linearization")
        return A, B, d

    def defect(self, X, U):
        U = _array(U)
        if U.ndim != 2 or U.shape[1] != 4 or not len(U):
            raise ValueError("Expected nonempty four-motor increments")
        X = _array(X, (len(U)+1, 12))
        out = np.zeros(1)
        code = self.lib.ns_defect(len(U), _ptr(X), _ptr(U), _ptr(out))
        return (None, True) if code else (float(out[0]), False)

    def cost(self, X, U, price=.05):
        # A horizon-independent cache replaces repeated random-case construction.
        return reference.objective(self.case, np.asarray(X), np.asarray(U)) + (price-self.case.price)*len(U)

    def affine_rollout(self, model, U):
        U = _array(U)
        n, m, N = len(model.q), len(model.r), len(U)
        if U.shape != (N, m) or not 1 <= N <= model.cap:
            raise ValueError("Invalid affine control dimensions")
        X = np.empty((N+1, n))
        self.lib.ns_affine(N, n, m, _ptr(model.A), _ptr(model.B), _ptr(model.d), _ptr(model.x0), _ptr(U), _ptr(X))
        if not np.isfinite(X).all():
            raise ArithmeticError("Invalid affine recovery")
        return X

    def validate_queue(self, state, record):
        result = dict(record)
        horizon = result["T"]
        if not isinstance(horizon, (int, np.integer)) or not 6 <= horizon <= 60:
            raise ValueError("Invalid candidate horizon")
        raw = _array(result.get("raw_queue", result["queue"]), (horizon, 4))
        violation = float(max(0., np.max(-raw), np.max(raw-reference.MAX_MOTOR)))
        if violation > reference.MAX_CORRECTION:
            raise ArithmeticError("Raw motor excursion exceeds shared repair cap")
        queue = np.clip(raw, 0., reference.MAX_MOTOR)
        physical.checked_motors(queue)
        observed = reference.relative(np.asarray(state))+reference.GOAL
        states = self.rollout(observed, queue-reference.MID)
        nominal = _array(result.get("nominal_states", states), states.shape)
        defect, domain_error = self.defect(nominal, raw-reference.MID)
        if defect is not None:
            defect = max(defect, float(np.max(np.abs(nominal[0]-observed))))
        result.update(queue=queue.tolist(), raw_queue=raw.tolist(), states=states.tolist(), nominal_states=nominal.tolist(),
                      common_rollout_J=self.cost(states, queue-reference.MID),
                      correction=float(np.max(np.abs(queue-raw))), raw_box_violation=violation,
                      raw_violating_motor_samples=int(np.count_nonzero((raw < 0.) | (raw > reference.MAX_MOTOR))),
                      material_raw_violating_motor_samples=int(np.count_nonzero((raw < -1e-6) | (raw > reference.MAX_MOTOR+1e-6))),
                      trajectory_defect=defect, nominal_domain_error=domain_error,
                      predicted_ground=bool(np.any(states[:, 2] < 0.)))
        if not np.isfinite(result["J"]) or not np.isfinite(result["common_rollout_J"]):
            raise ArithmeticError("Nonfinite nonlinear objective")
        return result


class QpPool:
    """Dimension-prepared acados/HPIPM QPs; all numerical models update online.

    Status zero means solved. HPIPM warm_start=0 gives each candidate the same
    canonical initialization independently of which other candidates were visited.
    """
    def __init__(self, horizons, generated, native=None, template=None):
        self.horizons = tuple(sorted({int(n) for n in horizons}))
        if not self.horizons or min(self.horizons) < 1:
            raise ValueError("Expected positive candidate horizons")
        self.native = native or NativeFlight(generated)
        self.solvers = {}
        self.signature = None
        self.metadata = {"qp_solver": "PARTIAL_CONDENSING_HPIPM", "cond_N": 10,
                         "tolerance": 1e-7, "iterations": 100, "warm_start": 0,
                         "update": "public C ocp_qp_in_set; stage data in one native call"}
        if template is None:
            case = self.native.case
            cap = max(self.horizons)
            template = bounds.LocalQuadraticModel(
                np.tile(case.A, (cap, 1, 1)), np.tile(case.B, (cap, 1, 1)),
                np.tile(reference.GOAL-case.A@reference.GOAL, (cap, 1)),
                reference.GOAL, reference.GOAL, case.q, case.r, case.qf, case.umin, case.umax, case.price)
        self.prepare(template)

    def prepare(self, model):
        """Set up dimensions/constant weights before any measured controller call."""
        from acados_template import AcadosOcpQp, AcadosOcpQpOptions, AcadosOcpQpSolver
        signature = tuple(np.asarray(v).tobytes() for v in (model.goal, model.q, model.r, model.qf, model.umin, model.umax))
        if self.signature is not None:
            if signature != self.signature:
                raise ValueError("Changed weights or bounds require a separately prepared pool")
            return
        source = Path(os.environ["ACADOS_SOURCE_DIR"])
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != reference.ACADOS_COMMIT:
            raise ValueError("Use pinned acados v0.6.0 commit for the shared QP backend")
        self.metadata["acados_commit"] = revision
        n, m = len(model.q), len(model.r)
        for N in self.horizons:
            qp = AcadosOcpQp(N)
            for k in range(N+1):
                final = k == N
                qp.set("Q", k, np.diag(model.qf if final else model.q))
                qp.set("q", k, -(model.qf if final else model.q)*model.goal)
                qp.set("R", k, np.zeros((0, 0)) if final else np.diag(model.r))
                qp.set("r", k, np.zeros(0 if final else m))
                qp.set("S", k, np.zeros((0 if final else m, n)))
                if not final:
                    qp.set("A", k, np.eye(n))
                    qp.set("B", k, np.zeros((n, m)))
                    qp.set("b", k, np.zeros(n))
                    qp.set("lbu", k, model.umin.copy())
                    qp.set("ubu", k, model.umax.copy())
                    qp.set("lbu_mask", k, np.ones(m))
                    qp.set("ubu_mask", k, np.ones(m))
                    qp.set("idxb", k, np.arange(m+n if k == 0 else m))
                    qp.set("idxs_rev", k, -np.ones(m+n if k == 0 else m, dtype=int))
            qp.set("lbx", 0, model.goal.copy())
            qp.set("ubx", 0, model.goal.copy())
            qp.set("lbx_mask", 0, np.ones(n))
            qp.set("ubx_mask", 0, np.ones(n))
            qp.set("idxe", 0, np.arange(m, m+n))
            opts = AcadosOcpQpOptions()
            opts.qp_solver = "PARTIAL_CONDENSING_HPIPM"
            opts.cond_N = min(N, 10)
            opts.iter_max = 100
            opts.warm_start = 0
            opts.tol_stat = opts.tol_eq = opts.tol_ineq = opts.tol_comp = 1e-7
            self.solvers[N] = AcadosOcpQpSolver(qp, opts=opts)
        self.signature = signature
        library = source/"lib"/("libacados.dylib" if sys.platform == "darwin" else "libacados.so")
        self.api = ct.CDLL(str(library))
        self.set_address = ct.cast(self.api.ocp_qp_in_set, _VP)
        self.get_address = ct.cast(self.api.ocp_qp_out_get, _VP)

    def solve(self, model, N, slow=False):
        started = perf_counter_ns()
        if self.signature is None:
            raise RuntimeError("Call pool.prepare(template_model) outside measurement first")
        if N not in self.solvers or N > model.cap:
            raise ValueError("Unprepared or out-of-range horizon")
        signature = tuple(np.asarray(v).tobytes() for v in (model.goal, model.q, model.r, model.qf, model.umin, model.umax))
        if signature != self.signature:
            raise ValueError("Model cost or input box changed")
        solver = self.solvers[N]
        n, m = len(model.q), len(model.r)
        if slow:
            for k in range(N):
                for key, value in (("A", model.A[k]), ("B", model.B[k]), ("b", model.d[k])):
                    solver.qp.set(key, k, value.copy())
            solver.qp.set("lbx", 0, model.x0.copy())
            solver.qp.set("ubx", 0, model.x0.copy())
            solver._set_initial_qp_data_in_c()
        else:
            self.native.lib.ns_qp_update(self.set_address, solver.c_config, solver.c_in, N, n, m,
                                         _ptr(model.A), _ptr(model.B), _ptr(model.d), _ptr(model.x0))
        updated = perf_counter_ns()
        status = int(solver.solve())
        solved = perf_counter_ns()
        X, U, pi = np.empty((N+1, n)), np.empty((N, m)), np.empty((N, n))
        if slow:
            X[:] = [solver.get(k, "x") for k in range(N+1)]
            U[:] = [solver.get(k, "u") for k in range(N)]
            pi[:] = [solver.get(k, "pi") for k in range(N)]
        else:
            self.native.lib.ns_qp_get(self.get_address, solver.c_out, N, n, m, _ptr(X), _ptr(U), _ptr(pi))
        stats = solver.get_stats("statistics")
        residuals = reference._safe_numbers(stats[-1, 7:11])
        result = {"status": status, "iterations": int(solver.get_stats("iter")), "residuals": residuals,
                  "solver_time_s": float(solver.get_stats("time_tot")), "raw_controls": U.copy(),
                  "nominal_states": X.copy(), "multipliers": pi}
        if status != 0 or not all(np.isfinite(a).all() for a in (U, X, pi)):
            result["error"] = f"Unresolved HPIPM candidate status {status}"
        else:
            violation = float(max(0., np.max(model.umin-U), np.max(U-model.umax)))
            result["raw_box_violation"] = violation
            if violation > reference.MAX_CORRECTION:
                result["error"] = "QP motor residual exceeds shared numerical-repair cap"
            else:
                controls = np.clip(U, model.umin, model.umax)
                states = bounds.rollout(model, controls) if slow else self.native.affine_rollout(model, controls)
                result.update(states=states, controls=controls, J=bounds.primal_cost(model, states, controls),
                              correction=float(np.max(np.abs(controls-U))))
        done = perf_counter_ns()
        result.update(wall_ns=done-started,
                      component_ns={"update": updated-started, "solve": solved-updated, "recover": done-solved})
        return result


class FastNmpc(reference.FixedNmpc):
    """Original full acados SQP policy with flat I/O and native warm rollout.

    The SQP strategy, horizon, tolerances and objective match the frozen strong
    baseline. Native arithmetic can change roundoff and a near-threshold SQP
    stopping iteration; slow-reference controls are checked to solver tolerance.
    """
    def __init__(self, horizon=30, generated=None, native=None):
        if generated is None:
            raise ValueError("Supply a generated-code directory")
        self.native = native or NativeFlight(generated)
        super().__init__(horizon, scheme="SQP", directory=generated)
        self.metadata.update(implementation="flat acados I/O and native warm rollout", native=self.native.metadata)

    def request(self, state, elapsed_stages=4, seed_u=None, reset_memory=False):
        started = perf_counter_ns()
        result = {"T": self.horizon, "qps": 0, "scheme": self.scheme,
                  "elapsed_stages": int(elapsed_stages), "warm_started": self.previous is not None or seed_u is not None,
                  "explicit_seed": seed_u is not None, "reset_memory": bool(reset_memory)}
        try:
            observed = reference.relative(_array(state, (12,)))+reference.GOAL
            if not isinstance(elapsed_stages, (int, np.integer)) or elapsed_stages < 0:
                raise ValueError("elapsed_stages must be a nonnegative integer")
            if reset_memory:
                self.solver.reset(reset_qp_solver_mem=1)
            guess_u = (reference.shifted_controls(self.previous, self.horizon, elapsed_stages)
                       if seed_u is None else _array(seed_u, (self.horizon, 4)).copy())
            result["warm_rollout_reset"] = False
            try:
                guess_x = self.native.rollout(observed, guess_u)
            except ArithmeticError:
                guess_u = np.zeros_like(guess_u)
                guess_x = self.native.rollout(observed, guess_u)
                result["warm_rollout_reset"] = True
            self.solver.set_flat("x", guess_x.ravel())
            self.solver.set_flat("u", guess_u.ravel())
            self.solver.constraints_set(0, "lbx", observed)
            self.solver.constraints_set(0, "ubx", observed)
            initialized = perf_counter_ns()
            status = int(self.solver.solve())
            solved = perf_counter_ns()
            raw_u = self.solver.get_flat("u").reshape(self.horizon, 4)
            raw_x = self.solver.get_flat("x").reshape(self.horizon+1, 12)
            residuals = np.asarray(self.solver.get_residuals(recompute=True))
            iterations = int(self.solver.get_stats("sqp_iter"))
            result.update(status=status, iterations=iterations, qps=iterations,
                          residuals=reference._safe_numbers(residuals),
                          solver_time_s=float(self.solver.get_stats("time_tot")), iteration_limit=status == 2,
                          converged=bool(status == 0 and np.isfinite(residuals).all() and np.max(residuals) <= reference.TOL))
            # Keep the actual returned iterate even when it cannot be delivered.
            # JSON serialization maps nonfinite values to null; explicit counts
            # distinguish an invalid solver array from missing observations.
            result.update(raw_queue=(raw_u+reference.MID).tolist(), raw_controls=raw_u.tolist(),
                          nominal_states=raw_x.tolist(),
                          raw_control_nonfinite_count=int(np.count_nonzero(~np.isfinite(raw_u))),
                          raw_state_nonfinite_count=int(np.count_nonzero(~np.isfinite(raw_x))))
            if result["raw_control_nonfinite_count"] or result["raw_state_nonfinite_count"]:
                raise ArithmeticError("Nonfinite nonlinear solver iterate")
            violation = reference.motor_violation(raw_u)
            result["raw_box_violation"] = violation
            if status not in (0, 2):
                raise ArithmeticError(f"acados returned unusable status {status}")
            controls = np.clip(raw_u, self.case.umin, self.case.umax)
            self.previous = controls.copy() if violation <= reference.MAX_CORRECTION else None
            result.update(queue=(raw_u+reference.MID).tolist(),
                          J=reference.objective(self.case, raw_x, raw_u), correction=0.,
                          initial_defect=float(np.max(np.abs(raw_x[0]-observed))))
            result["component_ns"] = {"initialize": initialized-started, "solve": solved-initialized,
                                      "recover": perf_counter_ns()-solved}
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            self.previous = None
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["wall_ns"] = perf_counter_ns()-started
        return result
