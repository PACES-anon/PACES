"""Streaming HOP linear-fractional composition for affine tracking and fixed x0.

This independent implementation uses an exact homogeneous coordinate with a
constant positive bookkeeping cost, and a rectangular terminal residual. The
model may be time varying; H' H and Lr' Lr must be positive definite.
Unchanged weight factors are cached across stages. No diagonal jitter is used.
"""
import numpy as np
from prefix_lqr import Result


def sym(v):
    return 0.5*(v+v.T)


def lft_search(x0, stages, min_horizon, time_price, stopping="prefix", trace=None):
    """Use two-phase HOP's E,F,G identities online, applying an optional bound."""
    if stopping not in ("prefix", "time", "off") or time_price < 0:
        raise ValueError("invalid stopping rule or time price")
    n = len(x0)
    z0 = np.r_[x0, 1.0]
    eye = np.eye(n)
    gauge = 1.0  # Cost paid per step in the homogeneous quadratic only.
    aug_a = np.eye(n+1)
    last_h = last_r = None
    full_best = np.inf
    t_best = None
    for t, s in enumerate(stages, 1):
        if s.H is not last_h:
            q = s.H.T @ s.H
            q_inv = np.linalg.solve(q, eye)
            right_inverse = q_inv @ s.H.T
            last_h = s.H
        if s.Lr is not last_r:
            r_inv = np.linalg.solve(s.Lr.T @ s.Lr, np.eye(s.B.shape[1]))
            last_r = s.Lr
        center = right_inverse @ s.y
        residual = s.y - s.H @ center
        shift = np.r_[center, 1.0]
        e = np.outer(shift, shift)/(2*gauge + residual @ residual)
        e[:n,:n] += q_inv
        aug_a[:n,:n], aug_a[:n,-1] = s.A, s.a
        f = e @ aug_a.T
        g = aug_a @ f
        g[:n,:n] += s.B @ r_inv @ s.B.T
        if t == 1:
            eb, fb, gb = e, f, sym(g)
        else:
            rhs = np.column_stack((fb.T, f))
            left, right = np.split(np.linalg.solve(e+gb, rhs), 2, axis=1)
            eb, fb, gb = sym(eb - fb @ left), fb @ right, sym(g - f.T @ right)
        if t < min_horizon:
            continue
        D = np.column_stack((s.C, -s.d))
        M = D @ fb.T
        e_terminal = sym(eb - M.T @ np.linalg.solve(np.eye(len(s.d)) + D @ gb @ D.T, M))
        value = float(0.5*z0 @ np.linalg.solve(e_terminal, z0) + t*(time_price-gauge))
        if value < full_best:
            t_best, full_best = t, value
        if not np.isfinite(value):
            raise ArithmeticError(f"nonfinite search value at {t}")
        free = float("nan")
        if stopping == "prefix" or trace is not None:
            free = float(0.5*z0 @ np.linalg.solve(eb, z0) - t*gauge)
        lower = free + (t+1)*time_price
        if trace is not None:
            trace.append((t, value, free))
        threshold = lower if stopping == "prefix" else (t+1)*time_price
        if stopping != "off" and threshold > full_best + 1e-11*max(1.0,abs(full_best),abs(threshold)):
            break
    if t_best is None:
        raise ValueError("no admissible horizon")
    return Result(t_best,full_best,t,free,lower)


def covariance_search(x0, stages, min_horizon, time_price, stopping="prefix", trace=None):
    """Fixed-initial-state cost-to-come in a standard covariance chart.

    A separate comparison, not the authors' HOP-LFT implementation. Uses a
    subtractive covariance update, solves in residual/measurement space,
    and propagates free-endpoint value b and predicted center m.
    """
    n=len(x0)
    m=x0.copy()
    P=np.zeros((n,n))
    b=0.0
    full_best=np.inf
    t_best=None
    last_r = last_h = last_c = None
    for t,s in enumerate(stages,1):
        if s.Lr is not last_r:
            rinv=np.linalg.solve(s.Lr.T @ s.Lr,np.eye(s.B.shape[1]))
            last_r=s.Lr
        if s.H is not last_h:
            eye_h=np.eye(len(s.y))
            last_h=s.H
        if s.C is not last_c:
            eye_c=np.eye(len(s.d))
            last_c=s.C
        hp=s.H@P
        g=s.y-s.H@m
        sol=np.linalg.solve(eye_h+hp@s.H.T,np.column_stack((g,hp)))
        b+=0.5*g@sol[:,0]
        m=s.A@(m+hp.T@sol[:,0])+s.a
        P=sym(s.A@(P-hp.T@sol[:,1:])@s.A.T+s.B@rinv@s.B.T)
        if t<min_horizon:
            continue
        h=s.d-s.C@m
        value=float(b+t*time_price+0.5*h@np.linalg.solve(eye_c+s.C@P@s.C.T,h))
        if value < full_best:
            full_best,t_best=value,t
        if not np.isfinite(value):
            raise ArithmeticError(f"nonfinite covariance value at {t}")
        if trace is not None:
            trace.append((t,value,b))
        lower=b+(t+1)*time_price
        threshold = lower if stopping == "prefix" else (t+1)*time_price
        if stopping != "off" and threshold>full_best+1e-11*max(1.0,abs(full_best),abs(threshold)):
            break
    if t_best is None:
        raise ValueError("no admissible horizon")
    return Result(t_best,full_best,t,float(b),float(lower))
