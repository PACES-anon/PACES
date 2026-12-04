"""Rotor-box dual bounds transferred through the active motor faces of a solved horizon."""
from dataclasses import replace
from time import perf_counter_ns

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from experiments.adaptive_reach.planner import model_key
from experiments.persson_ldl import problem
from experiments.multistep_reach import flight
from experiments.scout_settle.affine_cuts import compile_witness


# Refinement is delayed until the previous unconstrained/actuator suffix can
# actually be strengthened by a useful motor-face pattern.
FIRST_TRANSFER = 36
TRANSFER_STRIDE = 5
MODELS = {}


def _adjoints(case, influences):
    """Linear negative adjoint map for any trajectory x_1,...,x_h."""
    out = np.empty_like(influences)
    out[-1] = -case.qf[:,None] * influences[-1]
    for k in range(len(out)-2,-1,-1):
        out[k] = case.A.T @ out[k+1] - case.q[:,None] * influences[k]
    return out.reshape(-1,out.shape[-1])


class HorizonMap:
    """Condense a fixed horizon for witness construction, separate from native solves."""

    def __init__(self,case,h,powers,steps):
        n,m = case.B.shape
        size = h*m
        lift = np.zeros((h,n,size))
        for k in range(h):
            for j in range(k+1):
                lift[k,:,j*m:(j+1)*m] = steps[k-j]
        propagator = powers[1:h+1]
        lifted = lift.reshape(h*n,size)
        weight = np.tile(case.q,h)
        weight[-n:] = case.qf
        weighted = lifted.T * weight
        hessian = weighted @ lifted
        hessian.flat[::size+1] += np.tile(case.r,h)
        factor = cho_factor(hessian,lower=True,check_finite=False)
        self.inverse = cho_solve(factor,np.eye(size),check_finite=False)
        self.free = -cho_solve(factor,weighted @ propagator.reshape(-1,n),check_finite=False)
        state0 = propagator + (lifted @ self.free).reshape(h,n,n)
        self.costate0 = _adjoints(case,state0)
        # For a box multiplier lambda the free solution is u_free - H^-1 lambda.
        displacement = (lifted @ self.inverse).reshape(h,n,size)
        self.costate_response = -_adjoints(case,displacement)
        self.h = h
        self.box_lo = np.tile(case.umin,h)
        self.box_hi = np.tile(case.umax,h)

    def witness(self,x,faces,side):
        free = self.free @ x
        y = self.costate0 @ x
        if len(faces):
            face_values = np.where(side>0,self.box_hi[faces],self.box_lo[faces])
            gram = self.inverse[np.ix_(faces,faces)]
            multiplier = cho_solve(cho_factor(gram,lower=True,check_finite=False),
                                   free[faces]-face_values,check_finite=False)
            y += self.costate_response[:,faces] @ multiplier
        return y.reshape(self.h,-1)


def prepare(items):
    MODELS.clear()
    shared_models = {}
    start = perf_counter_ns()
    for item in items:
        if item.key in MODELS:
            continue
        case = item.case
        if (item.platform!="rotor" or not np.all(np.isneginf(case.xmin))
                or not np.all(np.isposinf(case.xmax)) or np.any(case.q<=0)
                or np.any(case.qf<=0) or np.any(case.r<=0)):
            raise ValueError("Expected the strictly weighted rotor model with motor boxes")
        # Time price is absent from the KKT matrices. Share the maps across prices.
        shared = model_key(replace(case,price=0.))
        if shared not in shared_models:
            powers = [np.eye(len(case.q))]
            for _ in range(case.cap):
                powers.append(case.A @ powers[-1])
            steps = [a @ case.B for a in powers[:-1]]
            powers = np.asarray(powers)
            maps = {h:HorizonMap(case,h,powers,steps)
                    for h in range(max(case.first,FIRST_TRANSFER+1),case.cap+1)}
            shared_models[shared] = maps
        MODELS[item.key] = shared_models[shared]
    return {"models":len(shared_models),"matrix_bytes":int(sum(
        data.nbytes for maps in shared_models.values() for obj in maps.values() for data in
        (obj.inverse,obj.free,obj.costate0,obj.costate_response,obj.box_lo,obj.box_hi))),
        "setup_ms":(perf_counter_ns()-start)/1e6}


class Query:
    """Store per-horizon valid floors; only their suffix minimum can end a sweep."""

    def __init__(self,item):
        self.item = item
        self.maps = MODELS[item.key]
        case = item.case
        matrices,actuator = problem.MODELS[item.key]
        x = case.x0
        self.base = .5*((matrices @ x) @ x)+(np.arange(case.cap+1)+1)*case.price
        self.floors = actuator.lower(case,*flight.envelope(case))
        self.floors[~np.isfinite(self.floors)] = -np.inf
        self.transfers = 0

    def individual(self,horizon):
        value = self.floors[horizon]
        return float(value - 1e-10*max(1.,abs(value))) if np.isfinite(value) else -np.inf

    def lower(self,t,raw_controls,current_J,incumbent_J):
        case = self.item.case
        if not case.first <= t <= case.cap:
            raise ValueError("Horizon outside the prepared interval")
        if t == case.cap:
            return np.inf
        if (t>=FIRST_TRANSFER and (self.transfers==0 or (t-FIRST_TRANSFER)%TRANSFER_STRIDE==0)
                and np.isfinite(current_J) and np.isfinite(incumbent_J)):
            self._transfer(t,raw_controls)
        bound = max(self.base[t],np.min(self.floors[t+1:]))
        return float(bound - 1e-10*max(1.,abs(bound))) if np.isfinite(bound) else -np.inf

    def _transfer(self,t,raw_controls):
        case = self.item.case
        motors = np.asarray(raw_controls)
        if motors.shape != (t,len(case.r)) or not np.isfinite(motors).all():
            return
        lo = (motors-case.umin) < 2e-5
        hi = (case.umax-motors) < 2e-5
        faces = np.flatnonzero(lo|hi)
        side = np.where(hi.ravel()[faces],1,-1)
        horizons = list(range(t+1,case.cap+1))
        try:
            witnesses = np.concatenate([self.maps[h].witness(case.x0,faces,side) for h in horizons])
        except np.linalg.LinAlgError:
            return
        if not np.all(np.isfinite(witnesses)):
            return
        constants, slope = compile_witness(case,horizons,witnesses)
        rhs = case.A @ case.x0
        initial = .5 * ((case.x0**2) @ case.q)
        guard = 16*(len(case.q)+2)*np.finfo(float).eps * (
            np.abs(slope) @ (np.abs(case.A) @ np.abs(case.x0)) + abs(initial) + np.abs(constants) + 1.)
        floor = constants + slope @ rhs + initial - guard
        valid = np.isfinite(floor)
        observed = np.asarray(horizons)[valid]
        self.floors[observed] = np.maximum(self.floors[observed],floor[valid])
        self.transfers += 1


def begin(item):
    return Query(item)
