"""Certify a lower end for the native rotor horizon sweep using the common four-motor box."""
from dataclasses import dataclass, replace
from time import perf_counter_ns

import numpy as np
from experiments.multistep_reach import flight
from experiments.multistep_reach.actuator_floor import riccati_steps
from experiments.persson_ldl import problem
from experiments.scout_settle.affine_cuts import compile_witness
from . import bounds

GUARD = 1e-7
TABLES = {}


class Model:
    def __init__(self, case):
        if np.isfinite(case.xmin).any() or np.isfinite(case.xmax).any():
            raise ValueError("The clipped rotor incumbent assumes unbounded state coordinates")
        self.gains = [None] + [g for _,g in riccati_steps(case)]
        self.hs = np.arange(case.first,case.cap+1)
        self.hs_maps = {}

    def seed(self, case):
        # Project each feedback command before propagation, including all saturation effects.
        states = np.empty((case.cap+1,len(case.q)))
        controls = np.empty((case.cap,len(case.r)))
        states[0] = case.x0
        for k in range(case.cap):
            command = self.gains[case.cap-k] @ states[k]
            controls[k] = np.clip(command,case.umin,case.umax)
            states[k+1] = case.A@states[k]+case.B@controls[k]
        flight.command_queue(case,controls,states)
        running = .5*((states[:-1]**2)@case.q + (controls**2)@case.r) + case.price
        cumulative = np.r_[0.,np.cumsum(running)]
        terminal = .5*((states**2)@case.qf)
        return states,controls,cumulative,terminal

    def leading_floor(self, case, h):
        # Select a trial in condensed motor coordinates. The actual
        # pruning value comes from the independently guarded original Lagrangian.
        table = self.hs_maps[h]
        free = table.free @ case.x0
        lower, higher = table.box_lo, table.box_hi
        # Greedy coordinate ascent on the box-multiplier dual. A fixed work
        # budget limits the cost of constructing a witness; convergence is optional.
        diagonal = np.diag(table.inverse)
        multipliers = np.zeros_like(free)
        controls = free.copy()
        for _ in range(48):
            center = controls + diagonal*multipliers
            updated = (center-np.clip(center,lower,higher))/diagonal
            step = updated-multipliers
            support_delta = np.maximum(updated*lower,updated*higher)-np.maximum(multipliers*lower,multipliers*higher)
            improvement = step*(controls-.5*diagonal*step)-support_delta
            j = int(np.argmax(improvement))
            if improvement[j] <= 1e-12:
                break
            controls -= table.inverse[:,j]*step[j]
            multipliers[j]=updated[j]
        active = np.flatnonzero(multipliers)
        y = table.costate0 @ case.x0
        if len(active):
            y += table.costate_response[:,active] @ multipliers[active]
        if not np.isfinite(y).all():
            return -np.inf
        c,g = compile_witness(case,[h],y.reshape(h,-1))
        x = case.x0
        initial = .5*((x*x)@case.q)
        margin = 16*(len(x)+2)*np.finfo(float).eps * (
            np.abs(g[0]) @ (np.abs(case.A)@np.abs(x)) + abs(initial)+abs(c[0])+1.)
        return float(c[0]+g[0]@(case.A@x)+initial-margin)


@dataclass
class Window:
    first: int
    upper: float
    floors: dict
    anchor_controls: np.ndarray


def prepare(items):
    TABLES.clear()
    times = {}
    shared = {}
    for item in items:
        if item.key in TABLES:
            continue
        tick=perf_counter_ns()
        case = item.case
        key = problem.model_key(replace(case,price=0.))
        extra_bytes=0
        if key not in shared:
            model=Model(case)
            prepared=bounds.MODELS.get(item.key,{})
            powers = [np.eye(len(case.q))]
            for _ in range(case.cap):
                powers.append(case.A@powers[-1])
            powers = np.asarray(powers)
            steps = powers@case.B
            for h in model.hs:
                if h in prepared:
                    model.hs_maps[h]=prepared[h]
                else:
                    m=bounds.HorizonMap(case,int(h),powers,steps)
                    model.hs_maps[h]=m
                    extra_bytes+=sum(v.nbytes for v in vars(m).values() if isinstance(v,np.ndarray))
            shared[key]=model
        TABLES[item.key]=shared[key]
        times[item.key]=dict(setup_ms=(perf_counter_ns()-tick)/1e6, extra_map_bytes=extra_bytes)
    return times


def begin(item,mode="new"):
    if mode not in ("old","new"):
        raise ValueError(f"Unknown window mode {mode}")
    model = TABLES[item.key]
    case = item.case
    states,controls,cumulative,terminal = model.seed(case)
    upper = float(cumulative[-1]+terminal[-1])
    _, maps = problem.MODELS[item.key]
    floors = maps.lower(case,*flight.envelope(case))[case.first:]
    floors -= 1e-10*np.maximum(1.,np.abs(floors))
    guard = GUARD*max(1.,abs(upper))
    if mode=="new" and np.isfinite(upper):
        for i,h in enumerate(model.hs):
            if floors[i]>upper+guard:
                continue
            strengthened=model.leading_floor(case,int(h))
            floors[i]=np.fmax(floors[i],strengthened)
            if not np.isfinite(floors[i]) or floors[i]<=upper+guard:
                break
    floors = np.where(np.isfinite(floors),floors,-np.inf)
    # An unrecognized or inconsistent upper bound restores the primary search domain.
    eligible = np.flatnonzero(floors<=upper+GUARD*max(1.,abs(upper)))
    first = case.first
    if np.isfinite(upper) and len(eligible) and eligible[-1]==len(floors)-1:
        first = case.first + int(eligible[0])
    return Window(first,upper,dict(zip(map(int,model.hs),map(float,floors))),controls)
