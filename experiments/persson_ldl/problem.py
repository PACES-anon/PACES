"""Common physical inputs, objective recovery and suffix certificates for the LDL sweep."""
from dataclasses import dataclass, replace
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from experiments.adaptive_reach.planner import _ActuatorMaps, model_key
from experiments.multistep_reach import common, flight, scout
from experiments.multistep_reach.actuator_floor import riccati_steps
from experiments.rotor_reuse import cohort
from experiments.scout_recovery.planner import _cost, _repair, _violation
from experiments.scout_settle import affine
from experiments.scout_settle.affine_cuts import AffineEnvelope
from experiments.scout_tail import planner as local

# Repair only a small numerical residual in the solver output, in original input units.
MAX_CONTROL_CORRECTION = 1e-4
MODELS = {}


@dataclass(frozen=True)
class Input:
    platform: str
    label: str
    family: str
    case: common.Case
    key: str


def inputs():
    items = []
    rotor = flight.cases()[0]
    for index, state in enumerate(cohort.states()):
        for price in cohort.PRICES:
            label = f"hover-{index:02d}-w{price:g}"
            case = replace(rotor,name=label,x0=state.copy(),price=price)
            family = "mild" if index < cohort.N_STARTS//2 else "demanding"
            items.append(Input("rotor",label,family,case,model_key(case)))
    for case in scout.cases():
        family = "docking" if "-dock-" in case.name else "moving"
        items.append(Input("scout",case.name,family,case,model_key(case)))
    return items


def _bank(case):
    # The same witness remains valid when the true control box is a subset
    # of the box used to compile its constant. Check every other model term.
    relaxed = replace(case, umin=-np.ones(2), umax=np.ones(2))
    key = model_key(relaxed)
    if (np.any(case.umin < relaxed.umin) or np.any(case.umax > relaxed.umax)
            or not affine.symmetric(relaxed)):
        raise ValueError("Scout model falls outside the certified relaxation")
    banks = []
    for path, digest in ((affine.PLANES,affine.PACKAGED_DIGEST),(local.CAPTURE,local.DIGEST)):
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid packaged dual witnesses: {path.name}")
        with np.load(path,allow_pickle=False) as data:
            if str(data["model_key"]) != key:
                raise ValueError("Model differs from the offline dual-witness model")
            if not banks:
                banks.append(AffineEnvelope(data["constants"],data["coefficients"]))
            else:
                return local.LocalEnvelope(data,banks[0])


def prepare(items):
    """Prepare observation-independent matrices once per fixed model and time the cost."""
    MODELS.clear()
    times = {}
    for item in items:
        if item.key in MODELS:
            continue
        case = item.case
        start = perf_counter_ns()
        # Zero terminal penalty gives the unconstrained, free-endpoint prefix cost.
        zero_terminal = replace(case,qf=np.zeros_like(case.qf))
        costs = [np.zeros_like(case.A)]
        costs.extend(p for p, _ in riccati_steps(zero_terminal))
        matrices = np.stack(costs)
        mid = perf_counter_ns()
        extra = _ActuatorMaps(case) if item.platform=="rotor" else _bank(case)
        end = perf_counter_ns()
        MODELS[item.key] = (matrices,extra)
        times[item.key] = dict(platform=item.platform, prefix_ms=(mid-start)/1e6,
                               strengthening_ms=(end-mid)/1e6)
    return times


class Suffix:
    def __init__(self, values):
        self.values = values

    def lower(self, horizon):
        return float(self.values[horizon])


def prefix(item, mode="paces"):
    """Compute query-dependent lower bounds on every as-yet unseen suffix."""
    case = item.case
    matrices, extra = MODELS[item.key]
    x = case.x0
    base = .5*((matrices @ x) @ x) + case.price*(np.arange(case.cap+1)+1)
    if mode=="strengthened":
        if item.platform=="rotor":
            bounds = extra.lower(case,*flight.envelope(case))[case.first:]
        else:
            bounds = extra.lower(case,affine.canonical(x))
        per_horizon = np.full(case.cap+1,-np.inf)
        per_horizon[case.first:] = np.where(np.isfinite(bounds),bounds,-np.inf)
        suffix = np.minimum.accumulate(per_horizon[::-1])[::-1]
        base[:-1] = np.maximum(base[:-1],suffix[1:])
    elif mode!="paces":
        raise ValueError(f"Unknown certificate {mode}")
    finite = np.isfinite(base)
    base[finite] -= 1e-10*np.maximum(1.,np.abs(base[finite]))
    base[~finite] = -np.inf
    return Suffix(base)


def recover(item,horizon,raw_controls):
    """Recover a feasible trajectory and price it in the original physical model."""
    case = item.case
    proposed = np.asarray(raw_controls,dtype=float)
    if proposed.shape != (horizon,len(case.r)) or not np.isfinite(proposed).all():
        raise ValueError("Invalid recursive LDL control sequence")
    controls = np.clip(proposed,case.umin,case.umax)
    states = np.empty((horizon+1,len(case.q)))
    states[0] = case.x0
    for k, control in enumerate(controls):
        states[k+1] = case.A @ states[k] + case.B @ control
    if item.platform=="scout" and _violation(case,controls,states) > 0.:
        controls, states = _repair(case,controls)
    if np.max(np.abs(proposed-controls)) > MAX_CONTROL_CORRECTION or _violation(case,controls,states)>0.:
        raise ArithmeticError("Physical recovery exceeded its allowed correction")
    platform = flight if item.platform=="rotor" else scout
    queue = platform.command_queue(case,controls,states)
    return _cost(case,controls,states), np.ascontiguousarray(queue)


def validate_queue(item,horizon,queue):
    """Recompute the physical objective from all dispatched wheel targets or motor thrusts."""
    case = item.case
    queue = np.asarray(queue,dtype=float)
    if queue.shape != (horizon,len(case.r)) or not np.isfinite(queue).all():
        raise ValueError("Wrong dispatch dimensions")
    states = np.empty((horizon+1,len(case.q)))
    controls = np.empty_like(queue)
    states[0] = case.x0
    for k, command in enumerate(queue):
        if item.platform == "rotor":
            controls[k] = command-flight.flight.MID
        else:
            controls[k] = (command-states[k,2:4])/np.diag(case.B[4:6])
        states[k+1] = case.A@states[k] + case.B@controls[k]
    platform = flight if item.platform=="rotor" else scout
    checked = platform.command_queue(case,controls,states)
    if _violation(case,controls,states)>1e-9 or not np.allclose(checked,queue,atol=1e-10,rtol=0):
        raise ArithmeticError("Dispatch failed independent physical replay")
    return _cost(case,controls,states)
