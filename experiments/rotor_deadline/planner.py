"""Certified best-first search of native fixed-horizon motor QPs."""
from dataclasses import replace
from time import perf_counter_ns

import numpy as np

from experiments.adaptive_reach.planner import _ActuatorMaps, model_key
from experiments.multistep_reach import flight
from experiments.persson_ldl import bench, problem
from experiments.persson_ldl.native import Sweep
from experiments.rotor_tail.bounds import HorizonMap
from experiments.scout_settle.affine_cuts import compile_witness

# These tolerances and transfer budget are selected on the previous rotor cohort.
FACE_TOL = 2e-5
MAX_TRANSFERS = 2


class Prepared:
    """Reuse only model-specific matrices across observations."""

    def __init__(self, case, shared=None):
        tick = perf_counter_ns()
        if (len(case.r)!=4 or not np.all(np.isneginf(case.xmin)) or not np.all(np.isposinf(case.xmax))
                or np.any(case.q<=0) or np.any(case.qf<=0) or np.any(case.r<=0)
                or np.any(case.umin>=0) or np.any(case.umax<=0)):
            raise ValueError("Expected the positively weighted four-motor hover model with interior zero input")
        self.key = model_key(case)
        self.priceless_key = model_key(replace(case,price=0.))
        self.hs = np.arange(case.first,case.cap+1)
        self.actuators = _ActuatorMaps(case)
        power = np.eye(len(case.q))
        self.zero_input_cost = np.zeros_like(case.A)
        for _ in range(case.first):
            self.zero_input_cost += (power.T*case.q)@power
            power = case.A@power
        self.zero_input_cost += (power.T*case.qf)@power
        if shared is None:
            powers = [np.eye(len(case.q))]
            for _ in range(case.cap):
                powers.append(case.A@powers[-1])
            powers = np.asarray(powers)
            steps = powers@case.B
            self.maps = {int(h):HorizonMap(case,int(h),powers,steps) for h in self.hs}
        else:
            if shared.priceless_key != self.priceless_key:
                raise ValueError("Cannot share horizon maps across different models")
            self.maps = shared.maps
        self.matrix_bytes = sum(a.nbytes for a in vars(self.actuators).values() if isinstance(a,np.ndarray))
        self.matrix_bytes += self.zero_input_cost.nbytes+self.hs.nbytes
        if shared is None:
            self.matrix_bytes += sum(a.nbytes for m in self.maps.values()
                                     for a in vars(m).values() if isinstance(a,np.ndarray))
        self.setup_ms = (perf_counter_ns()-tick)/1e6

    def native(self,item,h):
        fixed=replace(item.case,first=h,cap=h)
        with Sweep(fixed,**bench.SETTINGS["rotor"]) as solver:
            return solver.solve(h)

    def basic_floors(self,case):
        x = case.x0
        common = .5*((x*x)@case.q)
        clock = common+self.hs*case.price
        floors = clock - 1e-10*np.maximum(1.,np.abs(clock))
        zero = .5*(x@self.zero_input_cost@x)+case.first*case.price
        if len(self.hs)>1 and np.all(floors[1:]>zero+bench.GUARD*max(1.,abs(zero))):
            return floors
        value = self.actuators.lower(case,*flight.envelope(case))[self.hs]
        finite = np.isfinite(value)
        floors[finite] = np.maximum(floors[finite],value[finite]-1e-10*np.maximum(1.,np.abs(value[finite])))
        return floors

    def transfer(self,case,source,raw,targets):
        """Propose active motor faces, then reprice each original dual Lagrangian."""
        high = (case.umax-raw)<FACE_TOL
        low = (raw-case.umin)<FACE_TOL
        faces = np.flatnonzero(high|low)
        sides = np.where(high.ravel()[faces],1,-1)
        ys = []
        for h in targets:
            keep = faces < int(h)*len(case.r)
            ys.append(self.maps[h].witness(case.x0,faces[keep],sides[keep]))
        joined=np.concatenate(ys)
        if not np.isfinite(joined).all():
            return np.full(len(targets),-np.inf)
        offsets,coeff = compile_witness(case,targets,joined)
        x=case.x0
        rhs=case.A@x
        initial=.5*((x*x)@case.q)
        rounding=16*(len(x)+2)*np.finfo(float).eps*(
            np.abs(coeff)@(np.abs(case.A)@np.abs(x))+abs(initial)+np.abs(offsets)+1.)
        lower = offsets+coeff@rhs+initial-rounding
        return np.where(np.isfinite(lower),lower,-np.inf)

    def fallback(self,item,floors,failed,attempted,iterations,native_ns,recovery_ns,tick,reason,witnesses,targets_count):
        """Withhold pruning when an accurate fresh candidate could not be recovered."""
        case=item.case
        candidates={}
        start=perf_counter_ns()
        with Sweep(case,**bench.SETTINGS["rotor"]) as solver:
            native_ns+=perf_counter_ns()-start
            for h in range(case.first,case.cap+1):
                start=perf_counter_ns()
                solved=solver.solve(h)
                native_ns+=perf_counter_ns()-start
                iterations+=solved["iterations"]
                attempted.append(h)
                if solved["status"]!=1:
                    raise ArithmeticError(f"Horizon {h} remains unresolved after full-scan retry")
                start=perf_counter_ns()
                candidates[h]=problem.recover(item,h,solved["controls"])[0]
                recovery_ns+=perf_counter_ns()-start
            start=perf_counter_ns()
        native_ns+=perf_counter_ns()-start
        winner=min(candidates,key=lambda h:(candidates[h],h))
        start=perf_counter_ns()
        solved=self.native(item,winner)
        native_ns+=perf_counter_ns()-start
        attempted.append(winner)
        iterations+=solved["iterations"]
        if solved["status"]!=1:
            raise ArithmeticError(f"Unable to produce a canonical dispatch at horizon {winner}")
        start=perf_counter_ns()
        cost,queue=problem.recover(item,winner,solved["controls"])
        recovery_ns+=perf_counter_ns()-start
        return dict(T=winner,J=cost,controls=solved["controls"],queue=queue,qps=len(attempted),
                    candidates=candidates,lower=dict(zip(map(int,self.hs),map(float,floors))),
                    native_ns=native_ns,iterations=iterations,recovery_ns=recovery_ns,
                    cert_ns=perf_counter_ns()-tick-native_ns-recovery_ns,status=1,
                    transfers=len(witnesses),witness_horizons=targets_count,pivots=witnesses,native_horizons=attempted,
                    fallback=True,failed_pilot=failed,fallback_reason=reason)

    def plan(self,item, *, transfer=True):
        tick=perf_counter_ns()
        case=item.case
        if item.platform!="rotor" or model_key(case)!=self.key or not np.isfinite(case.x0).all():
            raise ValueError("Observation differs from the prepared rotor model")
        floors=self.basic_floors(case)
        available=np.ones(len(self.hs),dtype=bool)
        candidates={}
        witnesses=[]
        attempted=[]
        selected=None
        incumbent=np.inf
        iterations=native_ns=recovery_ns=targets_count=0
        while True:
            guard=bench.GUARD*max(1.,abs(incumbent))
            unresolved=np.flatnonzero(available & (floors<=incumbent+guard))
            if len(unresolved)==0:
                break
            j=int(unresolved[np.argmin(floors[unresolved])])
            h=int(self.hs[j])
            begin=perf_counter_ns()
            attempted.append(h)
            try:
                solved=self.native(item,h)
            except (ArithmeticError,RuntimeError) as error:
                native_ns+=perf_counter_ns()-begin
                return self.fallback(item,floors,h,attempted,iterations,native_ns,
                                     recovery_ns,tick,str(error),witnesses,targets_count)
            native_ns+=perf_counter_ns()-begin
            iterations+=solved["iterations"]
            if solved["status"]!=1:
                return self.fallback(item,floors,h,attempted,iterations,native_ns,
                                     recovery_ns,tick,f"Native status {solved['status']}",witnesses,targets_count)
            begin=perf_counter_ns()
            raw=solved["controls"]
            try:
                value,physical=problem.recover(item,h,raw)
            except (ArithmeticError,ValueError) as error:
                recovery_ns+=perf_counter_ns()-begin
                return self.fallback(item,floors,h,attempted,iterations,native_ns,
                                     recovery_ns,tick,str(error),witnesses,targets_count)
            recovery_ns+=perf_counter_ns()-begin
            available[j]=False
            candidates[h]=value
            if selected is None or (value,h)<(incumbent,selected):
                incumbent,selected,commands,motors=value,h,raw,physical
            guard=bench.GUARD*max(1.,abs(incumbent))
            unresolved=np.flatnonzero(available & (floors<=incumbent+guard))
            if transfer and len(unresolved)>1 and len(witnesses)<MAX_TRANSFERS:
                witnesses.append(h)
                targets_count+=len(unresolved)
                try:
                    strengthened=self.transfer(case,h,raw,self.hs[unresolved])
                except np.linalg.LinAlgError:
                    continue
                floors[unresolved]=np.maximum(floors[unresolved],strengthened)
        if selected is None:
            raise ArithmeticError("No feasible native horizon")
        return dict(T=selected,J=incumbent,controls=commands,queue=motors,qps=len(candidates),
                    candidates=candidates,lower=dict(zip(map(int,self.hs),map(float,floors))),
                    native_ns=native_ns,iterations=iterations,recovery_ns=recovery_ns,
                    cert_ns=perf_counter_ns()-tick-native_ns-recovery_ns,status=1,
                    transfers=len(witnesses),witness_horizons=targets_count,pivots=witnesses,
                    native_horizons=attempted,fallback=False,failed_pilot=None,fallback_reason=None)
