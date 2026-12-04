"""Development-only warm-Jacobian Scout experiment; NEVER formal timing evidence.

No registered source is changed.  The six selected-headroom cases are exactly
those in the existing 18-row headroom census at fixed reserve .05.  Every
candidate receives a full copied-state prediction; the 1e-7 inverse residual
and original physical boxes remain unchanged.  Cross-tick caches make the
controller history part of the input and must be restored/reset on replay.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter,process_time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import mujoco
import numpy as np
from experiments.scout_actuation.actuator import SampledWheelGovernor,ActuationResult
from experiments.scout_mujoco.plant import Plant


class WarmFeedback(SampledWheelGovernor):
    """Validated cross-tick derivative warm starts, never cached predictions."""
    def __init__(self,robot,*,secant=True,warm_command=True,**kwargs):
        self.secant=bool(secant)
        self.warm_command=bool(warm_command)
        super().__init__(robot,**kwargs)

    def reset(self,robot):
        super().reset(robot)
        self._jacobian=None
        self._previous_wheels=None
        self.last_diagnostics={}

    def command(self,robot,target_mps,*,desired_next_mps=None):
        wall_start,cpu_start=perf_counter(),process_time()
        if robot.model is not self._model:raise ValueError('reset before changing model')
        reference=np.clip(self._four(target_mps),-self.speed_limit,self.speed_limit)
        current=robot.data.qvel[robot._wheels].copy()*robot.radius
        max_delta=(self.acceleration_limit-self.acceleration_reserve)*robot.dt
        requested=reference if desired_next_mps is None else self._four(desired_next_mps)
        requested=np.clip(requested,-self.speed_limit+self.reference_speed_reserve,
                          self.speed_limit-self.reference_speed_reserve)
        desired=np.clip(current+np.clip(requested-current,-max_delta,max_delta),
                        -self.speed_limit+1e-7,self.speed_limit-1e-7)
        calls=refreshes=backtracks=0
        cached=self._jacobian is not None
        def predict(target):
            nonlocal calls
            mujoco.mj_copyData(self._shadow,robot.model,robot.data)
            self._shadow.ctrl[robot._drives]=target/robot.radius
            mujoco.mj_step(robot.model,self._shadow)
            calls+=1
            return self._shadow.qvel[robot._wheels].copy()*robot.radius
        # The live applied command is used, not an earlier discarded proposal.
        # The measured wheel increment transports only the initial guess.
        if self.warm_command and self._previous_wheels is not None:
            command=robot.data.ctrl[robot._drives]*robot.radius+(current-self._previous_wheels)
        else:
            command=current.copy()
        command=np.clip(command,-self.speed_limit,self.speed_limit)
        predicted=predict(command)
        jacobian=None if self._jacobian is None else self._jacobian.copy()
        iterations=0
        for iterations in range(1,self.maximum_iterations+1):
            residual=desired-predicted
            if np.max(np.abs(residual))<=self.residual_tolerance:break
            if jacobian is None:
                jacobian=np.column_stack([(predict(command+self.finite_difference*self._eye[i])-predicted)
                                          /self.finite_difference for i in range(4)])
                refreshes+=1
            delta=np.linalg.lstsq(jacobian,residual,rcond=1e-5)[0]
            delta=np.clip(delta,-.03,.03)
            old_error=float(residual@residual)
            for line,alpha in enumerate((1.,.5,.25,.125,.0625)):
                candidate=np.clip(command+alpha*delta,-self.speed_limit,self.speed_limit)
                candidate_prediction=predict(candidate)
                candidate_residual=desired-candidate_prediction
                new_error=float(candidate_residual@candidate_residual)
                if new_error<old_error:
                    displacement=candidate-command
                    change=candidate_prediction-predicted
                    denom=float(displacement@displacement)
                    if new_error>.25*old_error:
                        jacobian=None
                    elif self.secant and denom>1e-20:
                        jacobian += np.outer(change-jacobian@displacement,displacement)/denom
                    command,predicted=candidate,candidate_prediction
                    backtracks+=line
                    break
            else:
                backtracks+=5
                jacobian=None
        speed_excess=max(0.,float(np.max(np.abs(predicted)))-self.speed_limit)
        acceleration_excess=max(0.,float(np.max(np.abs(predicted-current)))/robot.dt-self.acceleration_limit)
        converged=bool(np.max(np.abs(desired-predicted))<=self.residual_tolerance)
        feasible=bool(speed_excess<=1e-10 and acceleration_excess<=1e-10)
        self._jacobian=jacobian.copy() if converged and feasible and jacobian is not None else None
        self._previous_wheels=current.copy()
        self.last_diagnostics=dict(cached_jacobian=cached,fresh_jacobians=refreshes,
                                   line_backtracks=backtracks)
        return ActuationResult(command,predicted,desired,calls,iterations,converged,feasible,
            speed_excess,acceleration_excess,perf_counter()-wall_start,process_time()-cpu_start)


def factory(name,robot):
    if name=='baseline':return SampledWheelGovernor(robot)
    if name=='warm':return WarmFeedback(robot,secant=False)
    if name=='secant':return WarmFeedback(robot,secant=True)
    if name=='warm_j_only':return WarmFeedback(robot,secant=True,warm_command=False)
    raise ValueError(name)


def reset(robot,speed):
    robot.reset(0.,0.,0.)
    robot.data.qvel[0]=speed
    robot.data.qvel[robot._wheels]=speed/robot.radius
    robot.data.ctrl[robot._drives]=speed/robot.radius
    mujoco.mj_forward(robot.model,robot.data)


def target(tick,speed,side):
    result=np.array([speed,speed] if tick<100 else [.75,.4] if tick<1100
                    else [-.3,.6] if tick<1800 else [0.,0.])
    return result[::-1] if side<0 else result


def stats():
    return dict(wall=[],cpu=[],calls=[],iterations=[],refreshes=[],cached=[],
                violations=0,infeasible=0,unconverged=0,max_speed=0.,max_accel=0.,
                max_command=0.,prediction_error=0.,first_failure=None,
                computed_trace=hashlib.sha256(),physical_trace=hashlib.sha256())


def record(s,r,before,after,dt,tick,g):
    a=float(np.max(abs(after-before))/dt);v=float(np.max(abs(after)))
    bad=a>1. or v>.75
    s['wall'].append(r.wall_seconds*1000);s['cpu'].append(r.cpu_seconds*1000)
    s['calls'].append(r.prediction_steps);s['iterations'].append(r.iterations)
    diagnostic=getattr(g,'last_diagnostics',{})
    s['refreshes'].append(diagnostic.get('fresh_jacobians',None))
    s['cached'].append(diagnostic.get('cached_jacobian',False))
    s['violations']+=int(bad);s['infeasible']+=int(not r.feasible);s['unconverged']+=int(not r.converged)
    s['max_speed']=max(s['max_speed'],v);s['max_accel']=max(s['max_accel'],a)
    s['max_command']=max(s['max_command'],float(np.max(abs(r.motor_targets_mps))))
    s['prediction_error']=max(s['prediction_error'],float(np.max(abs(after-r.predicted_wheel_speeds_mps))))
    if (bad or not r.feasible or not r.converged) and s['first_failure'] is None:
        s['first_failure']=dict(tick=tick,speed=v,acceleration=a,feasible=r.feasible,converged=r.converged)
    s['computed_trace'].update(np.r_[r.motor_targets_mps,r.predicted_wheel_speeds_mps,
                                     r.desired_wheel_speeds_mps,r.prediction_steps,r.iterations,
                                     r.converged,r.feasible].astype('<f8').tobytes())
    s['physical_trace'].update(np.r_[r.motor_targets_mps,after].astype('<f8').tobytes())


def summarize(s):
    summary={k:v for k,v in s.items() if k not in ('wall','cpu','calls','iterations','refreshes','cached','computed_trace','physical_trace')}
    for key in ('wall','cpu','calls','iterations'):
        for p in (50,95,99,100):summary[f'{key}_p{p}']=float(np.percentile(s[key],p))
        summary[key+'_mean']=float(np.mean(s[key]))
    summary['wall_over_2ms']=sum(x>2. for x in s['wall'])
    summary['cpu_over_2ms']=sum(x>2. for x in s['cpu'])
    summary['fresh_jacobians']=sum(x for x in s['refreshes'] if x is not None)
    summary['cached_calls']=sum(s['cached'])
    summary['computed_trace_sha256']=s['computed_trace'].hexdigest()
    summary['physical_trace_sha256']=s['physical_trace'].hexdigest()
    return summary


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--mode',choices=('closed','paired'),default='closed')
    p.add_argument('--methods',nargs='+',default=['baseline','warm','secant'])
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    model=ROOT/'build/reviewer-live-deps/scout/plant'
    robot=Plant(model);rows=[]
    if args.mode=='paired' and args.methods[0]!='baseline':raise ValueError('paired reference must be baseline')
    for repeat in range(args.repeat):
        for ci,(speed,side) in enumerate(( (speed,side) for speed in (0.,.2,.4) for side in (-1,1))):
            methods=list(args.methods)
            if args.mode=='closed':
                methods=methods[ci%len(methods):]+methods[:ci%len(methods)]
                if repeat%2:methods=methods[::-1]
            else:reset(robot,speed)
            governors={name:factory(name,robot) for name in methods}
            values={name:stats() for name in methods}
            if args.mode=='closed':
                for name in methods:
                    reset(robot,speed);g=governors[name];g.reset(robot);s=values[name]
                    for tick in range(2500):
                        before=robot.data.qvel[robot._wheels].copy()*robot.radius
                        r=g.command(robot,target(tick,speed,side))
                        robot.data.ctrl[robot._drives]=r.motor_targets_mps/robot.radius
                        mujoco.mj_step(robot.model,robot.data);mujoco.mj_forward(robot.model,robot.data)
                        after=robot.data.qvel[robot._wheels].copy()*robot.radius
                        record(s,r,before,after,robot.dt,tick,g)
            else:
                shadow=mujoco.MjData(robot.model)
                for tick in range(2500):
                    before=robot.data.qvel[robot._wheels].copy()*robot.radius
                    rotation=(tick+ci+repeat)%len(methods)
                    order=methods[rotation:]+methods[:rotation]
                    results={}
                    for name in order:
                        g=governors[name];r=g.command(robot,target(tick,speed,side));results[name]=r
                        # Counterfactual ordinary physics validates each proposed
                        # command without changing the common measured input.
                        mujoco.mj_copyData(shadow,robot.model,robot.data)
                        shadow.ctrl[robot._drives]=r.motor_targets_mps/robot.radius
                        mujoco.mj_step(robot.model,shadow)
                        after=shadow.qvel[robot._wheels].copy()*robot.radius
                        record(values[name],r,before,after,robot.dt,tick,g)
                    robot.data.ctrl[robot._drives]=results['baseline'].motor_targets_mps/robot.radius
                    mujoco.mj_step(robot.model,robot.data);mujoco.mj_forward(robot.model,robot.data)
            for name in methods:
                row=dict(mode=args.mode,repeat=repeat,method=name,initial_speed_mps=speed,turn_side=side,
                         ticks=2500,**summarize(values[name]));rows.append(row)
                print(json.dumps({k:row[k] for k in ('repeat','method','initial_speed_mps','turn_side','wall_p95','cpu_p95','calls_p50','calls_p95','calls_mean','violations','infeasible','unconverged','fresh_jacobians')}),flush=True)
    result=dict(scope='Local engineering development only; six original selected-headroom step/turn/stop inputs, no retained test tasks or soar timing',
        method='Cross-tick approximate Jacobian warm start; every candidate is fully shadow-predicted; contact/residual failure refreshes the Jacobian',
        caveat='Controller cache history is part of the input; reset clears all caches. Matched replay needs identical full state and prior call/skip/applied-command history. No hard real-time or hardware safety guarantee.',
        mode=args.mode,reference_speed_reserve_mps=.05,acceleration_reserve_mps2=.005,
        residual_tolerance_mps=1e-7,model_manifest=robot.manifest,mujoco_version=mujoco.__version__,
        frozen_actuator_sha256=hashlib.sha256((ROOT/'experiments/scout_actuation/actuator.py').read_bytes()).hexdigest(),
        prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')

if __name__=='__main__':main()
