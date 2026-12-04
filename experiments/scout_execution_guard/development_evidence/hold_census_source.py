"""Predeclared development-only actuator comparison; imposed misses, not timing evidence."""
import sys,json,hashlib,argparse
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import mujoco,numpy as np
from experiments.scout_execution_reuse.actuator import ReusedJacobianGovernor
from experiments.scout_execution_guard.actuator import GuardedWheelGovernor
from experiments.scout_execution_reuse.development_evidence.prototype import reset,target
from experiments.scout_mujoco.plant import Plant

def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 robot=Plant('build/reviewer-live-deps/scout/plant');rows=[]
 for profile in ('immediate','fixed_2p1ms'):
  for speed in (0.,.2,.4):
   for side in (-1,1):
    for method in ('reuse','guard1','guard3'):
     reset(robot,speed)
     g=ReusedJacobianGovernor(robot) if method=='reuse' else GuardedWheelGovernor(robot,hold_steps=int(method[-1]))
     count=Counter();wall=[];cpu=[];work=[];violation_max=0.;pred_error=0.;trace=hashlib.sha256();skip_next=False;first=None
     for tick in range(2500):
      before=robot.data.qvel[robot._wheels].copy()*robot.radius
      hold=skip_next;skip_next=False;r=None
      if hold:count['debt_skipped']+=1
      else:
       r=g.command(robot,target(tick,speed,side));wall.append(r.wall_seconds*1000);cpu.append(r.cpu_seconds*1000);work.append(r.prediction_steps)
       count['calls']+=1;count['inverse_infeasible']+=int(not r.feasible);count['inverse_unconverged']+=int(not r.converged)
       d=g.last_diagnostics
       for k in ('guard_rejected','restoration_attempted','restoration_succeeded','guard_exhausted'):
        count[k]+=int(d.get(k,False))
       count['guard_hold']+=int(not d.get('final_accepted',True))
       if profile=='fixed_2p1ms' and tick%100==49:
        hold=True;skip_next=True;count['injected_overrun']+=1
      command=robot.data.ctrl[robot._drives].copy()*robot.radius if hold else r.motor_targets_mps
      robot.data.ctrl[robot._drives]=command/robot.radius;mujoco.mj_step(robot.model,robot.data);mujoco.mj_forward(robot.model,robot.data)
      after=robot.data.qvel[robot._wheels].copy()*robot.radius
      acceleration=float(np.max(abs(after-before)))/robot.dt
      excess=max(0.,acceleration-1.,float(np.max(abs(after)))-.75,float(np.max(abs(command)))-.75)
      violation_max=max(violation_max,excess)
      if excess:
       count['violation_ticks']+=1;count['held_violation_ticks' if hold else 'updated_violation_ticks']+=1
       if first is None:first=dict(tick=tick,held=hold,acceleration=acceleration,diagnostics=g.last_diagnostics)
      if r is not None and not hold:pred_error=max(pred_error,float(np.max(abs(after-r.predicted_wheel_speeds_mps))))
      trace.update(np.r_[command,after].astype('<f8').tobytes())
     row=dict(profile=profile,speed=speed,side=side,method=method,counts=dict(count),maximum_physical_excess=violation_max,first_violation=first,maximum_applied_prediction_error=pred_error,wall_p95_ms=float(np.percentile(wall,95)),cpu_p95_ms=float(np.percentile(cpu,95)),cpu_max_ms=float(max(cpu)),mean_shadow_steps=float(np.mean(work)),p95_shadow_steps=float(np.percentile(work,95)),max_shadow_steps=int(max(work)),physical_trace_sha256=trace.hexdigest(),final_qpos=robot.data.qpos.tolist(),final_qvel=robot.data.qvel.tolist())
     rows.append(row);print(json.dumps({k:row[k] for k in ('profile','speed','side','method','counts','cpu_p95_ms','mean_shadow_steps','max_shadow_steps')}),flush=True)
 result=dict(scope='Original six pre-existing step/turn/stop development inputs only; no retained test inputs; fixed miss profile is engineering, not measured real-time performance',profile='2.1 ms forced control service at ticks 49 mod100: discard that computed command, then skip the following tick; unchanged previous command held for three total intervals including its original use',margins=dict(reference=.05,acceleration=.005),tolerance=1e-7,rows=rows,source_sha256=hashlib.sha256(Path('experiments/scout_execution_guard/actuator.py').read_bytes()).hexdigest())
 with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
if __name__=='__main__':main()
