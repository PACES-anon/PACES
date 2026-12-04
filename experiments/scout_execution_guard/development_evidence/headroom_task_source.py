"""Original 24-development-start engineering comparison, never formal timing."""
import sys,json,hashlib,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from experiments.scout_execution_guard.plant import Probe
from experiments.scout_execution_guard.actuator import GuardedWheelGovernor
from experiments.scout_actuation.run import episode
from experiments.scout_fixed_mpc import design
from experiments.scout_fixed_mpc.backend import Controller,make_template

class EngineeringProbe(Probe):
 def __init__(self,model,policy,profile):
  super().__init__(model);self.policy=policy;self.profile=profile
  self.governor=GuardedWheelGovernor(self.robot,hold_steps=1,reference_speed_reserve=None if policy=='analytic' else .05)
 def reset(self,case):
  super().reset(case);self.forced_skip=False;self.measured_work=[];self.measured_cpu=[];self.measured_wall=[];self.forced_misses=0
 def control(self,reference,interface,*,recorded_ns=None,skip=False):
  if self.forced_skip:
   self.forced_skip=False
   return super().control(reference,interface,recorded_ns=None,skip=True)
  cmd,elapsed,result=super().control(reference,interface,recorded_ns=None,skip=False)
  self.measured_work.append(result.prediction_steps);self.measured_cpu.append(result.cpu_seconds*1000);self.measured_wall.append(result.wall_seconds*1000)
  if self.profile=='fixed_2p1ms' and self.tick%100==49:
   self.forced_skip=True;self.forced_misses+=1;self.control_overruns+=1
   return self.robot.data.ctrl[self.robot._drives].copy()*self.robot.radius,2_100_000,None
  return cmd,elapsed,result

def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 frozen=design.load_design('experiments/scout_fixed_mpc/inputs.json');cases=design.cases(frozen,'development');template=make_template();controller=Controller(template,'fixed',12)
 rows=[];model='build/reviewer-live-deps/scout/plant'
 for profile in ('immediate','fixed_2p1ms'):
  probes={policy:EngineeringProbe(model,policy,profile) for policy in ('fixed_005','analytic')}
  for i,case in enumerate(cases):
   policies=('fixed_005','analytic') if i%2==0 else ('analytic','fixed_005')
   for policy in policies:
    probe=probes[policy]
    job=dict(case_id=case['case_id'],method='fixed',horizon=12,budget_ms=0,order='primary',interface='feedback',phase='development')
    row=episode(probe,controller,template,case,job)
    value={k:row[k] for k in ('case_id','success','ending','execution_cost','restricted_settle_s','violation_ticks','max_individual_wheel_speed_excess','max_individual_wheel_acceleration_excess','inverse_infeasible','inverse_unconverged','guard_counts','physics_trace_sha256','applied_trace_sha256','final_qpos','final_qvel')}
    value.update(policy=policy,profile=profile,reference_speed_reserve=probe.governor.reference_speed_reserve,forced_misses=probe.forced_misses,skipped=probe.control_skipped,control_calls=len(probe.measured_work),cpu_p95_ms=float(np.percentile(probe.measured_cpu,95)),cpu_max_ms=float(max(probe.measured_cpu)),wall_p95_ms=float(np.percentile(probe.measured_wall,95)),mean_shadow_steps=float(np.mean(probe.measured_work)),max_shadow_steps=max(probe.measured_work))
    rows.append(value);print(json.dumps({k:value[k] for k in ('case_id','policy','profile','success','restricted_settle_s','execution_cost','violation_ticks','guard_counts','cpu_p95_ms')}),flush=True)
 result=dict(scope='Original 24 development starts only; retained test starts are not used for configuration; Fixed N12 unchanged; imposed zero high-level planning delay',profile='fixed_2p1ms injects a discarded control result at every tick49 mod100 and skips tick50, implementing the existing scheduler 2.1ms-control-overrun pattern; other calls apply immediately. These are mechanism experiments, not measured deadline performance.',selection_candidates=['fixed_005','analytic full actuator-force headroom'],rows=rows,source_sha256=hashlib.sha256(Path('experiments/scout_execution_guard/actuator.py').read_bytes()).hexdigest())
 with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
if __name__=='__main__':main()
