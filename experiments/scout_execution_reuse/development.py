"""Six pre-existing headroom-development inputs; no retained task starts.

Compare the preserved warm/secant prototype to the fresh-J-stagnation variant,
including exact motor/physical traces, final state and actual work counts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from experiments.scout_mujoco.plant import Plant
from .actuator import ReusedJacobianGovernor
from .development_evidence.prototype import WarmFeedback, reset, target, stats, record, summarize


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--repeat',type=int,default=2)
    args = parser.parse_args()
    robot = Plant(ROOT/'build/reviewer-live-deps/scout/plant')
    rows = []
    for repeat in range(args.repeat):
        for case,(speed,side) in enumerate(( (s,d) for s in (0.,.2,.4) for d in (-1,1))):
            methods = ('prototype','reuse') if (repeat+case)%2==0 else ('reuse','prototype')
            for method in methods:
                reset(robot,speed)
                governor = WarmFeedback(robot) if method=='prototype' else ReusedJacobianGovernor(robot)
                values = stats()
                stopped = dict(stagnation=0,iteration_limit=0,residual=0)
                for tick in range(2500):
                    before = robot.data.qvel[robot._wheels].copy()*robot.radius
                    result = governor.command(robot,target(tick,speed,side))
                    robot.data.ctrl[robot._drives] = result.motor_targets_mps/robot.radius
                    mujoco.mj_step(robot.model,robot.data)
                    mujoco.mj_forward(robot.model,robot.data)
                    after = robot.data.qvel[robot._wheels].copy()*robot.radius
                    record(values,result,before,after,robot.dt,tick,governor)
                    if method=='reuse':
                        stopped[governor.last_diagnostics['stop_reason']] += 1
                row = dict(repeat=repeat,method=method,initial_speed_mps=speed,turn_side=side,
                    ticks=2500,**summarize(values),stop_reasons=stopped,
                    final_qpos=robot.data.qpos.tolist(),final_qvel=robot.data.qvel.tolist())
                rows.append(row)
                print(json.dumps({k:row[k] for k in ('repeat','method','initial_speed_mps','turn_side',
                    'cpu_p95','calls_mean','calls_p100','violations','infeasible','unconverged','stop_reasons')}),flush=True)
    identity = []
    for repeat in range(args.repeat):
        for speed in (0.,.2,.4):
            for side in (-1,1):
                pair = {r['method']:r for r in rows if r['repeat']==repeat
                        and r['initial_speed_mps']==speed and r['turn_side']==side}
                identity.append(dict(repeat=repeat,initial_speed_mps=speed,turn_side=side,
                    exact_physical_trace_equal=pair['prototype']['physical_trace_sha256']==pair['reuse']['physical_trace_sha256'],
                    maximum_final_qpos_error=float(np.max(abs(np.array(pair['prototype']['final_qpos'])-pair['reuse']['final_qpos']))),
                    maximum_final_qvel_error=float(np.max(abs(np.array(pair['prototype']['final_qvel'])-pair['reuse']['final_qvel'])))))
    passed = (all(not r['violations'] and not r['infeasible'] for r in rows)
              and all(r['exact_physical_trace_equal'] and not r['maximum_final_qpos_error']
                      and not r['maximum_final_qvel_error'] for r in identity))
    evidence = dict(scope='Local six pre-existing selected-headroom step/turn/stop development cases; not task performance or exclusive-host timing',
        passed=passed,reference_speed_reserve_mps=.05,acceleration_reserve_mps2=.005,residual_tolerance_mps=1e-7,
        rows=rows,identity=identity,model_manifest=robot.manifest,mujoco_version=mujoco.__version__,
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 (Path(__file__),Path(__file__).with_name('actuator.py'),
                  Path(__file__).parent/'development_evidence/prototype.py')})
    with args.out.open('x') as stream:
        json.dump(evidence,stream,indent=2);stream.write('\n')
    if not passed:raise SystemExit('Development physical/identity checks failed; evidence retained')


if __name__=='__main__':
    main()
