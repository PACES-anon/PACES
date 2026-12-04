"""Same-state/history, physical bounds and explicit-stagnation checks."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from experiments.scout_actuation import run
from experiments.scout_actuation.plant import Reference
from experiments.scout_execution_reuse.actuator import ReusedJacobianGovernor
from experiments.scout_execution_reuse.plant import Probe
from experiments.scout_execution_reuse.execution_audit import AuditedWarmProbe
from experiments.scout_execution_reuse.development_evidence.prototype import WarmFeedback,reset,target
from experiments.scout_mujoco.plant import Plant
from scripts.scout_actuation_execution import state_snapshot,changed_state


MODEL=Path('build/reviewer-live-deps/scout/plant/model.xml')
CASE=dict(case_id='synthetic',split='development',stratum='synthetic',distance='near',
          side='left',speed_mps=.2,pose=[-.5,.2,.1],wheel_speeds_mps=[.2,.2])
JOB=dict(case_id='synthetic',method='fixed',horizon=12,budget_ms=100,
         order='primary',interface='feedback',phase='immediate')


def request(controller,template,guidance,observation):
    x=guidance(observation)
    return dict(requested_x0=x.tolist(),guidance_phase=guidance.phase,
                queue=[[.3,-.1],[.1,-.15],[0.,0.]],T=3,J=1.,wall_ns=0,cpu_ns=0)


@unittest.skipUnless(MODEL.exists(),'prepare the pinned Scout model first')
class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.robot=Plant(MODEL)
        self.governor=ReusedJacobianGovernor(self.robot)

    def advance(self,result):
        r=self.robot
        before=r.data.qvel[r._wheels].copy()*r.radius
        r.data.ctrl[r._drives]=result.motor_targets_mps/r.radius
        mujoco.mj_step(r.model,r.data);mujoco.mj_forward(r.model,r.data)
        after=r.data.qvel[r._wheels]*r.radius
        np.testing.assert_array_equal(after,result.predicted_wheel_speeds_mps)
        self.assertLessEqual(np.max(abs(after-before))/r.dt,1.)
        self.assertLessEqual(np.max(abs(after)),.75)
        self.assertLessEqual(np.max(abs(result.motor_targets_mps)),.75)
        self.assertLessEqual(result.prediction_steps,self.governor.work_bound()['shadow_steps'])

    def test_reset_clears_all_cache_and_cache_copies_do_not_alias(self):
        self.governor.command(self.robot,[.5,.3])
        cache=self.governor.cache_state()
        self.assertIsNotNone(cache['jacobian'])
        cache['jacobian'][:]=0.
        self.assertFalse(np.array_equal(cache['jacobian'],self.governor.cache_state()['jacobian']))
        self.governor.reset(self.robot)
        self.assertEqual(self.governor.cache_state(),dict(jacobian=None,previous_wheels=None))
        self.assertEqual(self.governor.last_diagnostics,{})

    def test_invalid_cache_is_rejected(self):
        for bad in ({},dict(jacobian=np.zeros((3,3)),previous_wheels=None),
                    dict(jacobian=np.full((4,4),np.nan),previous_wheels=None)):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.governor.restore_cache_state(bad)

    def test_same_full_state_and_cache_reproduce_every_result(self):
        for _ in range(20):self.advance(self.governor.command(self.robot,[.6,.3]))
        cloned=copy.copy(self.robot);cloned.data=mujoco.MjData(self.robot.model)
        mujoco.mj_copyData(cloned.data,cloned.model,self.robot.data)
        other=self.governor.clone_for(cloned)
        before=state_snapshot(self.robot.model,self.robot.data)
        result=self.governor.command(self.robot,[-.2,.6])
        repeated=other.command(cloned,[-.2,.6])
        for key in ('motor_targets_mps','predicted_wheel_speeds_mps','desired_wheel_speeds_mps'):
            np.testing.assert_array_equal(getattr(result,key),getattr(repeated,key))
        for key in ('prediction_steps','iterations','converged','feasible',
                    'predicted_speed_excess_mps','predicted_acceleration_excess_mps2'):
            self.assertEqual(getattr(result,key),getattr(repeated,key))
        self.assertEqual(changed_state(before,state_snapshot(self.robot.model,self.robot.data)),[])

    def test_bad_warm_derivative_triggers_fresh_same_state_rebuild(self):
        # An opposite-sign cached derivative proposes ascent. All trial
        # predictions remain exact; the failed warm search must rebuild.
        self.governor.restore_cache_state(dict(jacobian=-np.eye(4),previous_wheels=np.zeros(4)))
        result=self.governor.command(self.robot,[.6,.3])
        self.assertGreaterEqual(self.governor.last_diagnostics['fresh_jacobians'],1)
        self.assertGreaterEqual(self.governor.last_diagnostics['line_backtracks'],5)
        self.assertTrue(result.converged)
        self.assertTrue(result.feasible)
        self.advance(result)

    def test_stagnation_keeps_identical_command_and_explicit_failure(self):
        reset(self.robot,.2)
        old=WarmFeedback(self.robot)
        for tick in range(1040):
            if tick==1039:
                self.governor.restore_cache_state(dict(jacobian=old._jacobian,
                                                       previous_wheels=old._previous_wheels))
            result=old.command(self.robot,target(tick,.2,1))
            if tick==1039:
                new=self.governor.command(self.robot,target(tick,.2,1))
                np.testing.assert_array_equal(new.motor_targets_mps,result.motor_targets_mps)
                np.testing.assert_array_equal(new.predicted_wheel_speeds_mps,result.predicted_wheel_speeds_mps)
                self.assertEqual(new.prediction_steps,23)
                self.assertEqual(result.prediction_steps,77)
                self.assertFalse(new.converged)
                self.assertTrue(new.feasible)
                self.assertEqual(self.governor.last_diagnostics['stop_reason'],'stagnation')
                self.assertIsNone(self.governor.cache_state()['jacobian'])
                self.advance(new)
                break
            self.advance(result)

    def test_full_row_and_cache_audit_replay_exactly(self):
        with patch.object(run,'request',side_effect=request):
            row=run.episode(Probe(MODEL),None,None,CASE,JOB,releases=2)
        audited=AuditedWarmProbe(MODEL)
        replay=run.episode(audited,None,None,CASE,JOB,replay_row=row,releases=2)
        self.assertEqual(row,replay)
        evidence=audited.execution_audit_result()
        self.assertTrue(evidence['passed'])
        self.assertEqual(evidence['cache_identity_checks'],200)
        self.assertEqual(evidence['audited_control_calls'],200)
        self.assertEqual(evidence['live_state_checks'],400)
        # A skipped invocation must not advance the cache.
        old=audited.governor.cache_state()
        audited.control(Reference.initial(CASE),'feedback',recorded_ns=(0,0),skip=True)
        new=audited.governor.cache_state()
        for key in old:np.testing.assert_array_equal(old[key],new[key])


if __name__=='__main__':unittest.main()
