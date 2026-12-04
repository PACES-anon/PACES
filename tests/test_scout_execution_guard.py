"""Actual sampled admission plus explicitly labelled failure-injection tests."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from experiments.scout_execution_guard.actuator import GuardedWheelGovernor,actuator_reference_reserve
from experiments.scout_mujoco.plant import Plant
from scripts.scout_actuation_execution import state_snapshot,changed_state


MODEL=Path('build/reviewer-live-deps/scout/plant/model.xml')


class InjectedUnsafeProposal(GuardedWheelGovernor):
    """Synthetic inverse failure only; the input plant is the ordinary reset."""
    include_safe_candidate=False
    def _nominal(self,robot,current,desired,predict):
        if self.include_safe_candidate:predict(current.copy())
        command=np.full(4,.7)
        return command,predict(command),None,1,dict(fresh_jacobians=0,line_backtracks=0,
                                                   stop_reason='injected_unsafe_proposal')


@unittest.skipUnless(MODEL.exists(),'prepare pinned Scout model first')
class GuardTests(unittest.TestCase):
    def setUp(self):
        self.robot=Plant(MODEL)

    def actual_step(self,g,result):
        before=self.robot.data.qvel[self.robot._wheels].copy()*self.robot.radius
        self.robot.data.ctrl[self.robot._drives]=result.motor_targets_mps/self.robot.radius
        mujoco.mj_step(self.robot.model,self.robot.data);mujoco.mj_forward(self.robot.model,self.robot.data)
        after=self.robot.data.qvel[self.robot._wheels]*self.robot.radius
        np.testing.assert_array_equal(after,result.predicted_wheel_speeds_mps)
        self.assertTrue(g.raw_bounds(before,after,result.motor_targets_mps,self.robot.dt)[0])

    def test_unsafe_injected_proposal_is_rejected_and_restored(self):
        g=InjectedUnsafeProposal(self.robot)
        result=g.command(self.robot,[.5,.5])
        d=g.last_diagnostics
        self.assertFalse(d['proposal_feasible']);self.assertFalse(d['proposal_converged'])
        self.assertTrue(d['guard_rejected']);self.assertTrue(d['restoration_succeeded'])
        self.assertTrue(d['final_accepted']);self.assertTrue(result.feasible)
        self.assertFalse(result.converged)
        self.assertEqual(d['fallback_kind'],'restoration_seed')
        self.assertIsNone(g.cache_state()['jacobian'])
        self.assertLessEqual(result.prediction_steps,g.work_bound()['shadow_steps'])
        self.actual_step(g,result)

    def test_safe_candidate_pool_can_restore_without_another_inverse(self):
        g=InjectedUnsafeProposal(self.robot);g.include_safe_candidate=True
        result=g.command(self.robot,[.5,.5])
        self.assertEqual(g.last_diagnostics['fallback_kind'],'candidate_pool')
        self.assertEqual(g.last_diagnostics['restoration_iterations'],0)
        self.assertTrue(g.last_diagnostics['final_accepted'])
        self.actual_step(g,result)

    def test_bounded_restoration_handles_injected_contact_load(self):
        # Engineering failure injection: a known external wheel load makes
        # both zero-speed seeds fail, exercising the actual restoration solve.
        self.robot.data.qfrc_applied[self.robot._wheels[0]]=5.
        mujoco.mj_forward(self.robot.model,self.robot.data)
        g=InjectedUnsafeProposal(self.robot)
        result=g.command(self.robot,[.5,.5])
        self.assertEqual(g.last_diagnostics['fallback_kind'],'restoration')
        self.assertGreater(g.last_diagnostics['restoration_iterations'],0)
        self.assertLessEqual(g.last_diagnostics['restoration_iterations'],6)
        self.assertTrue(g.last_diagnostics['restoration_succeeded'])
        self.assertFalse(result.converged)
        self.actual_step(g,result)

    def test_exhaustion_is_explicit_and_preserves_applied_command(self):
        # Inject an unavailable admission predicate to exercise the failure
        # handling branch without claiming the ordinary reset is infeasible.
        g=InjectedUnsafeProposal(self.robot)
        applied=self.robot.data.ctrl[self.robot._drives].copy()*self.robot.radius
        original=g.raw_bounds
        def unavailable(*args):
            _,excess=original(*args)
            return False,excess
        with patch.object(g,'raw_bounds',side_effect=unavailable):
            result=g.command(self.robot,[.5,.5])
        d=g.last_diagnostics
        self.assertTrue(d['guard_exhausted']);self.assertFalse(d['final_accepted'])
        self.assertFalse(d['restoration_succeeded']);self.assertFalse(result.feasible)
        self.assertEqual(d['fallback_kind'],'uncertified_hold')
        np.testing.assert_array_equal(result.motor_targets_mps,applied)
        self.assertIsNone(g.cache_state()['jacobian'])

    def test_raw_gate_rejects_positive_roundoff_and_command_excess(self):
        g=GuardedWheelGovernor(self.robot)
        current=np.full(4,.1);after=current+.002
        acceleration=float(np.max(abs(after-current)))/.002
        self.assertGreater(acceleration,1.)
        valid,excess=g.raw_bounds(current,after,np.zeros(4),.002)
        self.assertFalse(valid);self.assertGreater(excess['motor_acceleration_excess'],0.)
        self.assertFalse(g.raw_bounds(np.zeros(4),np.zeros(4),np.full(4,.75+1e-12),.002)[0])

    def test_full_state_cache_and_guard_diagnostics_clone_exactly(self):
        g=GuardedWheelGovernor(self.robot,hold_steps=1)
        for _ in range(10):self.actual_step(g,g.command(self.robot,[.5,.3]))
        cloned=copy.copy(self.robot);cloned.data=mujoco.MjData(self.robot.model)
        mujoco.mj_copyData(cloned.data,cloned.model,self.robot.data)
        other=g.clone_for(cloned)
        before=state_snapshot(self.robot.model,self.robot.data)
        result=g.command(self.robot,[.2,.4]);again=other.command(cloned,[.2,.4])
        for key in ('motor_targets_mps','predicted_wheel_speeds_mps','desired_wheel_speeds_mps'):
            np.testing.assert_array_equal(getattr(result,key),getattr(again,key))
        self.assertEqual(g.last_diagnostics,other.last_diagnostics)
        self.assertEqual(changed_state(before,state_snapshot(self.robot.model,self.robot.data)),[])
        g.reset(self.robot)
        self.assertEqual(g.cache_state(),dict(jacobian=None,previous_wheels=None))

    def test_admitted_three_step_command_replays_all_three_intervals(self):
        g=GuardedWheelGovernor(self.robot,hold_steps=3)
        result=g.command(self.robot,[.3,.1])
        self.assertTrue(g.last_diagnostics['final_accepted'])
        self.assertEqual(g.last_diagnostics['hold_checked_steps'],3)
        for _ in range(3):
            before=self.robot.data.qvel[self.robot._wheels].copy()*self.robot.radius
            self.robot.data.ctrl[self.robot._drives]=result.motor_targets_mps/self.robot.radius
            mujoco.mj_step(self.robot.model,self.robot.data);mujoco.mj_forward(self.robot.model,self.robot.data)
            after=self.robot.data.qvel[self.robot._wheels]*self.robot.radius
            self.assertTrue(g.raw_bounds(before,after,result.motor_targets_mps,self.robot.dt)[0])

    def test_analytic_headroom_matches_model_force_authority(self):
        reserve=actuator_reference_reserve(self.robot)
        self.assertEqual(reserve,self.robot.radius)
        g=GuardedWheelGovernor(self.robot,reference_speed_reserve=None)
        self.assertEqual(g.reference_reserve_policy,'actuator_full_force_headroom')
        self.assertEqual(g.reference_speed_reserve,reserve)
        data=mujoco.MjData(self.robot.model)
        for direction in (-1,1):
            mujoco.mj_copyData(data,self.robot.model,self.robot.data)
            data.qvel[self.robot._wheels]=direction*(.75-reserve)/self.robot.radius
            data.ctrl[self.robot._drives]=direction*.75/self.robot.radius
            mujoco.mj_forward(self.robot.model,data)
            np.testing.assert_allclose(data.actuator_force[self.robot._drives],direction*20.,atol=1e-12,rtol=0.)


if __name__=='__main__':unittest.main()
