"""Exact independent four-motor execution checks, outside measured timing."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.scout_actuation import run
from experiments.scout_actuation.plant import Probe,Reference
from scripts.scout_actuation_execution import AuditedProbe


MODEL=Path('build/reviewer-live-deps/scout/plant/model.xml')
CASE=dict(case_id='synthetic',split='development',stratum='synthetic',distance='near',
          side='left',speed_mps=.2,pose=[-.5,.2,.1],wheel_speeds_mps=[.2,.2])
JOB=dict(case_id='synthetic',method='fixed',horizon=12,budget_ms=100,
         order='primary',interface='feedback',phase='immediate')


def request(controller,template,guidance,observation):
    x=guidance(observation)
    return dict(requested_x0=x.tolist(),guidance_phase=guidance.phase,
                queue=[[.3,-.1],[.1,-.15],[0.,0.]],T=3,J=1.,wall_ns=0,cpu_ns=0)


@unittest.skipUnless(MODEL.exists(),'prepare pinned Scout model first')
class ExecutionAuditTests(unittest.TestCase):
    def test_all_feedback_calls_match_without_changing_original_row(self):
        with patch.object(run,'request',side_effect=request):
            row=run.episode(Probe(MODEL),None,None,CASE,JOB,releases=2)
        audited=AuditedProbe(MODEL)
        replay=run.episode(audited,None,None,CASE,JOB,replay_row=row,releases=2)
        self.assertEqual(row,replay)
        result=audited.execution_audit_result()
        self.assertTrue(result['passed'])
        for key in ('eligible_control_calls','audited_control_calls','independent_next_step_checks'):
            self.assertEqual(result[key],200)
        self.assertEqual(result['live_state_checks'],400)
        self.assertEqual(result['maximum_independent_next_step_error_mps'],0.)
        self.assertEqual(result['errors'],[])
        audited.reset(CASE)
        self.assertEqual(audited.execution_audit_result()['audited_control_calls'],0)

    def test_step_and_skipped_calls_do_not_invent_feedback_audits(self):
        audited=AuditedProbe(MODEL);audited.reset(CASE)
        reference=Reference.initial(CASE)
        audited.control(reference,'step',recorded_ns=(1,1))
        audited.control(reference,'feedback',recorded_ns=(0,0),skip=True)
        result=audited.execution_audit_result()
        self.assertEqual(result['audited_control_calls'],0)
        self.assertEqual(result['eligible_control_calls'],0)
        self.assertEqual(result['skipped_control_ticks'],1)
        self.assertEqual(result['step_calls'],1)

    def test_mismatching_independent_command_is_rejected(self):
        audited=AuditedProbe(MODEL);audited.reset(CASE)
        actual=audited._independent.command
        def wrong(*args,**kwargs):
            result=actual(*args,**kwargs)
            return replace(result,motor_targets_mps=result.motor_targets_mps+1e-12)
        with patch.object(audited._independent,'command',side_effect=wrong):
            with self.assertRaisesRegex(ValueError,'independent_command_result'):
                audited.control(Reference.initial(CASE),'feedback',recorded_ns=(1,1))
        self.assertFalse(audited.execution_audit_result()['passed'])

    def test_live_derived_state_mutation_is_rejected(self):
        audited=AuditedProbe(MODEL);audited.reset(CASE)
        actual=audited.governor.command
        def wrong(*args,**kwargs):
            result=actual(*args,**kwargs)
            audited.robot.data.qacc[0]+=1e-12
            return result
        with patch.object(audited.governor,'command',side_effect=wrong):
            with self.assertRaisesRegex(ValueError,'live_state_changed'):
                audited.control(Reference.initial(CASE),'feedback',recorded_ns=(1,1))

    def test_external_forces_warmstarts_and_controls_are_included_in_clone(self):
        audited=AuditedProbe(MODEL);audited.reset(CASE)
        audited.robot.data.qfrc_applied[0]=.01
        audited.robot.data.xfrc_applied[audited.robot.base,0]=.03
        audited.robot.data.qacc_warmstart[:]=np.linspace(-.01,.01,len(audited.robot.data.qacc_warmstart))
        audited.control(Reference.initial(CASE),'feedback',recorded_ns=(1,1))
        self.assertTrue(audited.execution_audit_result()['passed'])
        self.assertEqual(audited.execution_audit_result()['audited_control_calls'],1)


if __name__=='__main__':
    unittest.main()
