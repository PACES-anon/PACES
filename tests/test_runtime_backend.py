"""Array recovery preserves numerical semantics and output ownership."""
from types import SimpleNamespace
import copy
import unittest
from unittest.mock import patch

import numpy as np

from experiments.fixed_nmpc import backend as physical
from experiments.fixed_nmpc.run import safe_json
from experiments.nonlinear_screen.backend import FastNmpc
from experiments.runtime_tail.backend import Refiner


class Solver:
    def __init__(self, horizon=30, status=0, invalid=None):
        self.calls=[]
        self.status=status
        self.data={'u':np.linspace(-.1,.1,horizon*4),
                   'x':np.tile(physical.GOAL,horizon+1)}
        if invalid=='nan': self.data['u'][3]=np.nan
        if invalid=='box': self.data['u'][3]=physical.MID+.01
    def reset(self,**kwargs): self.calls.append(('reset',kwargs))
    def set_flat(self,field,value): self.calls.append(('set',field,np.array(value,copy=True)))
    def constraints_set(self,stage,field,value): self.calls.append(('bound',stage,field,np.array(value,copy=True)))
    def solve(self): self.calls.append(('solve',));return self.status
    def get_flat(self,field): self.calls.append(('get',field));return self.data[field].copy()
    def get_residuals(self,recompute=False):
        self.calls.append(('residuals',recompute));return np.array([1e-9,2e-9,3e-9,4e-9])
    def get_stats(self,field):
        self.calls.append(('stats',field));return 4 if field=='sqp_iter' else .001


def instance(output_mode, status=0, invalid=None, fallback_status=0):
    obj=Refiner.__new__(Refiner)
    obj.horizon=30;obj.scheme='SQP';obj.case=physical.case_for(30)
    obj.previous=np.full((30,4),.03)
    obj.solver=Solver(status=status,invalid=invalid)
    obj.native=SimpleNamespace(rollout=lambda state,controls:np.tile(state,(len(controls)+1,1)))
    obj.config={'hessian':'EXACT'};obj.output_mode=output_mode
    fallback=FastNmpc.__new__(FastNmpc)
    fallback.horizon=30;fallback.scheme='SQP';fallback.case=obj.case
    fallback.previous=None;fallback.solver=Solver(status=fallback_status)
    fallback.native=obj.native
    obj.fallback=fallback
    return obj


def numerical(value):
    if isinstance(value,dict):
        return {k:numerical(v) for k,v in value.items() if not k.endswith('_ns')}
    if isinstance(value,(list,tuple)):
        return [numerical(v) for v in value]
    return value


class ArrayRecoveryTests(unittest.TestCase):
    def pair(self,**kwargs):
        old,new=instance('legacy',**kwargs),instance('arrays',**kwargs)
        seed=np.linspace(-.04,.04,120).reshape(30,4)
        answers=[o.request(physical.GOAL,elapsed_stages=4,seed_u=seed,reset_memory=True) for o in (old,new)]
        self.assertEqual(numerical(safe_json(answers[0])),numerical(safe_json(answers[1])))
        self.assertEqual(safe_json(old.solver.calls),safe_json(new.solver.calls))
        self.assertEqual(safe_json(old.fallback.solver.calls),safe_json(new.fallback.solver.calls))
        if old.previous is None:self.assertIsNone(new.previous)
        else:np.testing.assert_array_equal(old.previous,new.previous)
        return old,new,answers

    def test_success_preserves_every_numerical_field_call_and_fresh_residual_check(self):
        old,new,answers=self.pair()
        self.assertNotIn('error',answers[1])
        self.assertIn(('residuals',True),new.solver.calls)
        self.assertFalse(answers[1]['refinement_fallback'])
        self.assertEqual(answers[1]['iterations'],4)
        for field in ('raw_controls','raw_queue','queue','nominal_states'):
            self.assertIsInstance(answers[0][field],list)
            self.assertIsInstance(answers[1][field],np.ndarray)

    def test_returned_arrays_remain_owned_snapshots_across_requests_and_caller_mutation(self):
        _,new,answers=self.pair(); result=answers[1]
        saved={key:result[key].copy() for key in ('raw_controls','raw_queue','queue','nominal_states')}
        self.assertFalse(np.shares_memory(result['raw_queue'],result['queue']))
        self.assertFalse(np.shares_memory(result['raw_controls'],new.previous))
        new.solver.data['u'][:]=.2;new.solver.data['x'][:]=0.
        fresh=new.request(physical.GOAL,seed_u=np.zeros((30,4)),reset_memory=True)
        for key,value in saved.items():
            np.testing.assert_array_equal(result[key],value)
            self.assertFalse(np.shares_memory(result[key],fresh[key]))
        result['queue'][0,0]=123.
        self.assertEqual(result['raw_queue'][0,0],saved['raw_queue'][0,0])
        self.assertNotEqual(new.previous[0,0],123.)

    def test_status_two_stays_eligible_without_fallback(self):
        _,_,answers=self.pair(status=2)
        self.assertTrue(answers[1]['iteration_limit'])
        self.assertFalse(answers[1]['converged'])
        self.assertFalse(answers[1]['refinement_fallback'])
        self.assertNotIn('error',answers[1])

    def test_failed_exact_attempt_uses_original_seed_and_keeps_complete_failed_arrays(self):
        old,new,answers=self.pair(status=3)
        result=answers[1]
        self.assertTrue(result['refinement_fallback'])
        self.assertEqual(result['qps'],8)
        self.assertTrue(result['failed_exact_memory_reset'])
        self.assertIsInstance(result['failed_refinement_attempt']['raw_controls'],np.ndarray)
        exact_seed=next(call[2] for call in new.solver.calls if call[:2]==('set','u'))
        fallback_seed=next(call[2] for call in new.fallback.solver.calls if call[:2]==('set','u'))
        np.testing.assert_array_equal(exact_seed,fallback_seed)
        self.assertEqual([a['backend'] for a in result['refinement_attempts']],['EXACT','GAUSS_NEWTON'])

    def test_nonfinite_and_box_failed_iterates_survive_fallback(self):
        for invalid in ('nan','box'):
            with self.subTest(invalid=invalid):
                _,_,answers=self.pair(invalid=invalid)
                self.assertTrue(answers[1]['refinement_fallback'])
                self.assertIn('raw_controls',answers[1]['failed_refinement_attempt'])
                if invalid=='nan':
                    self.assertEqual(answers[1]['failed_refinement_attempt']['raw_control_nonfinite_count'],1)

    def test_failed_fallback_keeps_failure_counts_and_clears_history(self):
        _,new,answers=self.pair(status=3,fallback_status=3)
        self.assertIn('error',answers[1]);self.assertIsNone(new.previous)
        self.assertEqual(answers[1]['qps'],8)
        self.assertTrue(answers[1]['refinement_work_complete'])

    def test_implicit_seed_retains_causal_history_and_rejections(self):
        for elapsed in (0,4,80,-1):
            left,right=instance('legacy'),instance('arrays')
            a=left.request(physical.GOAL,elapsed_stages=elapsed)
            b=right.request(physical.GOAL,elapsed_stages=elapsed)
            self.assertEqual(numerical(safe_json(a)),numerical(safe_json(b)))
            self.assertEqual(safe_json(left.solver.calls),safe_json(right.solver.calls))

    def test_unknown_modes_are_rejected_and_native_modes_are_passed_explicitly(self):
        for kw in ({'io_mode':'reference'},{'output_mode':'borrow_solver'},{'pointer_mode':'unmanaged'}):
            with self.assertRaises(ValueError):Refiner(**kw)
        def initialize(obj,**kwargs):obj.metadata={};obj.native=kwargs['native']
        with (patch('experiments.runtime_tail.native_backend.NativeFlight',return_value=object()) as native,
              patch('experiments.runtime_tail.backend.PreparedRefiner.__init__',autospec=True,side_effect=initialize)):
            obj=Refiner(generated='/tmp/unused',pointer_mode='legacy',output_mode='arrays')
            native.assert_called_once_with('/tmp/unused',pointer_mode='legacy',output_mode='arrays')
            self.assertEqual(obj.output_mode,'arrays')


if __name__=='__main__':unittest.main()
