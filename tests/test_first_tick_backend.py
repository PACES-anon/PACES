"""Exact dispatch, complete output/fallback equivalence and array ownership."""
import ctypes as ct
import json
import os
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.fixed_nmpc import backend as physical
from experiments.fixed_nmpc.run import safe_json
from experiments.first_tick.backend import Refiner
from experiments.first_tick.native import BatchedIO, NativeIO, DP, IP, VP
from experiments.tail_latency.backend import PreparedIO
from tests.test_runtime_backend import instance as old_instance, numerical


class PublicApi:
    """Opaque-handle C callbacks exercise the actual compiled dispatch bridge."""
    def __init__(self,horizon=30):
        self.horizon=horizon
        self.calls=[]
        self.outputs={"u":np.linspace(-.1,.1,horizon*4),"x":np.tile(physical.GOAL,horizon+1)}
        self.residuals=np.array([1e-9,2e-9,3e-9,4e-9])
        self.iterations,self.time=4,.001
        all_type=ct.CFUNCTYPE(None,VP,VP,VP,ct.c_char_p,VP)
        constraint_type=ct.CFUNCTYPE(None,VP,VP,VP,VP,ct.c_int,ct.c_char_p,VP)
        stat_type=ct.CFUNCTYPE(None,VP,ct.c_char_p,VP)
        eval_type=ct.CFUNCTYPE(None,VP,VP,VP)
        self.ocp_nlp_set_all=all_type(self.set_all)
        self.ocp_nlp_get_all=all_type(self.get_all)
        self.ocp_nlp_constraints_model_set=constraint_type(self.constraint)
        self.ocp_nlp_eval_residuals=eval_type(self.evaluate)
        self.ocp_nlp_get=stat_type(self.stat)

    def ocp_nlp_dims_get_total_from_attr(self,config,dims,output,field):
        return (self.horizon+1)*12 if field==b"x" else self.horizon*4

    def ocp_nlp_constraint_dims_get_from_attr(self,config,dims,output,stage,field,shape):
        shape[0],shape[1]=12,0

    def set_all(self,solver,input_,output,field,address):
        size=(self.horizon+1)*12 if field==b"x" else self.horizon*4
        value=np.ctypeslib.as_array(ct.cast(address,DP),shape=(size,)).copy()
        self.calls.append(("set",field.decode(),value))

    def constraint(self,config,dims,input_,output,stage,field,address):
        value=np.ctypeslib.as_array(ct.cast(address,DP),shape=(12,)).copy()
        self.calls.append(("bound",stage,field.decode(),value))

    def get_all(self,solver,input_,output,field,address):
        name=field.decode();self.calls.append(("get",name))
        values=self.outputs[name]
        np.ctypeslib.as_array(ct.cast(address,DP),shape=values.shape)[:]=values

    def evaluate(self,solver,input_,output):
        self.calls.append(("residuals",True))

    def stat(self,solver,field,address):
        name=field.decode();self.calls.append(("stat",name))
        if name=="sqp_iter":
            ct.cast(address,IP)[0]=self.iterations
        else:
            value=self.time if name=="time_tot" else self.residuals[("res_stat","res_eq","res_ineq","res_comp").index(name)]
            ct.cast(address,DP)[0]=value


def solver(public):
    return SimpleNamespace(_AcadosOcpSolver__acados_lib=public,
        nlp_solver=VP(1),nlp_in=VP(2),nlp_out=VP(3),nlp_config=VP(4),nlp_dims=VP(5))


class BatchFixture:
    """Reference public call sequence, isolating request/fallback arithmetic."""
    def __init__(self,wrapped):self.wrapped=wrapped
    def __getattr__(self,name):return getattr(self.wrapped,name)
    def initialize(self,states,controls,observed):
        self.wrapped.set_flat("x",states.ravel())
        self.wrapped.set_flat("u",controls.ravel())
        self.wrapped.constraints_set(0,"lbx",observed)
        self.wrapped.constraints_set(0,"ubx",observed)
    def recover(self):
        u=self.wrapped.get_flat("u").reshape(30,4)
        x=self.wrapped.get_flat("x").reshape(31,12)
        residuals=np.asarray(self.wrapped.get_residuals(recompute=True))
        iterations=int(self.wrapped.get_stats("sqp_iter"))
        time=float(self.wrapped.get_stats("time_tot"))
        return u,x,residuals,iterations,time


def batch_instance(**kwargs):
    value=old_instance("arrays",**kwargs)
    value.__class__=Refiner
    value.io_mode="batched"
    value.solver=BatchFixture(value.solver)
    value.fallback.solver=BatchFixture(value.fallback.solver)
    return value


class NativeDispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory()
        cls.native=NativeIO(cls.temporary.name)

    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()

    def pair(self):
        left,right=PublicApi(),PublicApi()
        return left,right,PreparedIO(solver(left),30),BatchedIO(solver(right),30,self.native)

    def test_compiled_bridge_preserves_initialization_and_recovery_call_order_bitwise(self):
        left,right,old,new=self.pair()
        states=np.tile(physical.GOAL,(31,1));controls=np.zeros((30,4));observed=physical.GOAL.copy()
        old.set_flat("x",states.ravel());old.set_flat("u",controls.ravel())
        old.constraints_set(0,"lbx",observed);old.constraints_set(0,"ubx",observed)
        new.initialize(states,controls,observed)
        self.assertEqual(safe_json(left.calls),safe_json(right.calls))
        a=(old.get_flat("u").reshape(30,4),old.get_flat("x").reshape(31,12),
           old.get_residuals(recompute=True),old.get_stats("sqp_iter"),old.get_stats("time_tot"))
        b=new.recover()
        self.assertEqual(safe_json(left.calls),safe_json(right.calls))
        for av,bv in zip(a[:3],b[:3]):self.assertEqual(av.tobytes(),bv.tobytes())
        self.assertEqual(a[3:],b[3:])

    def test_invalid_input_retains_partial_write_and_error_order(self):
        left,right,old,new=self.pair()
        states=np.tile(physical.GOAL,(31,1));bad=np.zeros((29,4))
        old.set_flat("x",states.ravel())
        with self.assertRaisesRegex(ValueError,"input shape"):old.set_flat("u",bad.ravel())
        with self.assertRaisesRegex(ValueError,"input shape"):new.initialize(states,bad,physical.GOAL)
        self.assertEqual(safe_json(left.calls),safe_json(right.calls))

    def test_noncontiguous_or_different_dtype_uses_original_conversion(self):
        for dtype in (np.float64,np.float32):
            left,right,old,new=self.pair()
            states=np.tile(physical.GOAL,(31,1)).astype(dtype)[:,::-1]
            controls=np.zeros((30,4),dtype=dtype)[:,::-1];observed=physical.GOAL.astype(dtype)
            old.set_flat("x",states.ravel());old.set_flat("u",controls.ravel())
            old.constraints_set(0,"lbx",observed);old.constraints_set(0,"ubx",observed)
            new.initialize(states,controls,observed)
            self.assertEqual(safe_json(left.calls),safe_json(right.calls))

    def test_recovery_has_fresh_independent_snapshots_and_no_retained_array_history(self):
        _,public,_,new=self.pair()
        first=new.recover();saved=[v.copy() for v in first[:3]]
        public.outputs["u"][:]=.2;public.outputs["x"][:]=7.;public.residuals[:]=.3
        second=new.recover()
        for before,kept,current in zip(saved,first[:3],second[:3]):
            np.testing.assert_array_equal(before,kept)
            self.assertFalse(np.shares_memory(kept,current))
            self.assertTrue(kept.flags.owndata)
        references=[]
        for _ in range(64):
            values=new.recover()
            references.extend(weakref.ref(v) for v in values[:3])
        del values
        self.assertTrue(all(reference() is None for reference in references))
        self.assertEqual(sum(call==("residuals",True) for call in public.calls),66)


class RequestEquivalenceTests(unittest.TestCase):
    def pair(self,seed=True,elapsed=4,**kwargs):
        old,new=old_instance("arrays",**kwargs),batch_instance(**kwargs)
        u=np.linspace(-.04,.04,120).reshape(30,4) if seed else None
        a,b=[obj.request(physical.GOAL,elapsed_stages=elapsed,seed_u=u,reset_memory=True) for obj in (old,new)]
        self.assertEqual(numerical(safe_json(a)),numerical(safe_json(b)))
        self.assertEqual(safe_json(old.solver.calls),safe_json(new.solver.calls))
        self.assertEqual(safe_json(old.fallback.solver.calls),safe_json(new.fallback.solver.calls))
        if old.previous is None:self.assertIsNone(new.previous)
        else:np.testing.assert_array_equal(old.previous,new.previous)
        return old,new,a,b

    def test_complete_success_and_iteration_limit_are_unchanged(self):
        for status in (0,2):
            _,new,_,answer=self.pair(status=status)
            self.assertNotIn("error",answer)
            self.assertFalse(answer["refinement_fallback"])
            self.assertIn(("residuals",True),new.solver.calls)

    def test_full_failed_exact_iterate_and_original_seed_gn_fallback_match(self):
        for kwargs in ({"status":3},{"invalid":"nan"},{"invalid":"box"},{"status":3,"fallback_status":3}):
            with self.subTest(kwargs=kwargs):
                _,_,_,answer=self.pair(**kwargs)
                self.assertTrue(answer["refinement_fallback"])
                self.assertTrue(answer["failed_exact_memory_reset"])
                self.assertIn("raw_controls",answer["failed_refinement_attempt"])

    def test_causal_implicit_seed_and_invalid_elapsed_stage_are_unchanged(self):
        for elapsed in (0,4,80,-1):self.pair(seed=False,elapsed=elapsed)

    def test_batched_request_preserves_owned_outputs_after_future_requests(self):
        _,new,_,answer=self.pair()
        names=("raw_controls","raw_queue","queue","nominal_states")
        saved={name:answer[name].copy() for name in names}
        fresh=new.request(physical.GOAL,seed_u=np.zeros((30,4)),reset_memory=True)
        for name in names:
            np.testing.assert_array_equal(answer[name],saved[name])
            self.assertFalse(np.shares_memory(answer[name],fresh[name]))
        self.assertFalse(np.shares_memory(answer["queue"],answer["raw_queue"]))
        self.assertFalse(np.shares_memory(answer["raw_controls"],new.previous))

    def test_prepared_mode_delegates_to_frozen_request(self):
        old=old_instance("arrays");new=old_instance("arrays")
        new.__class__=Refiner;new.io_mode="prepared"
        a,b=[obj.request(physical.GOAL,seed_u=np.zeros((30,4)),reset_memory=True) for obj in (old,new)]
        self.assertEqual(numerical(safe_json(a)),numerical(safe_json(b)))

    def test_unknown_modes_are_rejected_before_constructing_solver(self):
        for kw in ({"io_mode":"unknown"},{"output_mode":"legacy","io_mode":"batched"},
                   {"output_mode":"borrowed"},{"pointer_mode":"unmanaged"}):
            with self.assertRaises(ValueError):Refiner(**kw)


@unittest.skipUnless(os.environ.get("PACES_TEST_ACADOS")=="1","Requires the pinned acados environment")
class AcadosIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.runtime_tail.native_backend import NativeFlight
        parent=Path(os.environ.get("PACES_TEST_GENERATED","build/first_tick_tests"))
        parent.mkdir(parents=True,exist_ok=True)
        cls.temporary=tempfile.TemporaryDirectory(prefix="batch-io-",dir=parent)
        cls.generated=Path(cls.temporary.name)
        cls.native=NativeFlight(cls.generated/"flight",pointer_mode="address",output_mode="arrays")
        root=Path(__file__).resolve().parents[1]
        inputs=json.loads((root/"experiments/execution_tail/inputs.json").read_text())
        cls.starts=[np.array(row["x0"],dtype=float) for row in inputs["starts"] if row["cohort"]=="development"]
        if len(cls.starts)!=8:raise ValueError("Use only the original eight development starts")
        config={"hessian":"EXACT","condensing_horizon":5,"regularization":"NO_REGULARIZE"}
        cls.engines={n:[Refiner(n,generated=cls.generated/"acados",native=cls.native,config=config,io_mode=mode)
                        for mode in ("prepared","batched")] for n in (30,40,60)}

    @classmethod
    def tearDownClass(cls):
        cls.engines.clear()
        cls.temporary.cleanup()

    def assert_complete(self,left,right):
        def untimed(value):
            if isinstance(value,dict):
                return {key:untimed(item) for key,item in value.items() if not key.endswith("_ns") and key!="solver_time_s"}
            if isinstance(value,list):return [untimed(item) for item in value]
            return value
        self.assertEqual(untimed(safe_json(left)),untimed(safe_json(right)))
        for key in ("raw_controls","raw_queue","queue","nominal_states"):
            if key in left:self.assertEqual(np.asarray(left[key]).tobytes(),np.asarray(right[key]).tobytes())

    def test_original_development_explicit_and_causal_initializations_are_bitwise_equal(self):
        for horizon,engines in self.engines.items():
            for index,state in enumerate(self.starts):
                with self.subTest(horizon=horizon,start=index):
                    for engine in engines:engine.reset()
                    first=[engine.request(state,seed_u=np.zeros((horizon,4)),reset_memory=True) for engine in engines]
                    self.assert_complete(*first)
                    kept={key:first[1][key].copy() for key in ("raw_controls","raw_queue","queue","nominal_states") if key in first[1]}
                    shifted=state.copy();shifted[0]+=.01
                    following=[engine.request(shifted,elapsed_stages=4) for engine in engines]
                    self.assert_complete(*following)
                    for key,value in kept.items():np.testing.assert_array_equal(first[1][key],value)

    def test_real_solve_with_forced_unusable_status_preserves_complete_gn_recovery(self):
        class ForcedStatus:
            def __init__(self,wrapped):self.wrapped=wrapped
            def __getattr__(self,name):return getattr(self.wrapped,name)
            def solve(self):self.wrapped.solve();return 3
        engines=self.engines[30]
        originals=[engine.solver for engine in engines]
        try:
            for engine in engines:
                engine.reset();engine.solver=ForcedStatus(engine.solver)
            results=[engine.request(self.starts[0],seed_u=np.zeros((30,4)),reset_memory=True) for engine in engines]
            self.assert_complete(*results)
            self.assertTrue(results[1]["refinement_fallback"])
            self.assertTrue(results[1]["failed_exact_memory_reset"])
            self.assertIn("raw_controls",results[1]["failed_refinement_attempt"])
        finally:
            for engine,original in zip(engines,originals):engine.solver=original


if __name__=="__main__":unittest.main()
