"""Compiled identity, within-solve dual reuse and original-seed GN recovery.

Real solver tests require PACES_TEST_ACADOS=1 and the pinned runtime. Only the
eight original development starts are used. Tests do not measure performance;
the residual callback counter and input snapshots intentionally instrument I/O.
"""
from contextlib import contextmanager
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.fixed_nmpc import backend as physical
from experiments.fixed_nmpc.run import safe_json
from experiments.first_tick import backend as baseline
from experiments.refinement_latency.engineering.alloc_backend import Refiner as CompiledRefiner
from experiments.refinement_latency.engineering.dual_backend import (
    COLD_OPTIONS, EXACT_OPTIONS, Refiner as DualRefiner, warm_options)
from tests import test_first_tick_backend as fixtures

CONFIG = {"hessian":"EXACT", "condensing_horizon":5, "regularization":"NO_REGULARIZE"}
ARRAY_FIELDS = ("raw_controls", "raw_queue", "queue", "nominal_states")


def untimed(value):
    if isinstance(value, dict):
        return {key:untimed(item) for key,item in value.items()
                if not key.endswith("_ns") and key != "solver_time_s"}
    if isinstance(value, (tuple,list)):
        return [untimed(item) for item in value]
    return value


def arrays(value, prefix=""):
    result={}
    if isinstance(value,np.ndarray):
        result[prefix]=value
    elif isinstance(value,dict):
        for key,item in value.items():
            if key=="residuals" and isinstance(item,(tuple,list)) and None not in item:
                result[prefix+"/"+key]=np.asarray(item,dtype=np.float64)
            else:
                result.update(arrays(item,prefix+"/"+key))
    elif isinstance(value,(tuple,list)):
        for index,item in enumerate(value):
            result.update(arrays(item,prefix+"/"+str(index)))
    return result


class ResultAssertions:
    def assert_same(self, left, right):
        self.assertEqual(untimed(safe_json(left)),untimed(safe_json(right)))
        a,b=arrays(left),arrays(right)
        self.assertEqual(set(a),set(b))
        for key in a:
            self.assertEqual(a[key].shape,b[key].shape,key)
            self.assertEqual(a[key].dtype,b[key].dtype,key)
            self.assertEqual(a[key].tobytes(),b[key].tobytes(),key)

    def assert_acceptance(self, result):
        attempts=result["refinement_attempts"]
        self.assertTrue(result["refinement_work_complete"])
        self.assertEqual(result["qps"],sum(a["qps"] for a in attempts))
        self.assertEqual(result["iterations"],sum(a["iterations"] or 0 for a in attempts))
        self.assertEqual(bool(result["refinement_fallback"]),len(attempts)==2)
        for attempt in attempts:
            residuals=attempt["residuals"]
            converged=(attempt["status"]==0 and all(v is not None and np.isfinite(v) for v in residuals)
                       and max(residuals)<=physical.TOL)
            self.assertEqual(attempt["converged"],converged)
        if "error" not in result:
            self.assertIn(result["status"],(0,2))
            self.assertLessEqual(result["raw_box_violation"],physical.MAX_CORRECTION)
            for key in ARRAY_FIELDS:
                self.assertTrue(np.isfinite(result[key]).all(),key)
            self.assertFalse(DualRefiner._unusable(result))
        else:
            self.assertTrue(DualRefiner._unusable(result))
        self.assertEqual(result["iteration_limit"],result["status"]==2)

    def assert_snapshots(self, retained, saved, fresh, previous):
        for key,value in saved.items():
            self.assertEqual(value.tobytes(),retained[key].tobytes(),key)
            self.assertTrue(retained[key].flags.owndata,key)
            if key in fresh:
                self.assertFalse(np.shares_memory(retained[key],fresh[key]),key)
            if previous is not None:
                self.assertFalse(np.shares_memory(retained[key],previous),key)
        if "queue" in retained:
            self.assertFalse(np.shares_memory(retained["queue"],retained["raw_queue"]))


class RequestPolicyTests(ResultAssertions,unittest.TestCase):
    def test_new_classes_retain_original_request_reset_and_acceptance_functions(self):
        for cls in (CompiledRefiner,DualRefiner):
            for name in ("request","reset","invalidate","_unusable","_attempt_summary"):
                self.assertIs(getattr(cls,name),getattr(baseline.Refiner,name))

    def test_success_status_two_failure_and_original_seed_policy_with_mock_solver(self):
        for kwargs in ({"status":0},{"status":2},{"status":3},
                       {"invalid":"nan"},{"invalid":"box"},{"status":3,"fallback_status":3}):
            for cls in (CompiledRefiner,DualRefiner):
                with self.subTest(options=kwargs,backend=cls.__name__):
                    old,new=fixtures.batch_instance(**kwargs),fixtures.batch_instance(**kwargs)
                    new.__class__=cls
                    seed=np.linspace(-.04,.04,120).reshape(30,4)
                    a,b=[item.request(physical.GOAL,seed_u=seed,reset_memory=True) for item in (old,new)]
                    self.assert_same(a,b)
                    self.assertEqual(safe_json(old.solver.wrapped.calls),safe_json(new.solver.wrapped.calls))
                    self.assertEqual(safe_json(old.fallback.solver.wrapped.calls),safe_json(new.fallback.solver.wrapped.calls))
                    self.assertIn(("residuals",True),new.solver.wrapped.calls)
                    if b["refinement_fallback"]:
                        self.assertIn(("residuals",True),new.fallback.solver.wrapped.calls)

    def test_same_changed_request_history_is_preserved_in_mock_implicit_fallback(self):
        old,new=fixtures.batch_instance(status=3),fixtures.batch_instance(status=3)
        new.__class__=DualRefiner
        a,b=[item.request(physical.GOAL,elapsed_stages=7,reset_memory=True) for item in (old,new)]
        self.assert_same(a,b)
        calls=new.fallback.solver.wrapped.calls
        seed=next(call[2] for call in calls if call[:2]==("set","u"))
        expected=physical.shifted_controls(np.full((30,4),.03),30,7)
        self.assertEqual(seed.tobytes(),expected.ravel().tobytes())


class ObservedIO:
    """Test-only forwarding proxy; all real native solve/residual calls remain."""
    def __init__(self, wrapped, forced_status=None):
        self.wrapped=wrapped
        self.forced_status=forced_status
        self.initializations=[]
        self.recoveries=[]
        self.residual_calls=0
        self.original_arguments=wrapped._recover_arguments
        callback_type=ct.CFUNCTYPE(None,ct.c_void_p,ct.c_void_p,ct.c_void_p)
        self.original_residual=callback_type(self.original_arguments[1].value)

        def counted(solver,inputs,outputs):
            self.residual_calls+=1
            self.original_residual(solver,inputs,outputs)

        self.callback=callback_type(counted)
        args=list(self.original_arguments)
        args[1]=ct.cast(self.callback,ct.c_void_p)
        wrapped._recover_arguments=tuple(args)

    def __getattr__(self,name):
        return getattr(self.wrapped,name)

    def initialize(self,states,controls,observed):
        self.initializations.append((states.copy(),controls.copy(),observed.copy()))
        return self.wrapped.initialize(states,controls,observed)

    def solve(self):
        actual=self.wrapped.solve()
        return actual if self.forced_status is None else self.forced_status

    def recover(self):
        answer=self.wrapped.recover()
        self.recoveries.append(answer)
        return answer

    def close(self):
        self.wrapped._recover_arguments=self.original_arguments


@contextmanager
def observe(engine, force_exact=False):
    original,original_fallback=engine.solver,engine.fallback.solver
    exact=ObservedIO(original,3 if force_exact else None)
    fallback=ObservedIO(original_fallback)
    engine.solver,engine.fallback.solver=exact,fallback
    try:
        yield exact,fallback
    finally:
        engine.solver,engine.fallback.solver=original,original_fallback
        exact.close();fallback.close()


@unittest.skipUnless(os.environ.get("PACES_TEST_ACADOS")=="1","Requires the pinned acados environment")
class AcadosBackendTests(ResultAssertions,unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.runtime_tail.native_backend import NativeFlight
        parent=Path(os.environ.get("PACES_TEST_GENERATED","build/refinement_latency_tests"))
        parent.mkdir(parents=True,exist_ok=True)
        cls.temporary=tempfile.TemporaryDirectory(prefix="backend-contract-",dir=parent)
        cls.generated=Path(cls.temporary.name)
        cls.native=NativeFlight(cls.generated/"flight",pointer_mode="address",output_mode="arrays")
        root=Path(__file__).resolve().parents[3]
        inputs=json.loads((root/"experiments/execution_tail/inputs.json").read_text())
        rows=[row for row in inputs["starts"] if row["cohort"]=="development"]
        if len(rows)!=8 or any(row["source_cohort"]!="development" for row in rows):
            raise ValueError("Use only the eight original development starts")
        cls.starts=[(row["start_id"],np.array(row["x0"],dtype=float)) for row in rows]
        factories={"baseline":baseline.Refiner,"compiled":CompiledRefiner,"dual":DualRefiner}
        cls.engines={n:{name:factory(n,generated=cls.generated/name,native=cls.native,config=CONFIG,
                                    io_mode="batched",pointer_mode="address",output_mode="arrays")
                        for name,factory in factories.items()} for n in (30,40,60)}

    @classmethod
    def tearDownClass(cls):
        cls.engines.clear()
        cls.temporary.cleanup()

    def check_fresh(self, result, traces):
        exact,fallback=traces
        self.assertEqual(exact.residual_calls,1)
        self.assertEqual(fallback.residual_calls,int(result["refinement_fallback"]))
        actual=[exact.recoveries[0]]+([fallback.recoveries[0]] if result["refinement_fallback"] else [])
        records=[result.get("failed_refinement_attempt",result)]+([result] if result["refinement_fallback"] else [])
        for record,(controls,states,residuals,iterations,_time) in zip(records,actual,strict=True):
            self.assertEqual(record["raw_controls"].tobytes(),controls.tobytes())
            self.assertEqual(record["nominal_states"].tobytes(),states.tobytes())
            self.assertEqual(record["residuals"],physical._safe_numbers(residuals))
            if np.isfinite(residuals).all():
                self.assertEqual(np.array(record["residuals"],dtype=float).tobytes(),residuals.tobytes())
        for attempt,recovery in zip(result["refinement_attempts"],actual,strict=True):
            self.assertEqual(attempt["iterations"],recovery[3])

    def test_generated_sources_options_and_original_gn_configuration(self):
        fields=("qp_solver_cond_N","qp_solver_iter_max","nlp_solver_max_iter","nlp_solver_tol_stat",
                "nlp_solver_tol_eq","nlp_solver_tol_ineq","nlp_solver_tol_comp","qp_solver_tol_stat",
                "qp_solver_tol_eq","qp_solver_tol_ineq","qp_solver_tol_comp","hessian_approx",
                "qp_solver_ric_alg","qp_solver_cond_ric_alg","regularize_method","globalization",
                "eval_residual_at_max_iter")
        for n,engines in self.engines.items():
            for component in ("exact","fallback"):
                owners={name:(engine if component=="exact" else engine.fallback) for name,engine in engines.items()}
                baseline_ocp=owners["baseline"].solver.ocp
                expected={field:getattr(baseline_ocp.solver_options,field) for field in fields}
                source_dir=Path(baseline_ocp.code_gen_options.code_export_directory)/f"{baseline_ocp.model.name}_model"
                source_hashes={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in source_dir.glob("*.c")}
                self.assertTrue(source_hashes)
                for name,owner in owners.items():
                    ocp=owner.solver.ocp
                    self.assertEqual({field:getattr(ocp.solver_options,field) for field in fields},expected)
                    policy=EXACT_OPTIONS if name=="dual" and component=="exact" else COLD_OPTIONS
                    self.assertEqual(warm_options(ocp.solver_options),policy)
                    if component=="fallback":
                        self.assertEqual(ocp.solver_options.qp_solver_cond_N,min(n,10))
                    directory=Path(ocp.code_gen_options.code_export_directory)/f"{ocp.model.name}_model"
                    self.assertEqual({path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in directory.glob("*.c")},source_hashes)
                    if name!="baseline":
                        self.assertIn("compiled_generated_c",owner.metadata)

    def test_original_eight_cold_and_shifted_history_compiled_identity_and_dual_contract(self):
        for n,engines in self.engines.items():
            for start_id,state in self.starts:
                with self.subTest(horizon=n,start=start_id):
                    for engine in engines.values():engine.reset()
                    first={}
                    for name,engine in engines.items():
                        with observe(engine) as traces:
                            first[name]=engine.request(state,seed_u=np.zeros((n,4)),reset_memory=True)
                            self.check_fresh(first[name],traces)
                    self.assert_same(first["baseline"],first["compiled"])
                    self.assert_acceptance(first["dual"])
                    if "error" not in first["baseline"]:
                        self.assertNotIn("error",first["dual"])
                    kept={name:{key:answer[key].copy() for key in ARRAY_FIELDS if key in answer}
                          for name,answer in first.items()}
                    shifted=state.copy();shifted[0]+=.01
                    following={}
                    for name,engine in engines.items():
                        with observe(engine) as traces:
                            following[name]=engine.request(shifted,elapsed_stages=7)
                            self.check_fresh(following[name],traces)
                        self.assert_snapshots(first[name],kept[name],following[name],engine.previous)
                    self.assert_same(following["baseline"],following["compiled"])
                    self.assert_acceptance(following["dual"])
                    if "error" not in following["baseline"]:
                        self.assertNotIn("error",following["dual"])

    def test_dual_repeated_reset_and_causal_history_are_deterministic(self):
        for n,engines in self.engines.items():
            engine=engines["dual"]
            for start_id,state in self.starts:
                with self.subTest(horizon=n,start=start_id):
                    answers=[]
                    for _ in range(2):
                        engine.reset()
                        first=engine.request(state,seed_u=np.zeros((n,4)),reset_memory=True)
                        shifted=state.copy();shifted[0]+=.01
                        second=engine.request(shifted,elapsed_stages=7)
                        answers.append((first,second))
                    self.assert_same(answers[0][0],answers[1][0])
                    self.assert_same(answers[0][1],answers[1][1])

    def test_real_exact_failure_keeps_original_seed_cold_gn_and_complete_failed_iterate(self):
        wrapper_keys={"failed_refinement_attempt","refinement_attempts","refinement_fallback",
                      "refinement_work_complete","failed_exact_memory_reset","qps","iterations"}
        for n,engines in self.engines.items():
            state=self.starts[0][1]
            for explicit in (True,False):
                with self.subTest(horizon=n,explicit_seed=explicit):
                    previous=np.full((n,4),.03)
                    seed=np.linspace(-.04,.04,n*4).reshape(n,4) if explicit else None
                    expected=seed if explicit else physical.shifted_controls(previous,n,7)
                    results={}
                    for name in ("compiled","dual"):
                        engine=engines[name]
                        engine.reset();engine.previous=previous.copy()
                        with observe(engine,force_exact=True) as traces:
                            result=engine.request(state,elapsed_stages=7,seed_u=seed,reset_memory=True)
                            self.check_fresh(result,traces)
                            self.assertTrue(result["refinement_fallback"])
                            self.assertTrue(result["failed_exact_memory_reset"])
                            self.assertNotIn("error",result)
                            self.assertEqual(result["failed_refinement_attempt"]["status"],3)
                            for trace in traces:
                                self.assertEqual(trace.initializations[0][1].tobytes(),expected.tobytes())
                            for key in ARRAY_FIELDS:
                                if key in result["failed_refinement_attempt"]:
                                    self.assertFalse(np.shares_memory(result["failed_refinement_attempt"][key],result[key]))
                        results[name]=result
                    payload=lambda answer:{key:value for key,value in answer.items() if key not in wrapper_keys}
                    self.assert_same(payload(results["compiled"]),payload(results["dual"]))
                    self.assert_same(results["compiled"]["refinement_attempts"][-1],
                                     results["dual"]["refinement_attempts"][-1])
                    # Independent cold-GN replay confirms that neither failed
                    # exact iterate, nor either engine's updated history, seeds it.
                    fallback=engines["compiled"].fallback
                    fallback.reset();fallback.previous=previous.copy()
                    direct=baseline.array_request(fallback,state,elapsed_stages=7,seed_u=seed,reset_memory=True)
                    self.assert_same(payload(results["dual"]),payload(direct))
                    # Keep both final and failed exact arrays across another
                    # actual solve; neither solver owns these returned snapshots.
                    for name in ("compiled","dual"):
                        retained=arrays(results[name])
                        saved={key:value.copy() for key,value in retained.items()}
                        engine=engines[name]
                        engine.reset()
                        fresh=engine.request(state,seed_u=np.zeros((n,4)),reset_memory=True)
                        new_arrays=arrays(fresh)
                        for key,value in retained.items():
                            self.assertEqual(value.tobytes(),saved[key].tobytes(),key)
                            self.assertTrue(value.flags.owndata,key)
                            self.assertTrue(all(not np.shares_memory(value,new) for new in new_arrays.values()),key)


if __name__=="__main__":
    unittest.main()
