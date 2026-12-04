"""Search contract tests independent of native optimizer availability."""
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.nonlinear_screen import bounds
from experiments.numerical_certification.interval_bounds import CertificateInterval, prepare
from experiments.numerical_certification.search import search


def model():
    return bounds.LocalQuadraticModel(np.ones((5,1,1)),np.ones((5,1,1))*.1,
        np.zeros((5,1)),np.ones(1),np.zeros(1),np.ones(1),np.ones(1),
        np.ones(1),-np.ones(1),np.ones(1),.01)


class Pool:
    def __init__(self, costs, fail=None):
        self.costs=costs; self.calls=[]; self.fail=fail

    def solve(self, model, horizon):
        self.calls.append(horizon)
        if horizon==self.fail:
            return {"status":2,"error":"iteration cap"}
        controls=np.full((horizon,1),horizon*.01)
        return {"status":0,"J":self.costs[horizon],"controls":controls,
            "raw_controls":controls.copy(),"states":bounds.rollout(model,controls),
            "multipliers":np.full((horizon,1),horizon),"iterations":3,
            "residuals":[0.,0.,0.,0.],"wall_ns":10}


class Proposer:
    def __init__(self, fail=False):
        self._free_cache={};self._cache_model=None;self.calls=0;self.fail=fail

    def evaluate(self,model,horizons,face_passes=0):
        self.calls+=1
        if self.fail:raise ArithmeticError("free witness failure")
        self._cache_model=model
        self._free_cache={h:(1e99,1e99,np.zeros((h,1))) for h in horizons}
        # Deliberately false old bounds must never be consumed as evidence.
        return {"values":np.full(len(horizons),1e99)}


class Verifier:
    def __init__(self,scores,lower=None,invalid_upper=None):
        self.scores=scores;self.lowers=lower or {h:j-.01 for h,j in scores.items()}
        self.invalid_upper=invalid_upper;self.calls=[]

    def floor(self,model,horizon):
        self.calls.append(("floor",horizon))
        return CertificateInterval(0.,0.,True,"verified")

    def lower(self,model,witness,horizon=None):
        h=len(witness) if horizon is None else horizon
        self.calls.append(("lower",h))
        low=self.lowers[h]
        return CertificateInterval(low,low,True,"test witness")

    def upper(self,model,controls):
        h=len(controls);self.calls.append(("upper",h))
        if h==self.invalid_upper:
            return CertificateInterval(-np.inf,np.inf,False,"unverified feasibility")
        return CertificateInterval(self.scores[h]-.001,self.scores[h],True,"verified")


class FaceProposer(Proposer):
    def __init__(self,kind="finite"):
        super().__init__()
        self.face_tolerance=2e-5
        self.shared_face=self.Face(kind)

    class Face:
        def __init__(self,kind):self.kind=kind;self.calls=[]

        def evaluate(self,model,targets,seed,free_cache,passes,face_tolerance,cutoff,*,diagnostics):
            self.calls.append((list(targets),passes,face_tolerance,cutoff,diagnostics))
            if self.kind=="failure":raise ArithmeticError("face proposal failed")
            witnesses=[np.full((h,len(model.q)),77.) for h in targets]
            if self.kind=="nan":witnesses=[np.full_like(y,np.nan) for y in witnesses]
            if self.kind=="shape":witnesses=[y[:-1] for y in witnesses]
            return {"multipliers":witnesses,"raw_face_dual":np.full(len(targets),1e99),
                "shared_status":np.full(len(targets),4),
                "counters":{"forward_passes":1,"terminal_factorizations":len(targets)}}


class FaceVerifier(Verifier):
    def __init__(self,scores,face_lower):
        super().__init__(scores,{h:0. for h in scores})
        self.face_lower=face_lower

    def lower(self,model,witness,horizon=None):
        if np.all(witness==77.):
            h=len(witness) if horizon is None else horizon
            self.calls.append(("face_lower",h))
            value=self.face_lower[h]
            return CertificateInterval(value,value,True,"verified test face")
        return super().lower(model,witness,horizon)


class VerifiedSearchTests(unittest.TestCase):
    def run_search(self,costs,mode="paces",*,verifier=None,proposer=None,**kwargs):
        pool=Pool(costs)
        result=search(model(),pool,costs,1,mode,None,
            Proposer() if proposer is None else proposer,
            verifier=Verifier(costs) if verifier is None else verifier,**kwargs)
        return result,pool

    def test_same_upper_score_horizon_and_complete_queue_with_fewer_solves(self):
        costs={1:10.,2:5.,3:8.,4:9.,5:12.}
        full,fp=self.run_search(costs,"full")
        early,ep=self.run_search(costs)
        self.assertEqual(full.horizon,early.horizon)
        self.assertEqual(full.trace["selected_upper_score"],early.trace["selected_upper_score"])
        self.assertEqual(full.solution["J"],early.solution["J"])
        for key in ("controls","states","multipliers"):
            self.assertEqual(full.solution[key].tobytes(),early.solution[key].tobytes())
        self.assertLess(len(ep.calls),len(fp.calls))
        self.assertTrue(early.trace["certificate_work"]["budget_respected"])
        self.assertEqual(early.trace["certificate_ns"],sum(early.trace["certificate_components_ns"].values()))
        self.assertTrue(all(v["lower"]>v["upper"] for v in early.trace["excluded"].values()))

    def test_upper_score_reference_is_distinct_from_historical_float_J(self):
        diagnostic={1:1.,2:2.,3:3.};scores={1:7.,2:4.,3:6.}
        for mode in ("full","paces"):
            result,_=self.run_search(diagnostic,mode,verifier=Verifier(scores))
            self.assertEqual(result.horizon,2)
            self.assertEqual(result.trace["local_QP_J"],2.)
            self.assertEqual(result.trace["selected_upper_score"],4.)

    def test_equal_bounds_and_scores_retain_earliest_tie(self):
        costs={1:5.,2:5.,3:9.}
        verifier=Verifier(costs,{1:5.,2:5.,3:8.})
        result,pool=self.run_search(costs,verifier=verifier,lookahead_seed=2)
        self.assertEqual(result.horizon,1)
        self.assertIn(1,pool.calls);self.assertIn(2,pool.calls)
        self.assertNotIn(1,result.trace["excluded"])
        self.assertNotIn(2,result.trace["excluded"])

    def test_nonfinite_lower_and_failed_witness_do_not_prune(self):
        costs={1:10.,2:5.,3:8.}
        for lows in ({1:np.nan,2:np.inf,3:-np.inf},{1:0.,2:0.,3:0.}):
            result,pool=self.run_search(costs,verifier=Verifier(costs,lows))
            self.assertEqual(set(pool.calls),set(costs))
            self.assertEqual(result.horizon,2)
        result,pool=self.run_search(costs,proposer=Proposer(True))
        self.assertEqual(set(pool.calls),set(costs))
        self.assertTrue(result.trace["fallback_to_enumeration"])

    def test_zero_or_exhausted_budget_enumerates_and_counts_every_upper(self):
        costs={1:10.,2:5.,3:8.}
        for budget in (0,1):
            verifier=Verifier(costs);proposer=Proposer()
            result,pool=self.run_search(costs,verifier=verifier,proposer=proposer,max_interval_checks=budget)
            self.assertEqual(set(pool.calls),set(costs));self.assertEqual(proposer.calls,0)
            work=result.trace["certificate_work"]
            self.assertEqual(work["upper_calls"],len(costs))
            self.assertLessEqual(work["lower_calls"],budget)
            self.assertTrue(work["budget_exhausted"])
        for budget in (-1,True,1.5):
            with self.assertRaises(ValueError):self.run_search(costs,max_interval_checks=budget)

    def test_failed_upper_and_candidate_solve_return_unresolved(self):
        costs={1:10.,2:5.}
        with self.assertRaisesRegex(ArithmeticError,"Unresolved feasible upper"):
            self.run_search(costs,"full",verifier=Verifier(costs,invalid_upper=1))
        with self.assertRaisesRegex(ArithmeticError,"Unresolved canonical horizon"):
            search(model(),Pool(costs,fail=1),costs,1,"full",verifier=Verifier(costs))

    def test_native_rollout_is_only_a_witness_proposal_and_check_budget_is_strict(self):
        costs={1:10.,2:5.,3:8.,4:9.,5:12.}
        pool=Pool(costs)
        class Native:
            def __init__(self):self.calls=0
            def affine_rollout(self,model,controls):
                self.calls+=1
                return bounds.rollout(model,controls)
        pool.native=Native();verifier=Verifier(costs)
        result=search(model(),pool,costs,1,"paces",bounder=Proposer(),
                      verifier=verifier,max_interval_checks=2)
        self.assertEqual(result.trace["witness_rollout"],"native_affine")
        self.assertEqual(pool.native.calls,1)
        self.assertEqual(result.trace["certificate_work"]["lower_calls"],2)
        self.assertTrue(result.trace["certificate_work"]["budget_exhausted"])
        self.assertEqual(result.horizon,2)

    def test_bad_face_guesses_only_exclude_after_interval_repricing(self):
        costs={1:5.,2:8.,3:9.};proposer=FaceProposer()
        verifier=FaceVerifier(costs,{1:0.,2:0.,3:8.})
        result,pool=self.run_search(costs,proposer=proposer,verifier=verifier)
        # False legacy 1e99 bounds and failed native status do not decide:
        # horizon 2 must be solved; only verified dual 8 > incumbent 5 prunes 3.
        self.assertEqual(pool.calls,[1,2])
        self.assertEqual(set(result.trace["excluded"]),{3})
        self.assertEqual(proposer.calls,1)
        self.assertEqual(len(proposer.shared_face.calls),1)
        targets,passes,tolerance,cutoff,diagnostics=proposer.shared_face.calls[0]
        self.assertEqual(targets,[2,3]);self.assertEqual(passes,2)
        self.assertEqual(cutoff,np.inf);self.assertTrue(diagnostics)
        self.assertEqual(result.trace["face_attempts"],1)
        self.assertEqual(result.trace["certificate_work"]["max_lower_calls"],2*len(costs)+1)
        self.assertEqual(result.trace["certificate_work"]["face_witness_passes"],1)
        self.assertTrue(result.trace["certificate_work"]["budget_respected"])
        self.assertGreater(result.trace["certificate_components_ns"]["face_generation_ns"],0)
        self.assertEqual(result.trace["certificate_ns"],sum(result.trace["certificate_components_ns"].values()))
        self.assertFalse(result.trace["face_witness_diagnostics"][0]["legacy_face_fallback"])

    def test_invalid_face_witnesses_enumerate_without_legacy_retries(self):
        costs={1:5.,2:8.,3:9.}
        for kind in ("nan","shape","failure"):
            proposer=FaceProposer(kind);verifier=FaceVerifier(costs,{h:1e99 for h in costs})
            result,pool=self.run_search(costs,proposer=proposer,verifier=verifier)
            self.assertEqual(set(pool.calls),set(costs))
            self.assertEqual(len(proposer.shared_face.calls),1)
            self.assertEqual(proposer.calls,1)
            self.assertFalse(any(name=="face_lower" for name,h in verifier.calls))
            self.assertTrue(result.trace["fallback_to_enumeration"])

    def test_face_pass_respects_remaining_lower_budget(self):
        costs={1:5.,2:8.,3:9.}
        for allowance in (0,1,2):
            budget=len(costs)+1+allowance
            proposer=FaceProposer();verifier=FaceVerifier(costs,{h:8. for h in costs})
            result,pool=self.run_search(costs,proposer=proposer,verifier=verifier,
                                        max_interval_checks=budget)
            work=result.trace["certificate_work"]
            self.assertLessEqual(work["lower_calls"],budget)
            self.assertTrue(work["budget_respected"])
            self.assertEqual(len(proposer.shared_face.calls),int(allowance>0))
            if allowance:
                self.assertEqual(len(proposer.shared_face.calls[0][0]),allowance)
            if allowance<2:self.assertTrue(work["budget_exhausted"])

    def test_full_never_invokes_free_or_face_proposals(self):
        costs={1:5.,2:8.,3:9.};proposer=FaceProposer()
        result,pool=self.run_search(costs,"full",proposer=proposer)
        self.assertEqual(proposer.calls,0)
        self.assertEqual(proposer.shared_face.calls,[])
        self.assertEqual(result.trace["certificate_work"]["lower_calls"],0)
        self.assertEqual(result.trace["certificate_work"]["face_witness_passes"],0)

    def test_real_interval_engine_preserves_constant_input_box_reference(self):
        # A singleton box fixes every canonical control. The exact optimum is
        # known without an optimizer, and longer horizons cost strictly more.
        physical=replace(model(),umin=np.zeros(1),umax=np.zeros(1))
        class ZeroPool:
            def solve(self,model,horizon):
                controls=np.zeros((horizon,1));states=bounds.rollout(model,controls)
                return {"status":0,"J":bounds.primal_cost(model,states,controls),
                        "controls":controls,"states":states}
        with TemporaryDirectory() as tmp:
            engine=prepare(tmp)
            full=search(physical,ZeroPool(),(1,2,3,4,5),1,"full",verifier=engine)
            early=search(physical,ZeroPool(),(1,2,3,4,5),1,"paces",bounder=Proposer(),verifier=engine)
        self.assertEqual(full.horizon,early.horizon)
        self.assertEqual(full.solution["controls"].tobytes(),early.solution["controls"].tobytes())
        self.assertEqual(full.trace["selected_upper_score"],early.trace["selected_upper_score"])
        self.assertGreater(len(early.trace["excluded"]),0)


if __name__=="__main__":unittest.main()
