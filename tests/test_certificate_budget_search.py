"""Decision, refusal and budget invariants with deterministic cost accounting."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.certificate_budget import search as module
from experiments.numerical_certification.interval_bounds import CertificateInterval
from tests.test_verified_search import model, Pool, Proposer, Verifier, FaceProposer, FaceVerifier


class Clock:
    def __init__(self): self.value=0
    def now(self):
        self.value+=10
        return self.value
    def advance(self,amount): self.value+=amount


class TimedPool(Pool):
    def __init__(self,costs,clock,fail=None):
        super().__init__(costs,fail);self.clock=clock
    def solve(self,problem,horizon):
        self.clock.advance(1_000_000)
        return super().solve(problem,horizon)


class BudgetSearchTests(unittest.TestCase):
    def run_search(self,costs,*,verifier=None,proposer=None,mode="paces",**options):
        clock=Clock();pool=TimedPool(costs,clock)
        with patch.object(module,"perf_counter_ns",clock.now):
            result=module.search(model(),pool,costs,1,mode,
                bounder=Proposer() if proposer is None else proposer,
                verifier=Verifier(costs) if verifier is None else verifier,**options)
        return result,pool

    def test_verified_outputs_and_complete_controls_match_reference(self):
        rng=np.random.default_rng(837)
        for _ in range(25):
            costs={n:float(rng.integers(1,100)) for n in range(1,6)}
            full,_=self.run_search(costs,mode="full")
            early,_=self.run_search(costs)
            self.assertEqual(full.horizon,early.horizon)
            self.assertEqual(full.trace["selected_upper_score"],early.trace["selected_upper_score"])
            self.assertEqual(full.solution["J"],early.solution["J"])
            for field in ("controls","raw_controls","states","multipliers"):
                self.assertEqual(full.solution[field].tobytes(),early.solution[field].tobytes())
            self.assertTrue(early.trace["certification_scheduler"]["budget_bound_respected"])

    def test_false_approximate_bounds_never_exclude(self):
        costs={1:10.,2:5.,3:8.}
        result,pool=self.run_search(costs,verifier=Verifier(costs,{n:0. for n in costs}))
        self.assertEqual(set(pool.calls),set(costs))
        self.assertEqual(result.horizon,2)
        self.assertEqual(result.trace["excluded"],{})

    def test_pessimistic_proxy_can_skip_checks_but_not_candidates(self):
        class Unpromising(Proposer):
            def evaluate(self,problem,horizons,face_passes=0):
                super().evaluate(problem,horizons,face_passes)
                self._free_cache={n:(-1e99,-1e99,u) for n,(_,_,u) in self._free_cache.items()}
        costs={1:10.,2:5.,3:8.};verifier=Verifier(costs)
        result,pool=self.run_search(costs,verifier=verifier,proposer=Unpromising())
        self.assertEqual(set(pool.calls),set(costs))
        self.assertFalse(any(kind=="lower" for kind,_ in verifier.calls))
        self.assertGreater(result.trace["certification_scheduler"]["skipped_unpromising"],0)

    def test_ties_preserve_earliest_horizon(self):
        costs={1:5.,2:5.,3:9.}
        result,pool=self.run_search(costs,verifier=Verifier(costs,{1:5.,2:5.,3:8.}),lookahead_seed=2)
        self.assertEqual(result.horizon,1)
        self.assertIn(1,pool.calls);self.assertIn(2,pool.calls)
        self.assertNotIn(1,result.trace["excluded"])

    def test_budget_zero_or_lower_limit_keeps_every_unsolved_candidate(self):
        costs={1:10.,2:5.,3:8.}
        for options in ({"budget_fraction":0},{"max_interval_checks":0},{"max_interval_checks":1}):
            proposer=Proposer();result,pool=self.run_search(costs,proposer=proposer,**options)
            self.assertEqual(set(pool.calls),set(costs))
            self.assertEqual(proposer.calls,0)
            self.assertEqual(result.trace["certificate_work"]["upper_calls"],len(costs))
            self.assertTrue(result.trace["certification_scheduler"]["budget_bound_respected"])

    def test_expensive_bootstrap_cannot_consume_first_verification_credit(self):
        clock=Clock();costs={1:10.,2:5.,3:8.};pool=TimedPool(costs,clock)
        class Expensive(Proposer):
            def evaluate(self,problem,horizons,face_passes=0):
                clock.advance(20_000_000)
                return super().evaluate(problem,horizons,face_passes)
        with patch.object(module,"perf_counter_ns",clock.now):
            result=module.search(model(),pool,costs,1,"paces",bounder=Expensive(),verifier=Verifier(costs))
        record=result.trace["certification_scheduler"]
        self.assertGreater(record["strict_checks_admitted"],0)
        self.assertGreater(record["bootstrap_ns"],20_000_000)
        self.assertEqual(record["initial_budget_ns"],record["bootstrap_ns"]+record["validation_credit_ns"])
        self.assertGreaterEqual(record["validation_credit_ns"],record["estimated_candidate_ns"])

    def test_construct_and_validate_share_one_atomic_budget_action(self):
        clock=Clock();costs={1:10.,2:5.,3:8.};pool=TimedPool(costs,clock)
        verifier=Verifier(costs,{n:0. for n in costs})
        construct=module._free_multiplier
        def slow_construct(*args):
            clock.advance(20_000_000)
            return construct(*args)
        with patch.object(module,"perf_counter_ns",clock.now), patch.object(module,"_free_multiplier",slow_construct):
            result=module.search(model(),pool,costs,1,"paces",bounder=Proposer(),verifier=verifier)
        record=result.trace["certification_scheduler"]
        self.assertEqual(set(pool.calls),set(costs))
        self.assertEqual(record["strict_checks_admitted"],1)
        self.assertEqual(sum(kind=="lower" for kind,_ in verifier.calls),1)
        self.assertEqual(record["stop_reason"],"optional_cost_budget")
        self.assertGreater(record["budget_check_overshoot_ns"],0)
        self.assertLessEqual(record["budget_check_overshoot_ns"],record["max_atomic_optional_ns"])
        self.assertTrue(record["budget_bound_respected"])

    def test_invalid_bounds_and_proposals_enumerate(self):
        costs={1:10.,2:5.,3:8.}
        for lows in ({n:np.nan for n in costs},{n:np.inf for n in costs}):
            result,pool=self.run_search(costs,verifier=Verifier(costs,lows))
            self.assertEqual(set(pool.calls),set(costs));self.assertEqual(result.horizon,2)
        result,pool=self.run_search(costs,proposer=Proposer(True))
        self.assertEqual(set(pool.calls),set(costs))
        self.assertTrue(result.trace["certificate_failures"])

    def test_reused_native_witness_still_requires_strict_verification(self):
        costs={1:5.,2:9.,3:10.};verifier=Verifier(costs,{1:0.,2:0.,3:9.})
        with patch("experiments.certificate_budget.witness.free_witness",
                   side_effect=lambda b,m,n:np.full((n,1),33.)) as native:
            result,pool=self.run_search(costs,verifier=verifier,native_witness=True)
        self.assertGreater(native.call_count,0)
        self.assertIn(2,pool.calls)
        self.assertEqual(set(result.trace["excluded"]),{3})
        self.assertGreater(result.trace["certification_scheduler"]["native_witness_hits"],0)

    def test_face_proxy_is_only_admission_not_evidence(self):
        costs={1:10.,2:5.,3:8.,4:12.}
        result,pool=self.run_search(costs,proposer=FaceProposer(),
            verifier=FaceVerifier(costs,{n:0. for n in costs}))
        self.assertEqual(set(pool.calls),set(costs))
        self.assertEqual(result.trace["excluded"],{})
        self.assertEqual(result.trace["face_attempts"],1)

    def test_face_forecast_ignores_later_multiplier_construction_cost(self):
        costs={1:10.,2:5.,3:8.,4:12.,5:14.}
        observed=[]
        construct=module._free_multiplier
        for added_cost in (0,100_000):
            clock=Clock();pool=TimedPool(costs,clock)
            class MeasuredBatch(FaceProposer):
                def evaluate(self,problem,horizons,face_passes=0):
                    clock.advance(200_000)
                    return super().evaluate(problem,horizons,face_passes)
            def slower_construct(*args):
                clock.advance(added_cost)
                return construct(*args)
            with patch.object(module,"perf_counter_ns",clock.now), patch.object(module,"_free_multiplier",slower_construct):
                result=module.search(model(),pool,costs,1,"paces",bounder=MeasuredBatch(),
                    verifier=FaceVerifier(costs,{n:0. for n in costs}))
            record=result.trace["certification_scheduler"]
            estimate=record["face_estimates"][0]
            self.assertEqual(record["initial_free_targets"],4)
            self.assertEqual(estimate["estimated_ns"],
                (record["bootstrap_ns"]*estimate["target_count"]+3)//4)
            self.assertTrue(estimate["admitted"])
            self.assertEqual(result.trace["face_attempts"],1)
            observed.append((estimate["estimated_ns"],result.trace["certificate_components_ns"]["witness_generation_ns"]))
        self.assertEqual(observed[0][0],observed[1][0])
        self.assertGreater(observed[1][1],observed[0][1])

    def test_failed_upper_is_unresolved_not_successful_fallback(self):
        costs={1:10.,2:5.}
        with self.assertRaisesRegex(ArithmeticError,"Unresolved feasible upper"):
            self.run_search(costs,verifier=Verifier(costs,invalid_upper=1))

    def test_all_certificate_components_are_inclusive(self):
        result,_=self.run_search({1:10.,2:5.,3:8.})
        trace=result.trace;budget=trace["certification_scheduler"]
        self.assertEqual(trace["certificate_ns"],sum(trace["certificate_components_ns"].values()))
        self.assertEqual(budget["optional_spent_ns"],sum(trace["certificate_components_ns"][k]
            for k in ("witness_generation_ns","dual_validation_ns","face_generation_ns")))
        self.assertGreater(trace["certificate_components_ns"]["scheduling_ns"],0)
        self.assertTrue(trace["certificate_work"]["budget_respected"])


if __name__=="__main__": unittest.main()
