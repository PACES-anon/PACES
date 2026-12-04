"""Failure, work and paired-cost accounting; no held-out optimization."""
import copy
import csv
import gzip
import json

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.first_tick import design, report, run



def previous_episode(mode="paces", phase="primary", start="toy_a", condition="nominal", complete=True):
    native = mode == "fixed_refined"
    plan = {"delivery_status":"on_time", "wall_ns":10_000_000 if mode == "paces" else 20_000_000,
            "cycle":0, "release_tick":0, "state":[1.,1.]+[0.]*10,
            "T":60 if mode == "paces" else 30, "common_rollout_J":150. if mode == "paces" else 200.,
            "queue":[[2.,2.,2.,2.]], "predicted_ground":False,
            "raw_queue":[[2.,2.,2.,2.]], "raw_queue_nonfinite_samples":0,
            "raw_box_violation":0., "raw_violating_motor_samples":0, "material_raw_violating_motor_samples":0,
            "qps":7 if native else 6, "iterations":7 if native else 3, "strategy":"proposal",
            "refinement_qps":0 if native else 3, "certificate_ns":0 if native else 1_000_000,
            "backend_wall_ns":8_000_000 if mode == "paces" else 18_000_000,
            "search_trace":[] if native else [{"candidate_solves":2, "fallback":{}, "excluded":{"20":{}},
                                               "native_qp_ns":2_000_000, "certificate_failures":[]}],
            "trajectory_defect":0.}
    return {"phase":phase, "cohort":"development", "condition":condition,
            "case_id":f"{start}_{condition}", "start_id":start, "mode":mode,
            "horizon":30 if mode in ("fixed_refined", "fixed_sqp") else None,
            "budget_ms":50, "x0":[1.,1.]+[0.]*10, "success":complete, "completed":complete,
            "endpoint_capture":complete, "exit":None if complete else {"reason":"ground"},
            "elapsed_ticks":800 if complete else 3, "observed_cost":90. if mode == "paces" else 100.,
            "selection_cost":90. if complete else None,
            "endpoint_errors":[.01,.02,.01,.01], "endpoint_errors_censored":not complete,
            "plans":[copy.deepcopy(plan) for _ in range(20 if complete else 1)],
            "installed":[0]*(20 if complete else 1), "applied_violating_motor_samples":0}


def episode(mode="paces", phase="primary", start="toy_a", condition="nominal", complete=True):
    value = previous_episode(mode, phase, start, condition, complete)
    value["horizon"] = 30 if mode in ("fixed_refined", "fixed_refined") else None
    for plan in value["plans"]:
        plan.update(converged=True, iteration_limit=False,
                    component_ns={"initialize":100_000, "solve":2_000_000, "recover":200_000})
        if mode in ("fixed_refined", "fixed_refined"):
            plan["search_trace"] = []
            plan["qps"] = plan["iterations"] = 3
            plan.pop("refinement_qps", None)
    return value


def all_episodes():
    return [episode(mode, phase, start, condition)
            for phase in ("primary", "reverse") for mode in design.MODES
            for start in ("toy_a", "toy_b") for condition in ("nominal", "gust")]


class ReportTests(unittest.TestCase):
    def test_discarded_raw_excursions_and_missing_attempts_are_separate(self):
        value = episode("fixed_refined")
        value["plans"] = value["plans"][:3]
        for plan in value["plans"]:
            plan["refinement_fallback"] = True
        value["plans"][0]["failed_refinement_attempt"] = {"raw_queue":[[-.001, 4.906, 2., 2.]]}
        value["plans"][1]["failed_refinement_attempt"] = {"raw_queue":[[None, 2., 2., 2.]]}
        summary = report.aggregate([report.compact(value)])
        assert summary["raw_samples"] == 0  # final returned queues are valid
        assert summary["failed_refinement_attempts"] == 3
        assert summary["failed_refinement_raw_available_attempts"] == 2
        assert summary["failed_refinement_raw_unknown_attempts"] == 2
        assert summary["failed_refinement_raw_nonfinite_samples"] == 1
        assert summary["failed_refinement_raw_violating_samples"] == 2
        assert summary["failed_refinement_material_raw_violating_samples"] == 2
        assert summary["failed_refinement_raw_violating_attempts"] == 1

    def test_cost_is_ratio_of_sums_and_start_cluster_interval_is_paired(self):
        a, b = [], []
        for i, (left, right) in enumerate(((101., 100.), (2000., 2000.))):
            for condition in ("nominal", "gust"):
                p, q = episode(start=f"toy_{i}", condition=condition), episode("fixed_refined", start=f"toy_{i}", condition=condition)
                p["observed_cost"], q["observed_cost"] = left, right
                a.append(report.compact(p)); b.append(report.compact(q))
        result = report.cost_pair_summary(a, b, "paired", count=100)
        self.assertAlmostEqual(result["paired_sum_cost_change_percent"], 100*(2101/2100-1))
        self.assertAlmostEqual(result["paired_sum_cost_change_percent_low"], 0.)
        self.assertAlmostEqual(result["paired_sum_cost_change_percent_high"], 1.)
        assert result["cost_bootstrap_valid_draws"] == 100 and result["incomplete_cost_exclusions"] == 0
        # Equal complete physical data has exactly zero difference, including resamples.
        equal = report.cost_pair_summary(a, copy.deepcopy(a), "same", count=20)
        assert equal["paired_sum_cost_change_percent_low"] == equal["paired_sum_cost_change_percent_high"] == 0.
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            report.cost_pair_summary(a, b[:-1], "bad", count=1)


    def test_failure_cost_is_excluded_pairwise_and_never_improves_ratio(self):
        a, b = [], []
        for start, complete in (("toy_a", True), ("toy_b", False)):
            p, q = episode(start=start, complete=complete), episode("fixed_refined", start=start)
            p["observed_cost"] = 110. if complete else .001
            q["observed_cost"] = 100.
            a.append(report.compact(p)); b.append(report.compact(q))
        value = report.cost_pair_summary(a, b, "incomplete", count=100)
        assert value["paired_complete_cost_cases"] == 1 and value["incomplete_cost_exclusions"] == 1
        self.assertAlmostEqual(value["paired_sum_cost_change_percent"], 10.)
        assert value["cost_bootstrap_empty_draws"] > 0
        for row in a:
            row["completed"] = False
        empty = report.cost_pair_summary(a, b, "empty", count=4)
        assert empty["paired_sum_cost_change_percent"] is None
        assert empty["paired_sum_cost_change_percent_low"] is None
        assert empty["cost_bootstrap_empty_draws"] == 4


    def test_fixed_refinement_qps_and_fallback_work_are_not_hidden(self):
        source = episode("fixed_refined")
        source["plans"] = source["plans"][:1]
        source["plans"][0].update(qps=25, iterations=25, refinement_fallback=True,
            refinement_work_complete=True, refinement_attempts=[
                {"iterations":20,"qps":20,"work_recorded":True,"converged":False},
                {"iterations":5,"qps":5,"work_recorded":True,"converged":True}])
        summary = report.aggregate([report.compact(source)])
        assert summary["known_total_qps"] == summary["known_refinement_qps"] == 25
        assert summary["refinement_fallback_requests"] == 1 and summary["refinement_logged_attempts"] == 2
        assert summary["refinement_cap_reached_attempts"] == 1
        assert summary["refinement_iterations_p95"] == 25
        assert summary["refinement_converged_percent_all_submitted"] == 100.
        assert summary["refinement_solve_ms_mean"] == 2. and summary["refinement_solve_ms_count"] == 1
        source["plans"].append({"delivery_status":"error", "error":"early failure", "wall_ns":2_000_000,
                                "refinement_work_complete":False})
        failed = report.aggregate([report.compact(source)])
        assert failed["refinement_converged_percent_all_submitted"] == 50.
        assert failed["refinement_convergence_known_requests"] == 1
        assert failed["refinement_work_unknown_requests"] == 1 and not failed["refinement_work_complete"]
        assert failed["qp_count_unknown_requests"] == 1 and failed["raw_sample_count_unknown_requests"] == 1
        assert failed["scheduled"] == 20 and failed["unobserved_after_exit_releases"] == 18


    def test_paired_sum_cost_and_all_arm_contrasts_retain_four_arm_population(self):
        rows = [report.compact(e) for e in all_episodes()]
        summary = report.paired(rows, count=5)
        pair = next(r for r in summary if r["phase"] == "pooled" and r["condition"] == "all"
                    and r["comparator"] == "fixed_refined")
        assert pair["pairs"] == 8 and pair["unique_starts"] == 2
        self.assertAlmostEqual(pair["paired_sum_cost_change_percent"], -10.)
        contrasts = report.cost_contrasts(rows, count=5)
        assert len(contrasts) == 3*4
        native = next(r for r in contrasts if r["phase"] == "primary" and r["mode"] == "fixed_refined")
        assert native["paired_sum_cost_change_percent_low"] == native["paired_sum_cost_change_percent_high"] == 0.
        sample = next(report.draws(rows, "cluster", 1))
        for start in {r["start_id"] for r in sample}:
            block = [r for r in sample if r["start_id"] == start]
            assert len(block) % 16 == 0
            assert len({(r["mode"],r["phase"],r["condition"]) for r in block}) == 16


    def test_report_exports_relative_cost_work_coverage_and_replay_gate(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        tmp_path = Path(temporary.name)
        data, output = tmp_path/"synthetic", tmp_path/"report"
        data.mkdir()
        records = all_episodes()
        archive = data/"episodes-000.jsonl.gz"
        with gzip.open(archive, "wt") as stream:
            for entry in records:
                stream.write(json.dumps(entry)+"\n")
        manifest = {"kind":"development", "config":{"test_only":True}, "expected_episodes":len(records),
                    "modes":list(design.MODES), "archives":[{"file":archive.name,"sha256":run.digest(archive)}]}
        (data/"manifest.json").write_text(json.dumps(manifest))
        (data/"audit").mkdir()
        audit = data/"audit/verification.json"
        audit.write_text(json.dumps({"verified":False, "manifest_sha256":run.digest(data/"manifest.json")}))
        with self.assertRaisesRegex(ValueError, "successful physical replay"):
            report.report(data, output)
        audit.write_text(json.dumps({"verified":True, "manifest_sha256":run.digest(data/"manifest.json")}))
        actual_pairing, actual_contrast = report.paired, report.cost_contrasts
        with patch.object(report, "paired", lambda rows:actual_pairing(rows, count=5)), patch.object(report, "cost_contrasts", lambda rows:actual_contrast(rows, count=5)):
            result = report.report(data, output)
        assert result["episodes"] == 32 and result["unique_starts"] == 2
        summary = json.loads((output/"all.json").read_text())
        assert summary["figure"]["third_panel"] == "certificate_overhead"
        assert "10.00/10.00" in (output/"compact_paper_table.tex").read_text()
        assert (output/"first_tick_comparison.pdf").stat().st_size > 1000
        assert (output/"compact_paper_figure.pdf").stat().st_size > 1000
        assert (output/"compact_paper_figure.png").stat().st_size > 1000
        assert summary["paper_figure"]["width_inches"] == 3.5
        assert summary["paper_figure"]["cost_points"] == 8
        assert {"solver_work.csv", "relative_cost.csv", "latency_components.csv", "paired.csv"} <= {p.name for p in output.iterdir()}

    def test_horizon_counts_preserve_invalid_and_missing_diagnostics(self):
        value = episode()
        value["plans"] = value["plans"][:1] + [{"delivery_status":"error", "error":"early failure", "wall_ns":1000}]
        row = report.compact(value)
        distribution = report.horizon_distribution([row])
        self.assertEqual(len(distribution), 1)
        self.assertEqual(distribution[0]["N"], 60)
        self.assertEqual(distribution[0]["requests"], 1)
        self.assertEqual(distribution[0]["submitted_requests"], 2)
        self.assertEqual(distribution[0]["unknown_or_invalid_requests"], 1)
        self.assertEqual(distribution[0]["fraction_of_all_submitted"], .5)

    def test_price_diagnostics_do_not_replace_the_common_physical_objective(self):
        value = episode()
        value["plans"][0].update(J=207., planner_time_price=1.)
        prediction = report.initial_prediction(value)
        self.assertEqual(prediction["first_prediction_common_rollout_J"], 150.)
        self.assertEqual(prediction["first_prediction_planner_J"], 207.)
        self.assertEqual(prediction["first_prediction_planner_time_price"], 1.)

    def test_own_planner_prices_do_not_enter_paired_common_objective_contrasts(self):
        records = all_episodes()
        for episode_record in records:
            for plan in episode_record["plans"]:
                plan["J"] = 99999. if episode_record["mode"] == "paces" else -99999.
                if episode_record["mode"] in ("paces", "full"):
                    plan["planner_time_price"] = 1.
        rows = [report.compact(e) for e in records]
        comparisons = report.paired(rows, count=2)
        row = next(r for r in comparisons if r["phase"] == "primary" and r["condition"] == "all"
                   and r["comparator"] == "fixed_refined")
        self.assertEqual(row["mean_first_common_rollout_J_delta"], -50.)
        self.assertEqual(row["median_first_common_rollout_J_change_percent"], -25.)
        self.assertNotIn("mean_first_prediction_J_delta", row)
        horizons = report.horizon_distribution(rows)
        previous = next(r for r in horizons if r["mode"] == "previous_paces")
        paces = next(r for r in horizons if r["mode"] == "paces")
        self.assertEqual(previous["planner_time_price"], .05)
        self.assertEqual(paces["planner_time_price"], 1.)
        self.assertEqual(previous["physical_time_price"], paces["physical_time_price"])

    def test_failed_final_queue_keeps_complete_candidate_and_refinement_work(self):
        value = episode()
        value["plans"] = value["plans"][:1]
        plan = value["plans"][0]
        plan.update(delivery_status="error", error="both refinements unusable", qps=9,
                    refinement_qps=7, proposal_qps=2, refinement_work_complete=True)
        plan["search_trace"][0].pop("fallback", None)
        summary = report.aggregate([report.compact(value)])
        self.assertEqual(summary["valid"], 0)
        self.assertEqual(summary["invalid"], 1)
        self.assertEqual(summary["known_candidate_qps"], 2)
        self.assertEqual(summary["known_refinement_qps"], 7)
        self.assertEqual(summary["known_total_qps"], 9)
        self.assertEqual(summary["failed_complete_work_requests"], 1)
        self.assertEqual(summary["qp_count_unknown_requests"], 0)

    def test_partial_pool_and_refinement_failures_keep_unknown_coverage_and_logged_work(self):
        value = episode()
        value["plans"] = value["plans"][:1]
        plan = value["plans"][0]
        plan.update(delivery_status="error", error="partial refinement work", qps=5,
                    refinement_qps=3, refinement_work_complete=False)
        plan["search_trace"][0].pop("fallback", None)
        value["plans"].append({"delivery_status":"error", "error":"pool failed before trace", "wall_ns":1000,
                                "search_trace":[], "qps":1})
        summary = report.aggregate([report.compact(value)])
        self.assertEqual(summary["known_total_qps"], 0)
        self.assertEqual(summary["logged_candidate_qps"], 2)
        self.assertEqual(summary["logged_refinement_qps"], 3)
        self.assertEqual(summary["logged_total_qps_lower_bound"], 6)
        self.assertEqual(summary["qp_count_unknown_requests"], 2)
        self.assertFalse(summary["qp_counts_complete"])

    def test_previous_failed_record_reconstructs_proposals_and_all_recorded_attempts(self):
        plan = {"error":"unusable", "qps":7, "search_trace":[{"candidate_solves":2}],
                "refinement_work_complete":True,
                "refinement_attempts":[{"qps":3,"work_recorded":True}, {"qps":4,"work_recorded":True}]}
        work = report.qp_accounting(plan, "previous_paces")
        self.assertTrue(work["complete"])
        self.assertEqual(work["total"], 9)
        self.assertEqual(work["candidate"], 2)
        self.assertEqual(work["refinement"], 7)

    def test_worst_order_export_keeps_per_order_tail_and_telemetry_coverage(self):
        records=all_episodes()
        for value in records:
            for plan in value["plans"]:
                plan["wall_ns"]=2_000_000 if value["phase"]=="primary" else 4_000_000
                plan.update(thread_cpu_ns=1_000_000,wall_minus_thread_cpu_ns=plan["wall_ns"]-1_000_000,
                            gc_collection_ns=0,gc_collections=[0,0,0],voluntary_context_switches=0,involuntary_context_switches=0)
        summary=report.worst_order_summary([report.compact(value) for value in records])
        paces=next(row for row in summary if row["mode"]=="paces")
        self.assertEqual(paces["worst_order"],"reverse")
        self.assertEqual(paces["worst_order_wall_p95_ms"],4.)
        self.assertEqual(paces["worst_order_thread_cpu_p95_ms"],1.)
        self.assertEqual(paces["gc_known_requests"],paces["submitted_requests"])
        self.assertEqual(paces["involuntary_switch_requests"],0)

    def test_repeated_input_exports_keep_regressed_pass_and_old_backend_identity(self):
        phases=("primary_1","reverse_1","primary_2","reverse_2","primary_3","reverse_3")
        timing=[]
        def quantile(value):
            return {"count":2,"p50":value,"p95":value,"p99":value,"max":value,"total":2*value}
        for index,phase in enumerate(phases):
            for mode in ("full","paces","previous_paces"):
                value=2. if mode=="full" else 3. if mode=="previous_paces" else (2.2 if index==0 else 1.8)
                timing.append({"order":phase,"mode":mode,"requests":2,"valid_requests":2,
                               "requests_above_50_ms":0,"requests_above_100_ms":0,"gc_known_requests":2,
                               "first_requests":2,"first_requests_above_5_ms":0,"first_wall_ms":quantile(value),
                               "switch_diagnostic_known_requests":2,"involuntary_switch_requests":0,
                               "requests_with_gc":0,"gc_collections_by_generation":[0,0,0],
                               "wall_ms":quantile(value),"thread_cpu_ms":quantile(value-.1),
                               "wall_minus_thread_cpu_ms":quantile(.1),"certificate_ms":quantile(.2),
                               "gc_collection_ms":quantile(0.),"voluntary_context_switches":quantile(0.),
                               "involuntary_context_switches":quantile(0.),"wall_ms_with_involuntary_switch":quantile(0.),
                               "wall_ms_without_involuntary_switch":quantile(value),"components_ms":{}})
        proof={"timing_by_order":timing,"repeat_sensitivity":{"per_pass":[{"pass":phase,"p95_change_percent":10. if i==0 else -10.} for i,phase in enumerate(phases)],
               "wall_p95_improves_every_pass":False,"wall_p95_delta_ci_below_zero_every_pass":False},
               "verified":True,"archived_observations":2,"unique_input_hashes":1,"pairs":8,"expected_pairs":8,
               "conclusive":8,"unresolved":0,"matches":8,"bitwise_matches":8,"source_replay_matches":8,
               "source_replay_bitwise_matches":8,"old_backend_regression_matches":8,"old_backend_regression_bitwise_matches":8,
               "excluded_candidate_checks":40,"excluded_candidate_failures":0,"maximum_positive_bound_excess":0.,"missing_cycles":0}
        proof["previous_paces_repeat_sensitivity"]=copy.deepcopy(proof["repeat_sensitivity"])
        proof["previous_paces_regressed_passes"]=["primary_1"]
        proof["first_tick_by_order"]=[{"order":row["order"],"mode":row["mode"],"requests":2,
            "requests_above_5_ms":0,"wall_ms":row["first_wall_ms"]} for row in timing]
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            result=report.same_input_outputs(proof,out)
            self.assertEqual(result["previous_paces_regressed_passes"],["primary_1"])
            self.assertEqual(len((out/"same_input_first_tick.csv").read_text().splitlines()),19)
            self.assertEqual(len((out/"same_input_previous_repeats.csv").read_text().splitlines()),7)
            self.assertFalse(result["wall_p95_improves_every_pass"])
            self.assertEqual(result["old_backend_regression_bitwise_matches"],8)
            self.assertTrue((out/"compact_tail_figure.pdf").stat().st_size>1000)
            text=(out/"same_input_paper_table.tex").read_text()
            self.assertIn("P1",text);self.assertIn("R2",text)
            self.assertIn("2.20",text)
            self.assertEqual(len((out/"same_input_timing.csv").read_text().splitlines()),19)
            with (out/"same_input_timing.csv").open() as stream:
                exported=list(csv.DictReader(stream))
            self.assertEqual({row["pass"] for row in exported},set(phases))
            self.assertEqual({row["mode"] for row in exported},{"full","paces","previous_paces"})
            self.assertEqual(sum(int(row["first_requests"]) for row in exported),36)
            self.assertTrue(all(float(row["first_wall_ms_max"])>0 for row in exported))
            self.assertIn("unique_input_hashes",(out/"same_input_regression.csv").read_text())
            tail=(out/"same_input_tail_table.tex").read_text()
            self.assertIn("P99 & Max",tail)
            self.assertIn("$>50$ & $>100$",tail)
            self.assertEqual(len((out/"same_input_tail_distribution.csv").read_text().splitlines()),19)

    def test_compact_cost_tail_figure_keeps_all_orders_and_fixed_zero_reference(self):
        records=[]
        for budget in (50,100):
            for value in all_episodes():
                value["budget_ms"]=budget
                records.append(report.compact(value))
        proof={"timing_by_order":[{"order":phase,"mode":mode,"wall_ms":{"p95":value}}
            for phase in ("primary_1","reverse_1","primary_2","reverse_2")
            for mode,value in (("full",4.),("previous_paces",3.),("paces",2.))]}
        costs=report.cost_contrasts(records,count=5)
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            result=report.cost_tail_figure(records,proof,costs,out)
            self.assertEqual(result["timing_passes"],4)
            self.assertEqual(result["cost_points"],12)
            self.assertEqual(result["width_inches"],3.5)
            self.assertTrue((out/"compact_cost_tail_figure.pdf").stat().st_size>1000)
            self.assertTrue((out/"compact_cost_tail_figure.png").stat().st_size>1000)

    def test_extreme_failed_request_is_visible_in_all_request_publication(self):
        value=episode()
        value["plans"] *= 5
        value["plans"] = [copy.deepcopy(plan) for plan in value["plans"]]
        value["plans"][-1].update(wall_ns=120_000_000,error="failure",delivery_status="error")
        result=report.aggregate([report.compact(value)])
        self.assertEqual(result["requests_p95_ms"],10.)
        self.assertAlmostEqual(result["requests_p99_ms"],11.1)
        self.assertEqual(result["requests_max_ms"],120.)
        self.assertEqual(result["requests_above_50_ms"],1)
        self.assertEqual(result["requests_above_100_ms"],1)
        self.assertEqual(result["invalid"],1)
        self.assertEqual(result["request_latency_known_count"],100)
        self.assertEqual(result["gc_known_requests"],0)  # absent is unknown, not a zero-GC observation


    def test_scheduled_first_queue_is_not_reported_as_actually_installed(self):
        value=episode(complete=False)
        value["plans"][0].update(wall_ns=6_000_000,scheduled_install_tick=2)
        value["installed"]=[]
        result=report.aggregate([report.compact(value)])
        self.assertEqual(result["first_requests_above_5_ms"],1)
        self.assertEqual(result["first_scheduled_requests"],1)
        self.assertEqual(result["first_installed_requests"],0)
        self.assertEqual(result["first_install_delay_ticks"],{})
        self.assertEqual(result["first_scheduled_install_delay_ticks"],{"2":1})
        event=report.compact(value)["installation_events"][0]
        self.assertEqual(event["scheduled_install_tick"],2)
        self.assertIsNone(event["actual_install_tick"])

    def test_missing_first_cycle_is_not_replaced_by_first_usable_request(self):
        value=episode();value["plans"]=value["plans"][1:]
        for plan in value["plans"]: plan["cycle"]=1;plan["release_tick"]=40
        row=report.compact(value)
        self.assertFalse(row["first_request_known"])
        self.assertIsNone(row["first_ms"])
        result=report.aggregate([row])
        self.assertEqual(result["first_request_unknown_count"],1)
        self.assertIsNone(result["first_request_p95_ms"])



if __name__ == "__main__":
    unittest.main()
