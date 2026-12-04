"""Post-hoc presentation guards; all fixtures are synthetic and disposable."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from figure_source.publication import scout_fixed_mpc as figure


def fixture(phase="measured"):
    groups, episodes = [], []
    axes = figure.GROUPS if phase == "measured" else (("primary", 0),)
    for order, budget in axes:
        for m, method in enumerate(figure.METHODS):
            group = dict(phase=phase, order=order, budget_ms=budget, method=method,
                episodes=48, successes=48-m, success_rate=(48-m)/48, completed=48, incomplete=0,
                scheduled_releases=1920, useful_deliveries=1900-m, effective_delivery_rate=(1900-m)/1920,
                attempted_requests=1920, late=20+m, busy=0, error=0, unreleased=0,
                mean_restricted_settle_s=4.+m*.1, latency_p50_ms=1.+m,
                latency_p95_ms=2.+m, latency_max_ms=10.+m, cpu_p95_ms=1.5+m,
                mean_recorded_execution_cost=3.+m*.2, mean_execution_cost=3.+m*.2,
                mean_position_m=.01, mean_heading_rad=.02, applied_command_excess=0.,
                max_wheel_speed_excess=.02, max_wheel_acceleration_excess=.1,
                execution_cost_penalized=False)
            groups.append(group)
            for i in range(48):
                episodes.append(dict(phase=phase, order=order, budget_ms=budget, method=method,
                    case_id=f"synthetic-{i}", stratum=f"synthetic-{i%12}", distance="near" if i<24 else "far",
                    side="left" if i%2==0 else "right", speed_mps=.2*(i%3), completed=True,
                    success=i < 48-m, restricted_settle_s=4. if i < 48-m else 8.,
                    execution_cost=3.+m*.2))
    return dict(groups=groups, per_episode=episodes)


def audit_fixture():
    plan=dict(T=2,J=1.,qps=1,queue=[[.2,.3],[0.,0.]])
    matched=dict(status="matched_plans",passed=True,archive_return_equal=True,
        checks={"full_paces_horizon":True,"full_paces_objective":True,"full_paces_complete_queue":True},
        full=plan | dict(qps=3),paces=plan,fixed=plan,fixed_reference=plan,
        full_candidate_costs={"1":2.,"2":1.,"3":3.},
        screen_audit=dict(lower_scores_checked=3,evaluated_candidates=1,skipped_candidates=2,
            maximum_positive_scaled_bound_excess=0.,horizons=[dict(horizon=i,visited=i==2,
                bound_valid=True,exclusion_valid=True,candidate_matches=True) for i in (1,2,3)]),
        full_paces_queue_max_error=0.,fixed_reference_queue_max_error=0.)
    unresolved=dict(status="matching_unresolved",passed=True,archive_return_equal=True,method="full",
        checks={"all_calls_unresolved":True,"failure_status_identity":True},
        **{m:dict(error="synthetic error",error_type="synthetic.Type")
           for m in (*figure.METHODS,"fixed_reference")})
    return [deepcopy(matched | dict(method=m)) for m in figure.METHODS]+[unresolved]


def write_audit_fixture(directory,rows):
    path=Path(directory)/"same_input.jsonl.gz"
    with gzip.open(path,"wt") as stream:
        for row in rows:
            stream.write(json.dumps(row)+"\n")
    statuses={}
    for row in rows:
        statuses[row["status"]]=statuses.get(row["status"],0)+1
    return dict(passed=True,failures=[],audited_requests=len(rows),status_counts=statuses,
                audit_sha256=figure.digest(path),archive_sha256="synthetic-not-a-result")


class PublicationTests(unittest.TestCase):
    def test_resource_scope_cannot_turn_shared_timing_into_exclusive_timing(self):
        meta=dict(resource_scope="Operator-authorized shared host; competing tasks present; single CPU affinity; no exclusive-host timing claim",
                  shared_host_declaration=True,idle_declaration=False)
        description=figure.resource_description(meta)
        self.assertEqual(description["scope"],meta["resource_scope"])
        self.assertIn("Shared host",description["plot_note"])
        for bad in ({},meta | dict(idle_declaration=True),meta | dict(resource_scope="Exclusive host")):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                figure.resource_description(bad)

    def test_relocated_archive_resolves_development_under_study_root(self):
        from experiments.scout_fixed_mpc import run
        with patch.object(run,"load_archive",side_effect=ValueError("stop after path capture")) as load:
            with self.assertRaisesRegex(ValueError,"path capture"):
                figure.load_phase(Path("/relocated/study"),"measured",Path("inputs.json"),Path("registration.json"))
        self.assertEqual(load.call_args.args[-1],Path("/relocated/study/development"))

    def test_all_orders_budgets_and_three_methods_are_exported(self):
        rows=figure.rows_from_report(fixture())
        self.assertEqual(len(rows),12)
        self.assertEqual({(r["order"],r["budget_ms"]) for r in rows},set(figure.GROUPS))
        self.assertEqual(len(figure.rows_from_report(fixture("immediate"),"immediate")),3)

    def test_reduced_and_duplicate_censuses_fail(self):
        for kind in ("group","duplicate","episode","denominator","outcome"):
            report=fixture()
            if kind=="group": report["groups"].pop()
            elif kind=="duplicate": report["groups"][-1]=deepcopy(report["groups"][0])
            elif kind=="episode": report["per_episode"].pop()
            elif kind=="denominator": report["groups"][0]["scheduled_releases"]=1900
            else: report["groups"][0]["late"]-=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                figure.rows_from_report(report)

    def test_incomplete_cost_never_becomes_a_favorable_finite_mean(self):
        report=fixture()
        report["groups"][0].update(incomplete=1,completed=47,mean_execution_cost=None,
                                    execution_cost_penalized=True)
        rows=figure.rows_from_report(report)
        self.assertIsNone(rows[0]["mean_execution_cost"])
        report["groups"][0]["mean_execution_cost"]=1.
        with self.assertRaises(ValueError): figure.rows_from_report(report)

    def test_pairing_keeps_failed_starts_and_separate_orders(self):
        report=fixture()
        cases={r["case_id"]:dict(r) for r in report["per_episode"]}
        rows=figure.paired_rows(report,cases)
        self.assertEqual(len(rows),384)
        self.assertEqual({r["order"] for r in rows},{"primary","reverse"})
        failed=[r for r in rows if not r["reference_success"]]
        self.assertTrue(failed)
        victim=next(r for r in report["per_episode"] if r["method"]=="fixed")
        victim["completed"]=False
        pairs=figure.paired_rows(report,cases)
        self.assertTrue(any(not r["both_complete"] and r["execution_cost_difference"] is None for r in pairs))

    def test_pairing_separates_registered_initial_speed_from_terminal_speed(self):
        report=fixture()
        cases={r["case_id"]:dict(r) for r in report["per_episode"]}
        for i,row in enumerate(report["per_episode"]):
            row["speed_mps"]=i*.00001
        pairs=figure.paired_rows(report,cases)
        self.assertTrue(any(r["paces_terminal_speed_mps"]!=r["reference_terminal_speed_mps"] for r in pairs))
        self.assertTrue(all(r["initial_speed_mps"]==cases[r["case_id"]]["speed_mps"] for r in pairs))
        report["per_episode"][0]["stratum"]="wrong-stratum"
        with self.assertRaises(ValueError):
            figure.paired_rows(report,cases)

    def test_png_and_latex_are_temporary_and_contain_every_group(self):
        rows=figure.rows_from_report(fixture())
        with TemporaryDirectory(prefix="paces-synthetic-figure-") as directory:
            out=Path(directory)
            figure.render_main(rows,out,formats=("png",),resource_note="Shared host; competing tasks present; single CPU affinity.")
            figure.write_table(rows,out,24)
            self.assertTrue((out/(figure.STEM+".png")).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            text=(out/"paper_table.tex").read_text()
            self.assertIn("$N=24$",text)
            self.assertEqual(sum(text.count(label+" &") for label in figure.LABELS.values()),12)

    def test_compact_matrix_preserves_each_cell_and_refuses_partial_results(self):
        rows=figure.rows_from_report(fixture())
        for i,row in enumerate(rows):
            row["latency_p95_ms"]=10.+i*.125
            row["successes"]=36+i
        latency,success=figure.compact_cells(rows)
        for m in range(3):
            for g in range(4):
                row=rows[3*g+m]
                self.assertEqual(latency[m][g],f"{row['latency_p95_ms']:.2f}")
                self.assertEqual(success[m][g],str(row["successes"]))
        for bad in (rows[:-1],rows[:-1]+[rows[0]]):
            with self.assertRaises(ValueError): figure.compact_cells(bad)

    def test_compact_output_keeps_old_illustration_distinct_and_shared_scope(self):
        rows=figure.rows_from_report(fixture())
        with TemporaryDirectory(prefix="paces-synthetic-compact-") as directory:
            out=Path(directory)
            figure.render_compact(rows,out,formats=("png",))
            figure.write_compact_figure(out,24,"Shared host; competing tasks present; single CPU affinity.")
            self.assertTrue((out/(figure.COMPACT_STEM+".png")).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            text=(out/"paper_compact_figure.tex").read_text()
            self.assertIn("figures/scout_return_course.pdf",text)
            self.assertIn("Earlier return course",text)
            self.assertIn("Shared host; competing tasks present",text)
            self.assertIn("48 held-out starts per group",text)
            self.assertIn("$N=24$",text)

    def test_streamed_candidate_work_retains_unresolved_without_counting_equal_plans(self):
        with TemporaryDirectory(prefix="paces-synthetic-audit-") as directory:
            identity=write_audit_fixture(directory,audit_fixture())
            work=figure.summarize_identity(directory,identity)
            self.assertEqual(work["audited_requests"],4)
            self.assertEqual(work["matched_plans"],3)
            self.assertEqual(work["matching_unresolved"],1)
            self.assertEqual(work["source_method_counts"],dict(full=2,paces=1,fixed=1))
            self.assertEqual(work["candidate_solves"],dict(full=9,paces=3,fixed=3,fixed_reference=3))
            self.assertEqual(work["lower_scores_checked"],9)
            self.assertEqual(work["skipped_candidates"],6)
            self.assertEqual(work["full_paces_queue_max_error"],0.)
            self.assertEqual(work["checks"]["full_paces_complete_queue"],3)
            self.assertEqual(work["unresolved_requests_with_unrecorded_solve_work"],1)

    def test_unresolved_only_has_no_queue_identity_or_savings_percentage(self):
        with TemporaryDirectory(prefix="paces-synthetic-audit-") as directory:
            identity=write_audit_fixture(directory,audit_fixture()[-1:])
            work=figure.summarize_identity(directory,identity)
            self.assertEqual(work["matched_plans"],0)
            self.assertIsNone(work["full_paces_queue_max_error"])
            self.assertIsNone(work["candidate_solve_saving_percent"])

    def test_streamed_work_rejects_count_hash_screen_and_false_plan_claims(self):
        for corruption in ("count","status","hash","qps","excluded","unresolved_queue","queue"):
            with self.subTest(corruption=corruption),TemporaryDirectory(prefix="paces-synthetic-audit-") as directory:
                rows=audit_fixture()
                if corruption=="qps": rows[0]["paces"]["qps"]=2
                elif corruption=="excluded": rows[0]["screen_audit"]["skipped_candidates"]=1
                elif corruption=="unresolved_queue": rows[-1]["full"]["queue"]=[]
                elif corruption=="queue": rows[0]["paces"]=rows[0]["paces"] | dict(queue=[[.3,.3],[0.,0.]])
                identity=write_audit_fixture(directory,rows)
                if corruption=="count": identity["audited_requests"]-=1
                elif corruption=="status": identity["status_counts"]={"matched_plans":4}
                elif corruption=="hash": identity["audit_sha256"]="incorrect"
                with self.assertRaises(ValueError): figure.summarize_identity(directory,identity)


if __name__=="__main__":
    unittest.main()
