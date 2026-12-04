"""Complete populations, failed returns, actual installation and cost coverage."""
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.certificate_closed_loop import report,figure
from experiments.first_tick import report as original
from tests.test_first_tick_report import episode as previous_episode


def episode(mode="paces",complete=True,install_tick=1):
    value=previous_episode(mode=mode,complete=complete)
    value["cohort"]="retained"
    for i,p in enumerate(value["plans"]):
        p.update(cycle=i,release_tick=i*40,scheduled_install_tick=i*40+install_tick)
    value["installed"]=[{"cycle":i,"tick":i*40+install_tick} for i in range(len(value["plans"]))]
    return value


def metrics():
    groups=[]
    for phase,budget in report.GROUPS:
        methods={}
        for mode in report.MODES:
            methods[mode]={"statistics":{"episodes":48,"scheduled":960,"submitted":960,
                "requests_p95_ms":20. if mode=="paces" else 10.,"first_request_p95_ms":21.,
                "effective_delivery_percent":90. if mode=="paces" else 100.},
                "physical_checks":{"episodes":48,"successes":46 if mode=="paces" else 48,
                    "first_tick":0 if mode=="paces" else 48,"raw_violations":0,"raw_unknown_requests":0,
                    "material_raw_violations":0,"applied_violations":0,"ground_contacts":0,
                    "native_converged":955,"full_duration_cost_sum":10.,"completed":48},
                "cost_vs_fixed":{"paired_complete_cost_cases":48,"incomplete_cost_exclusions":0,
                    "paired_sum_cost_change_percent":3. if mode=="paces" else 0.,
                    "paired_sum_cost_change_percent_low":1. if mode=="paces" else 0.,
                    "paired_sum_cost_change_percent_high":5. if mode=="paces" else 0.}}
        groups.append({"phase":phase,"budget_ms":budget,"methods":methods})
    return {"measured_groups":groups}


class ClosedLoopReportTests(unittest.TestCase):
    def test_statistics_reuse_original_estimators_and_1000_draws(self):
        self.assertIs(report.compact,original.compact)
        self.assertIs(report.grouped,original.grouped)
        self.assertIs(report.paired,original.paired)
        self.assertIs(report.cost_contrasts,original.cost_contrasts)
        self.assertEqual(report.COUNT,1000)

    def test_early_exit_keeps_scheduled_denominator_and_censored_cost(self):
        value=episode(complete=False)
        self.assertEqual(report.check_releases(value),{"scheduled":20,"observed":1,"unobserved_after_exit":19})
        result=report.strict_groups(report.grouped([report.compact(value)],all_conditions=True),"measured")[0]
        self.assertEqual(result["scheduled"],20)
        self.assertEqual(result["unobserved_after_exit"],19)
        self.assertEqual(result["successes"],0)
        self.assertEqual(result["ground_contacts"],1)
        self.assertEqual(result["incomplete_episodes"],1)
        self.assertIsNone(result["full_duration_cost_sum"])
        self.assertEqual(result["effective_delivery_percent"],5.)

    def test_missing_or_duplicate_releases_are_rejected_unless_real_exit(self):
        good=episode();report.check_releases(good)
        bad=deepcopy(good);bad["plans"].pop()
        with self.assertRaisesRegex(ValueError,"Missing releases"):report.check_releases(bad)
        bad=deepcopy(good);bad["plans"][3]["cycle"]=2
        with self.assertRaisesRegex(ValueError,"missing or duplicated"):report.check_releases(bad)
        bad=deepcopy(good);bad["plans"][0]["error"]="solver failed"
        with self.assertRaisesRegex(ValueError,"effective delivery"):report.check_releases(bad)

    def test_first_tick_uses_actual_installation_not_latency(self):
        value=episode(install_tick=3)
        value["plans"][0]["wall_ns"]=2_000_000
        result=report.strict_groups(report.grouped([report.compact(value)],all_conditions=True),"measured")[0]
        self.assertEqual(result["first_tick"],0)
        self.assertEqual(result["first_install_ticks"],{"3":1})
        self.assertEqual(result["first_tick_scope"],"actual installation by 5 ms")
        immediate=episode(install_tick=0)
        result=report.strict_groups(report.grouped([report.compact(immediate)],all_conditions=True),"immediate")[0]
        self.assertEqual(result["first_tick_scope"],"immediate zero-delay control")

    def test_error_latency_and_unknown_raw_counts_are_not_removed(self):
        value=episode();value["plans"][-1]={"cycle":19,"release_tick":760,
            "delivery_status":"error","error":"unresolved upper","wall_ns":100_000_000}
        report.check_releases(value)
        row=report.compact(value);actual=report.grouped([row],all_conditions=True)[0]
        self.assertEqual(actual["submitted"],20)
        self.assertEqual(actual["invalid"],1)
        self.assertEqual(actual["requests_max_ms"],100.)
        self.assertEqual(actual["scheduled"],20)
        quality=report.strict_groups([actual],"measured")[0]
        self.assertIsNone(quality["raw_violations"])
        self.assertEqual(quality["raw_unknown_requests"],1)
        self.assertEqual(quality["native_converged"],19)

    def test_incomplete_short_cost_cannot_create_improvement(self):
        a,b=[],[]
        for start,complete in (("one",True),("two",False)):
            left=episode(complete=complete);right=episode("fixed_refined")
            for e in (left,right):e.update(start_id=start,case_id=start+"_nominal")
            left["observed_cost"]=110. if complete else .00001
            right["observed_cost"]=100.
            a.append(report.compact(left));b.append(report.compact(right))
        result=original.cost_pair_summary(a,b,"strict-closed-loop-test",count=1000)
        self.assertEqual(result["paired_complete_cost_cases"],1)
        self.assertEqual(result["incomplete_cost_exclusions"],1)
        self.assertAlmostEqual(result["paired_sum_cost_change_percent"],10.)
        self.assertGreater(result["cost_bootstrap_empty_draws"],0)

    def test_figure_retains_regressions_missing_cost_and_all_arms(self):
        value=metrics();rows=figure.rows_from_metrics(value)
        self.assertEqual(len(rows),16)
        bad=[r for r in rows if r["mode"]=="paces"]
        self.assertTrue(all(r["request_p95_ms"]==20. and r["successes"]==46 and r["cost_change_percent_vs_fixed"]==3. for r in bad))
        cost=value["measured_groups"][0]["methods"]["paces"]["cost_vs_fixed"]
        cost.update(paired_complete_cost_cases=0,incomplete_cost_exclusions=48,
            paired_sum_cost_change_percent=None,paired_sum_cost_change_percent_low=None,paired_sum_cost_change_percent_high=None)
        rows=figure.rows_from_metrics(value)
        self.assertEqual(len(rows),16)
        missing=next(r for r in rows if r["phase"]=="primary" and r["budget_ms"]==50 and r["mode"]=="paces")
        self.assertIsNone(missing["cost_change_percent_vs_fixed"])
        value["measured_groups"].pop()
        with self.assertRaisesRegex(ValueError,"Every measured"):figure.rows_from_metrics(value)

    def test_archive_requires_hashes_counts_and_safe_relative_paths(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root=Path(directory);path=root/"episodes-000.jsonl.gz"
            with gzip.open(path,"wt") as stream:stream.write(json.dumps(episode())+"\n")
            manifest={"archives":[{"file":path.name,"sha256":report.digest(path),"episodes":1}],
                "episodes":1,"expected_episodes":1}
            report.write(root/"manifest.json",manifest)
            self.assertEqual(len(list(report.archive_rows(root))),1)
            manifest["archives"][0]["episodes"]=2;report.write(root/"manifest.json",manifest)
            with self.assertRaisesRegex(ValueError,"shard episode count"):list(report.archive_rows(root))
            with self.assertRaisesRegex(ValueError,"leaves"):report.child(root,"../outside.json")

    def test_rendering_does_not_clip_a_slower_later_method(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            with patch.dict(os.environ,{"MPLCONFIGDIR":directory,"TMPDIR":directory}):
                limits=figure.draw(figure.rows_from_metrics(metrics()),Path(directory)/"synthetic-test-only",paper=True)
            self.assertLessEqual(limits["axis_limits"]["latency"][0],0.)
            self.assertGreater(limits["axis_limits"]["latency"][1],20.)
            self.assertEqual(limits["size_inches"],[7.15,2.15])
            self.assertTrue((Path(directory)/"synthetic-test-only.pdf").is_file())

    def test_identity_gate_is_independent_of_performance(self):
        identity={"independently_reconstructed":True,"summary":{"verified":True,"protocol_complete":True,
            "observations":144,"comparison_groups":864,"returns":2592,"p95_improved":False}}
        self.assertTrue(report.identity_ready(identity))
        for field in ("observations","comparison_groups","returns"):
            broken=deepcopy(identity);broken["summary"][field]-=1
            self.assertFalse(report.identity_ready(broken))
        self.assertFalse(report.identity_ready(None))

    def test_paper_table_keeps_all_arms_and_primary_reverse_separate(self):
        rows=[]
        for phase,budget in report.GROUPS:
            for mode in report.MODES:
                rows.append({"phase":phase,"budget_ms":budget,"mode":mode,
                    "episodes":48,"scheduled":960,"p95_ms":10.12 if phase=="primary" else 11.34,
                    "successes":47 if phase=="primary" else 46,
                    "effective_delivery_percent":98.12 if phase=="primary" else 97.34})
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            report.paper_table({"strict_groups":rows},directory)
            text=(Path(directory)/"paper_table.tex").read_text()
            numeric=[line for line in text.splitlines() if line.startswith(("50 &","100 &"))]
            self.assertEqual(len(numeric),8)
            self.assertTrue(all("10.12/11.34 & 47/46 & 98.1/97.3" in line for line in numeric))
            for label in ("Full","Cached PACES","PACES","Fixed SQP"):
                self.assertEqual(sum(f" & {label} & " in line for line in numeric),2)
            rows[0]["episodes"]=47
            with self.assertRaisesRegex(ValueError,"all 48 episodes"):
                report.paper_table({"strict_groups":rows},directory)

    def test_supplemental_route_can_be_closed_and_never_waives_reconstruction(self):
        with patch.object(report,"SUPPLEMENTAL_PUBLICATION_ENABLED",False):
            with self.assertRaisesRegex(ValueError,"publication review is pending"):
                report.supplemental_evidence(Path("data"),Path("supplemental"),Path("hop"),{})
        # Flipping a flag is insufficient: evidence must be independently rebuilt.
        with patch.object(report,"SUPPLEMENTAL_PUBLICATION_ENABLED",True):
            with self.assertRaisesRegex(ValueError,"--hop is required"):
                report.supplemental_evidence(Path("data"),Path("supplemental"),None,{})

    def test_supplemental_summary_cannot_hide_missing_checks_or_failed_legacy(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root=Path(directory);report.write(root/"registration.json",{"retained":True})
            legacy={"validation_sha256":"original-failure","verified":False}
            proof={"verified":True,"complete_physical_validation":True,
                "checks":{"independent_queue":True,"physical":True},
                "original_registration_sha256":report.digest(root/"registration.json"),
                "legacy_validation_sha256":"original-failure","legacy_validation_verified":False,
                "supplemental_source_hashes":{"experiments/certificate_closed_loop/report.py":report.digest(report.__file__)},
                "cohorts":{kind:{"verified":True,
                    "census":{"complete":True,"episodes":n,"scheduled_releases":20*n},
                    "workers":dict.fromkeys(report.MODES,True),
                    "physical_replay":{"verified":True,"complete":True,"episodes":n}}
                    for kind,n in report.COUNTS.items()}}
            report.check_supplemental_summary(root,proof,legacy)
            for changed,pattern in (({"checks":{}},"Complete supplemental"),
                    ({"legacy_validation_verified":True},"failed verdict binding"),
                    ({"cohorts":{"immediate":proof["cohorts"]["immediate"]}},"cohort census"),
                    ({"supplemental_source_hashes":{}},"source binding")):
                with self.assertRaisesRegex(ValueError,pattern):
                    report.check_supplemental_summary(root,proof|changed,legacy)
            broken=deepcopy(proof);broken["cohorts"]["measured"]["physical_replay"]["verified"]=False
            with self.assertRaisesRegex(ValueError,"complete replay"):
                report.check_supplemental_summary(root,broken,legacy)

    def test_original_failed_verdict_and_absent_proof_are_preserved(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root=Path(directory);(root/"immediate").mkdir();(root/"measured").mkdir()
            failed={"verified":False,"complete_physical_validation":False,"cohorts":{
                "immediate":{"verified":True},"measured":{"verified":False,"error":"forecast mismatch"}}}
            report.write(root/"validation.json",failed)
            report.write(root/"immediate"/"verification.json",{"verified":True,"complete":True})
            original=report.digest(root/"validation.json")
            evidence=report.legacy_evidence(root,failed)
            self.assertIs(evidence["verified"],False)
            self.assertEqual(evidence["summary"],failed)
            self.assertTrue(evidence["proofs"]["immediate"]["present"])
            self.assertEqual(evidence["proofs"]["measured"],{"present":False})
            self.assertEqual(report.digest(root/"validation.json"),original)
            self.assertFalse((root/"measured"/"verification.json").exists())


if __name__=="__main__":unittest.main()
