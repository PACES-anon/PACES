"""Registration/admission tests; captured records are never new measurements."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.certificate_budget import inputs, run


@lru_cache(maxsize=1)
def captured():
    with gzip.open(run.ROOT/"experiments/certificate_reuse/rental_retest/evidence/data/pairs.jsonl.gz", "rt") as stream:
        return json.loads(next(stream))


def archive(path):
    sample = run.old.frozen_samples()[0]
    state = {a: {"options": {"dummy": True}, "runtime": {"identity": "test", "process_id": i},
                 "affinity": [23], "gc_enabled": True, "gc_threshold": [700, 10, 10]}
             for i, a in enumerate(run.ARMS)}
    for name, value in (("inputs.json", [sample]), ("selection.json", {}),
                        ("setup.json", state), ("closed.json", state),
                        ("input_registration.json", {"synthetic_test_only": True})):
        run.write(path/name, value)
    run.write(path/"candidate_manifest.json", {"sources": {}, "selection_sha256": run.digest(path/"selection.json")})
    run.write(path/"registration.json", {"passes": 1, "sources": {}, "input_indices": [0],
        "inputs_sha256": run.digest(path/"inputs.json"),
        "candidate_manifest_sha256": run.digest(path/"candidate_manifest.json"),
        "input_registration_sha256": run.digest(path/"input_registration.json"),
        "selection_sha256": run.digest(path/"selection.json"), "affinity": [23],
        "scope": "Synthetic test fixture using old captured outputs; no new evidence"})
    old = captured()
    row = {"pass": 0, "fixture": 0, "order": list(next(run.schedule(1, 1))[2]),
           "input_sha256": sample["input_sha256"],
           "outputs": {a: deepcopy(old["outputs"]["full" if a == "full" else "paces"]) for a in run.ARMS}}
    for arm in ("budget", "combined"):
        trace = row["outputs"][arm]["search_trace"][0]
        trace["certificate_components_ns"]["scheduling_ns"] = 0
        spent = sum(trace["certificate_components_ns"][n] for n in
                    ("witness_generation_ns", "dual_validation_ns", "face_generation_ns"))
        trace["certification_scheduler"] = {"enabled": True, "optional_spent_ns": spent,
            "budget_ns": spent*(len(trace["excluded"])+1), "initial_budget_ns": spent,
            "earned_budget_ns": spent*len(trace["excluded"]), "bootstrap_ns": 0,
            "validation_credit_ns": spent, "estimated_candidate_ns": spent, "budget_fraction": .1,
            "max_atomic_optional_ns": spent, "budget_check_overshoot_ns": 0,
            "initial_free_targets": 6, "face_estimates": []}
        if trace["certificate_work"]["face_witness_passes"]:
            trace["certification_scheduler"]["face_estimates"] = [{
                "targets": [60], "target_count": 1, "initial_free_targets": 6,
                "bootstrap_ns": 0, "estimated_ns": 0, "remaining_budget_ns": spent,
                "admitted": True, "reason": None}]
    store_row(path, row)
    return row


def store_row(path, row):
    with gzip.open(path/"pairs.jsonl.gz", "wt") as stream:
        stream.write(json.dumps(row)+"\n")


class CertificateBudgetInputTests(unittest.TestCase):
    def test_retained_inputs_unchanged_and_prospective_unique_outcome_blind(self):
        values = inputs.samples()
        self.assertEqual(values[:144], run.old.frozen_samples())
        self.assertEqual(values, inputs.samples())
        self.assertEqual(Counter(inputs.cohort(s) for s in values), {
            "retained_cold": 48, "retained_warm": 96, "prospective_cold": 48})
        self.assertEqual(len({s["input_sha256"] for s in values[144:]}), 48)
        self.assertTrue(all(run.old.input_hash(s) == s["input_sha256"] for s in values))
        old = [s["state"] for s in values[:144] if s["previous_controls"] is None]
        self.assertTrue(all(min(x[j] for x in old) <= s["state"][j] <= max(x[j] for x in old)
                            for s in values[144:] for j in range(12)))

    def test_input_registration_cannot_be_silently_overwritten_or_mutated(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            inputs.prepare(path)
            self.assertEqual(inputs.check(path), inputs.samples())
            with self.assertRaises(FileExistsError):
                inputs.prepare(path)
            value = run.read(path/"inputs.json")
            value[-1]["state"][0] += .01
            run.write(path/"inputs.json", value)
            with self.assertRaises(ValueError):
                inputs.check(path)

    def test_arm_order_rotates_and_reverses_without_omissions(self):
        rows = list(run.schedule(192, 6))
        self.assertEqual(len(rows), 1152)
        self.assertEqual(len({(p, i) for p, i, _ in rows}), 1152)
        self.assertTrue(all(set(order) == set(run.ARMS) for _, _, order in rows))
        counts = Counter((arm, slot) for _, _, order in rows for slot, arm in enumerate(order))
        self.assertLessEqual(max(counts.values())-min(counts.values()), 2)


class CertificateBudgetAuditTests(unittest.TestCase):
    def test_captured_reference_decisions_pass_without_requiring_identical_pruning(self):
        row = captured()
        self.assertTrue(run.audit_trace(row["outputs"]["full"], row["outputs"]["full"], "full")["passed"])
        self.assertTrue(run.audit_trace(row["outputs"]["paces"], row["outputs"]["full"], "paces")["passed"])

    def test_strict_exclusion_and_timer_partition_reject_tampering(self):
        row = deepcopy(captured())
        full, paces = row["outputs"]["full"], row["outputs"]["paces"]
        e = next(iter(paces["search_trace"][0]["excluded"].values()))
        e["lower"] = e["upper"]
        self.assertFalse(run.audit_trace(paces, full, "paces")["checks"]["strict_exclusions"])
        paces = deepcopy(captured()["outputs"]["paces"])
        paces["wall_ns"] = 1
        self.assertFalse(run.audit_trace(paces, full, "paces")["checks"]["timer_nesting"])

    def test_smoke_report_is_read_only_and_never_formal_census(self):
        with TemporaryDirectory() as temp, patch.object(run, "source_map", return_value={}):
            path = Path(temp)
            archive(path)
            before = {p.name: run.digest(p) for p in path.iterdir()}
            value = run.report(path, save=False)
            self.assertTrue(value["verified"], value["checks"])
            self.assertFalse(value["protocol_complete"])
            self.assertEqual(before, {p.name: run.digest(p) for p in path.iterdir()})

    def test_complete_sequence_corruption_and_invalid_returns_remain_in_counts(self):
        with TemporaryDirectory() as temp, patch.object(run, "source_map", return_value={}):
            path = Path(temp)
            row = archive(path)
            row["outputs"]["combined"]["queue"][-1][0] += .01
            row["outputs"]["combined"]["converged"] = False
            store_row(path, row)
            value = run.report(path, save=False)
            self.assertFalse(value["checks"]["all_decisions_bitwise"])
            group = next(g for g in value["aggregate"] if g["arm"] == "combined" and g["cohort"] == "all")
            self.assertEqual(group["count"], 1)
            self.assertEqual(group["invalid_returns"], 1)
            self.assertEqual(group["valid_by_deadline"], {"50": 0, "100": 0})

    def test_error_before_search_keeps_invalid_return_and_denominator(self):
        with TemporaryDirectory() as temp, patch.object(run, "source_map", return_value={}):
            path = Path(temp)
            row = archive(path)
            row["outputs"]["combined"]["search_trace"] = []
            row["outputs"]["combined"]["error"] = "synthetic unresolved QP"
            store_row(path, row)
            value = run.report(path, save=False)
            self.assertFalse(value["verified"])
            group = next(g for g in value["aggregate"] if g["arm"] == "combined" and g["cohort"] == "all")
            self.assertEqual(group["count"], 1)
            self.assertEqual(group["invalid_returns"], 1)

    def test_bootstrap_credit_and_earned_budget_are_audited(self):
        with TemporaryDirectory() as temp:
            row = archive(Path(temp))
            plan = row["outputs"]["combined"]
            plan["search_trace"][0]["certification_scheduler"]["bootstrap_ns"] += 1
            checked = run.audit_trace(plan, row["outputs"]["full"], "combined")
            self.assertFalse(checked["checks"]["scheduler_bootstrap_sum"])

    def test_face_forecast_is_bound_to_bootstrap_and_actual_admission(self):
        with TemporaryDirectory() as temp:
            row = archive(Path(temp))
            plan = row["outputs"]["combined"]
            estimates = plan["search_trace"][0]["certification_scheduler"]["face_estimates"]
            self.assertTrue(estimates)
            estimates[0]["estimated_ns"] += 1
            checked = run.audit_trace(plan, row["outputs"]["full"], "combined")
            self.assertFalse(checked["checks"]["scheduler_face_estimate_formula"])

    def test_sharded_archive_binds_every_pass_and_rejects_missing_extra_mixed(self):
        with TemporaryDirectory() as temp, patch.object(run, "source_map", return_value={}):
            path = Path(temp)
            archive(path)
            single_sha = run.raw_identity(path)[1]
            self.assertEqual(single_sha, run.digest(path/"pairs.jsonl.gz"))
            (path/"pairs.jsonl.gz").rename(path/"pairs-000.jsonl.gz")
            reg = run.read(path/"registration.json")
            reg["raw_layout"] = "per_pass"
            run.write(path/"registration.json", reg)
            self.assertTrue(run.report(path, save=False)["verified"])
            self.assertEqual(set(run.raw_identity(path)[0]), {"pairs-000.jsonl.gz"})
            self.assertNotEqual(run.raw_identity(path)[1], single_sha)
            (path/"pairs-001.jsonl.gz").write_bytes(b"extra")
            with self.assertRaisesRegex(ValueError, "Missing or extra"):
                run.raw_paths(path)
            (path/"pairs-001.jsonl.gz").unlink()
            (path/"pairs.jsonl.gz").write_bytes(b"mixed")
            with self.assertRaisesRegex(ValueError, "Mixed"):
                run.raw_paths(path)
            (path/"pairs.jsonl.gz").unlink()
            (path/"pairs-000.jsonl.gz").unlink()
            with self.assertRaisesRegex(ValueError, "Missing or extra"):
                run.raw_paths(path)


if __name__ == "__main__":
    unittest.main()
