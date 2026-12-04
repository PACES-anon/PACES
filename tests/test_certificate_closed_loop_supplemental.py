"""Additive replay integrity tests; test fixtures are not experiment evidence."""
from copy import deepcopy
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from experiments.certificate_closed_loop import supplemental as audit


def tiny_verifier(hop, data):
    """Synthetic verifier probes the private wrapper, not real plant accuracy."""
    count = requests = 0
    for episode in frozen.archive_rows(data):
        for plan in episode["plans"]:
            state = np.asarray(plan["state"], float)
            check_queue(state, plan, episode["mode"])
            requests += 1
        count += 1
    value = {"verified": True, "complete": True, "episodes": count, "requests": requests}
    write(Path(data)/"verification.json", value)
    return value


def episodes():
    return [{"kind": "measured", "case_id": "test-only", "start_id": "synthetic", "condition": "nominal",
             "phase": "primary", "mode": "paces", "budget_ms": 50,
             "plans": [{"state": [0.0]*12, "cycle": i, "delivery_status": "error" if i == 1 else "on_time",
                        "T": 30, "test_only": True} for i in range(3)]}]


def verdict(native, state, plan, mode):
    failed = plan["cycle"] == 1
    return {"verified": not failed, "checks": {"synthetic_check": not failed},
            "errors": [{"error": "test-only failure"}] if failed else [],
            "failed_planner_return": failed, "transitions_checked": 0 if failed else 30,
            "legacy": {"checked": True, "passed": False, "error": "test-only legacy mismatch"},
            "legacy_mismatch": True, "max_local_defect": 1e-15, "max_local_tolerance_ratio": 1e-6}


class SupplementalReplayTests(unittest.TestCase):
    def test_failed_queue_keeps_later_records_and_legacy_failure(self):
        raw = episodes()
        before = deepcopy(raw)
        sink = io.StringIO()
        with patch.object(audit.run, "load_episodes", return_value=iter(raw)), \
             patch.object(audit.original, "verify", tiny_verifier), \
             patch.object(audit.queue_check, "check_queue", side_effect=verdict):
            result = audit.replay_cohort(Path("test-hop"), Path("test-data"), object(), record_sink=sink)
        self.assertEqual(raw, before)
        self.assertEqual(result["physical_replay"]["requests"], 3)
        checked = result["queue_audit"]
        self.assertFalse(checked["verified"])
        self.assertEqual(checked["counts"]["requests"], 3)
        self.assertEqual(checked["counts"]["legacy_mismatches"], 3)
        self.assertEqual(checked["counts"]["failed_planner_returns"], 1)
        self.assertEqual(checked["failures"][0]["cycle"], 1)
        self.assertEqual(len(sink.getvalue().splitlines()), 3)
        self.assertNotIn("check_queue", tiny_verifier.__globals__)

    def test_ledger_digest_rebuilds_all_rows_and_detects_tail_change(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"records.jsonl.gz"
            values = [{"cycle": i, "test_only": True} for i in range(3)]
            def store():
                with gzip.open(p, "wt") as stream:
                    for value in values:
                        stream.write(json.dumps(value)+"\n")
            store()
            digest, count = audit.records_digest(p)
            self.assertEqual(count, 3)
            values[-1]["cycle"] = 90
            store()
            self.assertNotEqual(audit.records_digest(p)[0], digest)

    def test_physical_verifier_failure_is_not_masked_by_queue_success(self):
        def fail(hop, data):
            raise AssertionError("test-only actual physical replay mismatch")
        with patch.object(audit.original, "verify", fail):
            result = audit.replay_cohort(Path("test-hop"), Path("test-data"), object())
        self.assertFalse(result["physical_replay"]["verified"])
        self.assertFalse(result["physical_replay"]["complete"])
        self.assertIn("physical replay mismatch", result["physical_error"]["error"])
        self.assertFalse(result["queue_audit"]["verified"])

    def test_original_missing_proof_and_failed_verdict_are_bound_as_such(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data/"immediate").mkdir()
            audit.write(data/"registration.json", {"test_only": True})
            audit.write(data/"completion.json", {"files": {"registration.json": audit.digest(data/"registration.json")},
                "registration_sha256": audit.digest(data/"registration.json"), "run_completed": True,
                "error": None, "sources_unchanged": True, "runtime_unchanged": True})
            audit.write(data/"validation.json", {"verified": False, "test_only": True})
            audit.write(data/"immediate/verification.json", {"verified": True, "test_only": True})
            before = {str(p.relative_to(data)): audit.digest(p) for p in data.rglob("*.json")}
            binding = audit.source_evidence(data)
            self.assertEqual(binding["absent"], ["measured/verification.json"])
            self.assertEqual(binding["files"], before)
            self.assertFalse(audit.read(data/"validation.json")["verified"])
            self.assertEqual(before, {str(p.relative_to(data)): audit.digest(p) for p in data.rglob("*.json")})

    def test_changed_original_completion_target_is_rejected_before_replay(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            audit.write(data/"registration.json", {"test_only": True})
            (data/"raw.jsonl.gz").write_bytes(b"synthetic fixture")
            audit.write(data/"completion.json", {"files": {"raw.jsonl.gz": audit.digest(data/"raw.jsonl.gz")},
                "registration_sha256": audit.digest(data/"registration.json"), "run_completed": True,
                "error": None, "sources_unchanged": True, "runtime_unchanged": True})
            (data/"raw.jsonl.gz").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Original completion file"):
                audit.source_evidence(data)

    def test_checker_exception_remains_failed_and_later_requests_are_kept(self):
        def interrupted(native, state, plan, mode):
            if plan["cycle"] == 1:
                raise ValueError("test-only checker exception")
            return verdict(native, state, plan, mode)
        with patch.object(audit.run, "load_episodes", return_value=iter(episodes())), \
             patch.object(audit.original, "verify", tiny_verifier), \
             patch.object(audit.queue_check, "check_queue", side_effect=interrupted):
            result = audit.replay_cohort(Path("test-hop"), Path("test-data"), object())
        self.assertFalse(result["queue_audit"]["verified"])
        self.assertEqual(result["queue_audit"]["counts"]["requests"], 3)
        self.assertEqual(result["physical_replay"]["requests"], 3)
        self.assertIn("checker exception", result["queue_audit"]["failures"][0]["errors"][0]["error"])

    def test_new_verification_code_is_separate_from_frozen_661(self):
        current = audit.run.source_map()
        self.assertEqual(len(current), 661)
        self.assertTrue(set(audit.source_hashes()).isdisjoint(current))
        self.assertEqual(audit.THRESHOLDS["python_local_rtol"], 2e-11)
        self.assertEqual(audit.THRESHOLDS["python_local_atol"], 5e-10)
        self.assertEqual(audit.THRESHOLDS["physical_state_atol"], 2e-10)


if __name__ == "__main__":
    unittest.main()
