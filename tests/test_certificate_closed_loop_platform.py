"""Platform-audit admission tests; synthetic counters are never measurements."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("closed_loop_platform", ROOT/"scripts/check_certificate_closed_loop_platform.py")
platform = importlib.util.module_from_spec(spec)
spec.loader.exec_module(platform)


class PlatformParsingTests(unittest.TestCase):
    def test_cpuset_requires_valid_nonnegative_ranges(self):
        self.assertEqual(platform.cpu_set("0-3,7,23,63"), [0, 1, 2, 3, 7, 23, 63])
        for text in ("3-2", "-1", "0-1-2", "a"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                platform.cpu_set(text)

    def test_cpu_stat_retains_throttling_not_just_utilization(self):
        values = platform.cpu_stat("usage_usec 100\nnr_periods 9\nnr_throttled 2\nthrottled_usec 30\n")
        self.assertEqual(values["nr_throttled"], 2)
        self.assertEqual(values["throttled_usec"], 30)

    def test_steal_parses_eighth_column_without_double_counting_guest(self):
        text = "cpu 10 20 30 40 50 60 70 80 90 100\ncpu23 1 2 3 4 5 6 7 8 9 10\nintr 1000\n"
        value = platform.steal_counts(text)
        self.assertEqual(value["cpu23"], {"steal_jiffies": 8, "total_jiffies": 36})
        self.assertEqual(value["cpu"]["steal_jiffies"], 80)
        self.assertEqual(platform.steal_counts(""), {})
        with self.assertRaisesRegex(ValueError, "Missing Linux CPU steal"):
            platform.steal_counts("cpu23 1 2 3")

    def test_archive_paths_cannot_escape_or_use_absolute_names(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(platform.child(base, "data/item.json"), base/"data/item.json")
            for name in ("../secrets", "/tmp/outside"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "escapes"):
                    platform.child(base, name)


class PlatformEvidenceTests(unittest.TestCase):
    def test_hash_checks_read_real_files_and_detect_mutation(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base/"archive.json"
            path.write_text('{"test_only": true}\n')
            expected = platform.digest(path)
            evidence = platform.Evidence()
            evidence.bindings(base, {"archive.json": expected}, "archive_hash")
            self.assertTrue(evidence.checks[0]["passed"])
            path.write_text('{"test_only": false}\n')
            evidence.bindings(base, {"archive.json": expected}, "archive_hash")
            self.assertFalse(evidence.checks[-1]["passed"])

    def test_missing_log_stays_failed_and_does_not_skip_remaining_files(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base/"z_present.log"
            path.write_text("synthetic log fixture\n")
            evidence = platform.Evidence()
            evidence.bindings(base, {"a_missing.log": "never-existed", "z_present.log": platform.digest(path)}, "logs")
            self.assertEqual([r["passed"] for r in evidence.checks], [False, True])
            self.assertIn("No such file", evidence.checks[0]["error"])
            bound = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            self.assertIn(bound, evidence.files)

    def test_section_error_keeps_real_failure_and_allows_other_checks(self):
        evidence = platform.Evidence()
        def fail():
            raise ValueError("test-only malformed registration")
        evidence.section("bad_registration", fail)
        evidence.section("next", lambda: evidence.check("next_observed", True))
        self.assertFalse(evidence.checks[0]["passed"])
        self.assertEqual(evidence.checks[0]["check"], "bad_registration_schema_or_file_error")
        self.assertTrue(evidence.checks[1]["passed"])
        self.assertEqual(evidence.sections, [{"name": "bad_registration", "completed": False},
                                            {"name": "next", "completed": True}])

    def test_missing_campaign_never_becomes_smoke_success_or_host_exclusivity(self):
        with TemporaryDirectory() as tmp:
            result = platform.audit(Path(tmp)/"uncreated")
            self.assertFalse(result["passed"])
            self.assertFalse(result["formal_evidence"])
            self.assertIsNone(result["smoke"])
            self.assertFalse(result["exclusive_physical_host_verified"])
            self.assertIsNone(result["physical_host_exclusive"])
            self.assertTrue(result["failures"])
            json.dumps(result, allow_nan=False)

    def test_explicit_supplement_cannot_bypass_missing_original_evidence(self):
        with TemporaryDirectory() as tmp:
            result = platform.audit(Path(tmp)/"uncreated", supplemental=Path(tmp)/"uncreated-supplement")
            self.assertFalse(result["passed"])
            self.assertTrue(result["supplemental_route"])
            self.assertFalse(result["formal_evidence"])
            self.assertIsNone(result["original_launch_exit_code"])
            self.assertTrue(result["failures"])


if __name__ == "__main__":
    unittest.main()
