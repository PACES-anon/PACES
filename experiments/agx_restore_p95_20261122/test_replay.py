"""Tests of experimental balance, cohort coverage and rejection boundaries."""
from collections import Counter
from copy import deepcopy
from itertools import permutations
import unittest
from unittest.mock import patch

from . import replay


class ReplayProtocolTests(unittest.TestCase):
    def test_each_fixture_balances_positions_and_directed_carryover(self):
        for fixture in range(144):
            groups = [order for _, i, order in replay.schedule() if i == fixture]
            self.assertEqual(len(groups), 8)
            for position in range(4):
                self.assertEqual(Counter(row[position] for row in groups), Counter({a: 2 for a in replay.ARMS}))
            neighbors = Counter(pair for row in groups for pair in zip(row, row[1:]))
            self.assertEqual(neighbors, Counter({p: 2 for p in permutations(replay.ARMS, 2)}))

    def test_full_census_and_alternating_order(self):
        rows = list(replay.schedule())
        self.assertEqual(len(rows), 1152)
        self.assertEqual(len({(p, i) for p, i, _ in rows}), 1152)
        for p in range(8):
            expected = list(range(144)) if p % 2 == 0 else list(reversed(range(144)))
            self.assertEqual([i for phase, i, _ in rows if phase == p], expected)

    def test_smoke_covers_first_and_both_restored_cycles(self):
        samples, _, _ = replay.baseline.archive()
        selected = replay.fixture_indices(samples, smoke=True)
        self.assertEqual(Counter(samples[i]["cycle"] for i in selected), {0: 3, 7: 3, 19: 3})
        rows = list(replay.schedule(selected, smoke=True))
        self.assertEqual(len(rows), 9)
        self.assertEqual({p for p, _, _ in rows}, {0})
        self.assertEqual(replay.fixture_indices(samples), list(range(144)))

    def test_smoke_rejects_missing_history_stratum(self):
        samples, _, _ = replay.baseline.archive()
        with self.assertRaises(ValueError):
            replay.fixture_indices([s for s in samples if s["cycle"] != 19], smoke=True)

    def test_variant_is_explicit_and_smoke_separate(self):
        with self.assertRaises(ValueError):
            replay.policy("unchecked")
        self.assertEqual(replay.policy("restore_p95")["passes"], 8)
        self.assertEqual(replay.policy("restore_p95", True)["passes"], 1)
        for old_variant in ("interval", "proposal", "proposal_only", "arm_cert"):
            with self.assertRaises(ValueError):
                replay.policy(old_variant)

    def test_candidate_failure_cannot_be_masked_by_reference_success(self):
        outputs = {a: {"identity": a} for a in replay.ARMS}
        checked = []

        def original_checks(mapped, sample, config):
            checked.append(mapped)
            checks = {a + "_valid_return": True for a in replay.baseline.ARMS}
            checks["strict_certificate"] = mapped["paces"] is outputs["arm_cert_paces"]
            return {"checks": checks, "passed": all(checks.values())}

        with patch.object(replay.baseline, "inspect_pair", side_effect=original_checks), \
             patch("experiments.certificate_closed_loop.audit.compare", return_value={"bitwise": False}):
            result = replay.inspect_group(outputs, {}, {})
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["candidate_strict_certificate"])
        self.assertFalse(result["checks"]["accepted_restore_complete_bitwise_identity"])
        self.assertIs(checked[1]["paces"], outputs["restore_paces"])
        self.assertIs(checked[1]["fixed_refined"], outputs["fixed_refined"])

    def test_endpoint_preflight_rejects_failed_stale_or_incomplete_evidence(self):
        sources = {"registered/kernel.c": "a" * 64}
        passed = {"passed": True, "variant": "restore_p95",
                  "role": "diagnostic_endpoint_preflight", "source_manifest": sources,
                  "records": 144, "native_neon_lanes": 2, "endpoint_count": 1000, "optimization_checks_passed": True}
        replay.validate_preflight(passed, sources)
        for key, value in (("passed", False), ("variant", "proposal_only"),
                           ("role", "smoke"), ("source_manifest", {}),
                           ("records", 143), ("records", True),
                           ("native_neon_lanes", 1), ("endpoint_count", 0),
                           ("endpoint_count", True), ("optimization_checks_passed", False)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                replay.validate_preflight(passed | {key: value}, sources)
        for key in passed:
            missing = {k: v for k, v in passed.items() if k != key}
            with self.subTest(missing=key), self.assertRaises(ValueError):
                replay.validate_preflight(missing, sources)

    def test_old_source_mutation_is_rejected_and_new_c_is_bound(self):
        frozen = replay.predecessor.source_manifest()
        self.assertEqual(len(frozen), 775)
        self.assertEqual(replay.value_hash(frozen), replay.BASELINE_SOURCES_SHA256)
        manifest = replay.source_manifest()
        self.assertTrue(all(manifest.get(k) == v for k, v in frozen.items()))
        for name in ("arm_lower.c", "kernels.py", "native_probe.py", "worker.py", "replay.py"):
            path = replay.HERE / name
            self.assertEqual(manifest[str(path.relative_to(replay.ROOT))], replay.digest(path))
        self.assertNotIn(str((replay.HERE / "report.py").relative_to(replay.ROOT)), manifest)
        wrong = frozen | {next(iter(frozen)): "0" * 64}
        with patch.object(replay.predecessor, "source_manifest", return_value=wrong), \
                self.assertRaises(ValueError):
            replay.source_manifest()

    def test_worker_metadata_rejects_changes_to_both_paces_arms(self):
        from . import kernels
        from experiments.agx_arm_cert_20261122 import kernels as arm_kernel
        from experiments.agx_proposal_only_20261122 import kernels as proposal
        certificate = {"compiler": "/usr/bin/cc", "compiler_version": "test compiler",
                       "compiler_flags": ["-O2", "-fno-fast-math", "-ffp-contract=off", "-frounding-math"],
                       "numeric_guard": "original"}
        native = {"compiled_lanes": 2, "architecture": "aarch64",
                  "entry": "paces_arm_upper", "reference_entry": "paces_arm_reference_upper",
                  "admission_entry": "paces_arm_upper_supported",
                  "compiler": certificate["compiler"], "compiler_version": certificate["compiler_version"],
                  "flags": certificate["compiler_flags"] + ["-O3"],
                  "source_sha256": {n: replay.digest(replay.ROOT / n)
                                    for n in arm_kernel.LOCAL_SOURCES if n.endswith(".c")},
                  "original_binding_preserved": True, "lower_and_floor_unchanged": True,
                  "timed_branch_counters": False, "library_path": "/registered/upper.so",
                  "library_sha256": "a" * 64}
        setup = {a: {"gc_threshold": [700, 10, 10]} for a in replay.ARMS}
        closed = deepcopy(setup)
        setup["full"]["numerical_certificate"] = certificate
        for arm in ("arm_cert_paces", "restore_paces"):
            setup[arm].update(agx_arm_cert=arm_kernel.binding("arm_cert"),
                agx_hotspot=proposal.binding("proposal_only"), agx_arm_native=deepcopy(native),
                numerical_certificate=deepcopy(certificate | {"arm_upper": native}))
        setup["restore_paces"]["agx_restore_p95"] = kernels.binding("restore_p95")
        lower = deepcopy(native)
        lower.update(entry="paces_restore_lower", reference_entry="paces_restore_reference_lower",
                     admission_entry="paces_restore_lower_supported", upper_and_floor_unchanged=True,
                     source_sha256={n: replay.digest(replay.ROOT / n)
                                    for n in kernels.LOCAL_SOURCES if n.endswith(".c")})
        lower.pop("lower_and_floor_unchanged")
        setup["restore_paces"]["agx_restore_native"] = lower
        setup["restore_paces"]["numerical_certificate"]["arm_lower"] = lower

        with patch.object(replay.baseline, "worker_checks", return_value={"prior": True}):
            self.assertTrue(all(replay.worker_checks(setup, closed, {}).values()))
            for arm in ("arm_cert_paces", "restore_paces"):
                bad = deepcopy(setup)
                bad[arm]["numerical_certificate"]["numeric_guard"] = "changed"
                self.assertFalse(replay.worker_checks(bad, closed, {})[arm + "_original_certificate_metadata_retained"])
                bad = deepcopy(setup)
                bad[arm]["agx_arm_native"]["flags"].append("-ffast-math")
                self.assertFalse(replay.worker_checks(bad, closed, {})[arm + "_arm_upper_installation"])
            bad = deepcopy(setup)
            bad["restore_paces"]["agx_restore_native"]["flags"].append("-ffast-math")
            self.assertFalse(replay.worker_checks(bad, closed, {})["candidate_lower_installation"])
            bad = deepcopy(setup)
            bad["restore_paces"]["agx_restore_native"]["upper_and_floor_unchanged"] = False
            self.assertFalse(replay.worker_checks(bad, closed, {})["candidate_lower_installation"])
            bad = deepcopy(setup)
            del bad["restore_paces"]["agx_restore_p95"]
            self.assertFalse(replay.worker_checks(bad, closed, {})["candidate_binding"])
            bad = deepcopy(setup)
            bad["full"]["agx_restore_p95"] = kernels.binding("restore_p95")
            self.assertFalse(replay.worker_checks(bad, closed, {})["reference_no_optimization"])
            bad = deepcopy(setup)
            bad["arm_cert_paces"]["agx_restore_p95"] = kernels.binding("restore_p95")
            self.assertFalse(replay.worker_checks(bad, closed, {})["accepted_no_new_optimization"])

    def test_worker_arm_variants_keep_baselines_unmodified(self):
        self.assertEqual(replay.ARM_VARIANTS, {"full": "reference", "arm_cert_paces": "arm_cert",
                                             "restore_paces": "restore_p95", "fixed_refined": "reference"})


if __name__ == "__main__":
    unittest.main()
