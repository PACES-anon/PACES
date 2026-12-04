"""Validation-only tests using archived numerical results; no board or QP solve."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from . import fixed_checks, worker
from experiments.onboard_hover_replay import replay as old


class FixedBoundary(unittest.TestCase):
    def test_complete_sequence_shape_and_last_sample_are_not_hidden(self):
        a = np.arange(160, dtype=float).reshape(40, 4)
        b = a[:30].copy()
        result = fixed_checks.sequence_difference(a, b)
        self.assertFalse(result["complete_bitwise_equal"])
        self.assertIsNone(result["complete_max_abs_error"])
        self.assertEqual(result["reference_unmatched_rows"], 10)
        self.assertEqual(result["reference_unmatched_suffix"], a[30:].tolist())
        self.assertEqual(result["shared_prefix_max_abs_error"], 0.)
        b[-1, -1] += .25
        changed = fixed_checks.sequence_difference(a[:30], b)
        self.assertEqual(changed["complete_max_abs_error"], .25)
        self.assertFalse(changed["complete_bitwise_equal"])

    def test_shared_price_not_raw_return_price(self):
        ref = {"T": 40, "J": 58., "common_rollout_J": 20., "solver_nominal_J": 19.9}
        fixed = {"T": 30, "J": 22.9, "common_rollout_J": 23.}
        d = fixed_checks.plan_differences(ref, fixed, {"arrival_price": 1.})["objectives"]
        self.assertFalse(d["raw_return_J"]["comparable_semantics"])
        self.assertAlmostEqual(d["common_rollout_J"]["fixed_minus_reference"], 3.)
        self.assertAlmostEqual(d["repriced_feasible_score"]["fixed_minus_reference"], -6.5)

    def test_registered_history_fits_fixed_original_shift(self):
        from experiments.fixed_nmpc.backend import shifted_controls
        samples, _, _ = old.archive()
        for s in samples:
            prev = s["previous_controls"]
            self.assertTrue(prev is None or np.shape(prev) == (30, 4))
            result = shifted_controls(None if prev is None else np.array(prev), 30, s["elapsed_stages"])
            self.assertEqual(result.shape, (30, 4))
            if prev is not None:
                self.assertTrue(np.array_equal(result[:26], np.asarray(prev)[4:]))

    def test_same_prepared_worker_supports_fixed_arm(self):
        b = worker.binding()
        self.assertEqual(b["fixed_horizon"], 30)
        self.assertEqual(b["native_adapter"]["unchanged_worker_prepared_sha256"],
                         "b516159af463aab27afd027e24d11794785194fb3086f08907798fe2fe7b5846")

    def test_fixed_archived_first_queue_and_last_motor_corruption(self):
        paths = sorted((old.ROOT/"experiments/gc_lifetime_confirmation/rental/data/immediate").glob("episodes-*.jsonl.gz"))
        if not paths:
            self.skipTest("Historical fixed numerical fixture is not in this deployment bundle")
        samples, reg, _ = old.archive()
        samples = {s["case_id"]: s for s in samples if s["cycle"] == 0}
        fixed = sample = None
        for path in paths:
            with gzip.open(path, "rt") as stream:
                for line in stream:
                    episode = json.loads(line)
                    if episode["mode"] == "fixed_refined":
                        sample = samples[episode["case_id"]]
                        fixed = episode["plans"][0]
                        break
            if fixed is not None:
                break
        self.assertIsNotNone(fixed)
        # The physical archive lacks this offline worker flag; run its original
        # independent queue check before deriving this local test-fixture flag.
        from experiments.algorithm_latency.engineering.costate_development import check_queue
        check_queue(sample["state"], fixed, "fixed_refined")
        fixed["independent_queue_check"] = True
        outputs = {"full": sample["source_plan"], "paces": sample["source_plan"], "fixed_refined": fixed}
        result = fixed_checks.inspect_fixed(outputs, sample, reg["provenance"]["config"])
        self.assertTrue(result["passed"], result)
        changed = deepcopy(outputs)
        changed["fixed_refined"]["queue"][-1][-1] += 1e-3
        result = fixed_checks.inspect_fixed(changed, sample, reg["provenance"]["config"])
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["fixed_independent_replay"])


if __name__ == "__main__":
    unittest.main()
