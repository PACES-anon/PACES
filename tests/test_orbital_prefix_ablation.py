"""Keep the isolated prefix ablation scientifically paired and fully counted."""

import copy
import unittest

import numpy as np

from experiments.atcs_orbital import design
from experiments.atcs_orbital.planner import OrbitalPlanner
from experiments.orbital_fast.prefix_ablation import (
    METHODS,
    NativeEnvelope,
    compare,
    schedule,
    work_counts,
)
from experiments.orbital_fast.run import packed


class PrefixAblationTests(unittest.TestCase):
    def test_native_envelope_is_the_previous_search_with_common_recovery(self):
        model = design.model().copy()
        model["cap"] = 48
        previous = OrbitalPlanner(model, mode="screen")
        native = NativeEnvelope(model)
        reference = design.preview(0, 49)
        original = previous.plan(design.X0, *reference)
        recovered = native.plan(design.X0, *reference)
        a = {"status": "accepted", **packed(original)}
        b = {"status": "accepted", **packed(recovered)}
        self.assertEqual(
            compare(a, b),
            dict.fromkeys(("objective", "inputs", "states", "generators"), 0.0),
        )
        self.assertEqual(recovered.solved_lps, original.solved_lps + 1)
        self.assertEqual(recovered.diagnostics["candidate_lps"], original.solved_lps)
        self.assertEqual(recovered.diagnostics["auxiliary_lps"], 0)
        self.assertEqual(recovered.diagnostics["canonical_lps"], 1)
        self.assertEqual(work_counts(b)["total_lps"], recovered.solved_lps)

    def test_exact_reverse_order_keeps_all_methods_per_input(self):
        jobs = schedule(["first", "second", "third"])
        primary = [(key, method) for order, key, method in jobs if order == "primary"]
        reverse = [(key, method) for order, key, method in jobs if order == "reverse"]
        self.assertEqual(primary[::-1], reverse)
        for key in ("first", "second", "third"):
            self.assertCountEqual([m for q, m in primary if q == key], METHODS)

    def test_full_queue_check_catches_a_changed_later_control(self):
        a = {
            "status": "accepted",
            "horizon": 2,
            "branch": "C1",
            "objective": 3.0,
            "inputs": [[0.0], [0.0]],
            "states": [[0.0], [0.0], [0.0]],
            "generators": np.empty((1, 0)).tolist(),
        }
        b = copy.deepcopy(a)
        b["inputs"][1][0] = 1e-4
        with self.assertRaisesRegex(ValueError, "complete inputs"):
            compare(a, b)
        b = copy.deepcopy(a)
        b["horizon"] = 1
        with self.assertRaisesRegex(ValueError, "horizon"):
            compare(a, b)

    def test_lp_total_includes_auxiliary_and_recovery(self):
        row = {
            "solved_lps": 6,
            "diagnostics": {"candidate_lps": 4, "auxiliary_lps": 1, "canonical_lps": 1},
        }
        self.assertEqual(work_counts(row)["total_lps"], 6)
        row["solved_lps"] = 4
        with self.assertRaisesRegex(ValueError, "accounting"):
            work_counts(row)


if __name__ == "__main__":
    unittest.main()
