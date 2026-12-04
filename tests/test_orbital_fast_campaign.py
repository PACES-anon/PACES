"""Campaign pairing, immutable inputs, old-physics fidelity and strict audit checks."""

import gzip
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.atcs_orbital import design as original
from experiments.orbital_fast import design
from experiments.orbital_fast.audit import compare
from experiments.orbital_fast.run import METHODS, episode, schedule

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "experiments" / "atcs_orbital" / "data"


def first_episode(folder):
    with gzip.open(OLD / folder / "episodes.jsonl.gz", "rt") as stream:
        return json.loads(next(stream))


class OrbitalCampaignTests(unittest.TestCase):
    def test_original_inputs_unchanged_and_new_streams_frozen(self):
        self.assertEqual(len(design.cases()), 24)
        for c in design.cases("original"):
            np.testing.assert_array_equal(design.load(c), original.load(c.case_id))
            self.assertEqual(c.x0, original.X0)
        for c in design.cases("new"):
            expected = np.random.Generator(np.random.PCG64(c.seed)).uniform(
                -original.W, original.W, size=(original.MAX_SLOTS, 6)
            )
            np.testing.assert_array_equal(design.load(c), expected)
            self.assertTrue(np.all(abs(expected) <= original.W))
            self.assertEqual(c.x0, original.X0)
        for key in ("A", "B", "K", "W", "q", "r", "input_bounds"):
            np.testing.assert_array_equal(design.model()[key], original.model()[key])

    def test_every_method_budget_stream_and_exact_reverse_order(self):
        jobs = schedule()
        self.assertEqual(len(jobs), 384)
        primary = [row[1:] for row in jobs if row[0] == "primary"]
        reverse = [row[1:] for row in jobs if row[0] == "reverse"]
        self.assertEqual(primary[::-1], reverse)
        self.assertEqual(len(set(primary)), 24 * len(METHODS) * 2)
        for c in design.cases():
            for method in METHODS:
                for budget in (50, 100):
                    self.assertEqual(primary.count((c, method, budget)), 1)

    def test_original_archived_physics_unchanged(self):
        cases = {c.case_id: c for c in design.cases()}
        fake = SimpleNamespace(reset=lambda: None)
        for label in ("immediate", "measured"):
            old = first_episode(label)
            replay = episode(
                cases[old["case_id"]],
                "legacy_" + old["method"],
                old["budget_ms"],
                old["order"],
                fake,
                archive=old,
                immediate=old["immediate"],
            )
            for field in ("sample_states", "segments", "raw_segments"):
                np.testing.assert_allclose(
                    replay[field], old[field], rtol=0, atol=1e-12
                )
            for field in (
                "success",
                "terminal",
                "terminal_set_member",
                "state_violating_samples",
                "input_violating_segments",
                "applied_input_violating_segments",
            ):
                self.assertEqual(replay[field], old[field])

    def test_failure_status_equivalence_requires_independent_certificate(self):
        query = first_episode("measured")["logs"][-1]
        a, b = {"status": "search_limit"}, {"status": "infeasible"}
        result = compare(a, b, query)
        self.assertTrue(result["match"])
        self.assertFalse(result["status_equal"])
        self.assertTrue(result["infeasibility_equivalence_certified"])
        changed = dict(query, observation=list(original.X0), slot=0)
        self.assertFalse(compare(a, b, changed)["match"])


if __name__ == "__main__":
    unittest.main()
