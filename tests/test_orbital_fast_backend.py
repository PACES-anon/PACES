"""The direct adapter must preserve the actual frozen LP, including C2."""

import gzip
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.sparse import vstack

from experiments.atcs_orbital import design
from experiments.atcs_orbital.planner import HorizonLP, Planner
from experiments.orbital_fast.backend import NativeHorizonLP


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = Planner(design.model(), "screen")
        folder = Path(__file__).parents[1] / "experiments/atcs_orbital/data/immediate"
        with gzip.open(folder / "episodes.jsonl.gz", "rt") as f:
            cls.records = json.loads(next(f))["logs"]

    def fixture(self, record):
        state = np.asarray(record["observation"])
        ref, rows, rhs = design.preview(record["slot"], self.planner.cap + 1)
        matrix, tight = self.planner._cone(rows, rhs)
        gens = np.asarray(record["generators"]).reshape(6, -1)
        return state, ref, matrix, tight, 4, gens

    def test_actual_lp_arrays_preserved(self):
        for record in (self.records[0], self.records[-1]):
            h = record["horizon"]
            captured = {}

            def record_lp(c, _capture=captured, **kwargs):
                _capture.update(c=c, **kwargs)
                return SimpleNamespace(status=2)

            args = self.fixture(record)
            old = self.planner.problems[h - 1]
            with patch("experiments.atcs_orbital.planner.linprog", record_lp):
                old.solve(*args)
            new = NativeHorizonLP(h, self.planner)
            c, bounds, lhs, rhs, ptr, indices, data = new.arrays(*args)
            from scipy.sparse import csc_matrix

            expected = vstack((captured["A_ub"], captured["A_eq"]), format="csc")
            actual = csc_matrix((data, indices, ptr), shape=expected.shape)
            self.assertEqual((expected != actual).nnz, 0)
            np.testing.assert_array_equal(c, captured["c"])
            np.testing.assert_array_equal(bounds, captured["bounds"])
            np.testing.assert_array_equal(
                rhs, np.r_[captured["b_ub"], captured["b_eq"]]
            )
            np.testing.assert_array_equal(
                lhs, np.r_[np.full(len(captured["b_ub"]), -np.inf), captured["b_eq"]]
            )

    def test_complete_primal_and_dual_solution(self):
        for record in (self.records[0], self.records[3], self.records[-1]):
            h = record["horizon"]
            args = self.fixture(record)
            old = self.planner.problems[h - 1].solve(*args)
            new = NativeHorizonLP(
                h, self.planner, template=self.planner.problems[h - 1]
            )
            actual = new.solve(*args)
            for a, b in zip(actual, old):
                np.testing.assert_array_equal(a, b)
            c, _, _, _, ptr, indices, data = new.arrays(*args)
            from scipy.sparse import csc_matrix

            matrix = csc_matrix(
                (data, indices, ptr), shape=(new.matrix.shape[0], len(c))
            )
            result = new.last_result
            duals = np.r_[result.ineqlin.marginals, result.eqlin.marginals]
            np.testing.assert_allclose(
                c - matrix.T @ duals, result.col_duals, atol=2e-9, rtol=0
            )

    def test_startup_reuses_template_without_mutating_canonical_workspace(self):
        old = self.planner.problems[7]
        saved = {name: getattr(old, name).copy() for name in ("c", "bounds")}
        with patch.object(HorizonLP, "__init__", side_effect=AssertionError("rebuild")):
            new = NativeHorizonLP(8, self.planner, template=old)
        self.assertIs(new.ae, old.ae)
        self.assertIs(new.au, old.au)
        new.solve(*self.fixture(self.records[0]))
        for name, expected in saved.items():
            np.testing.assert_array_equal(getattr(old, name), expected)

    def test_prefix_and_reused_object_do_not_warm_start_a_solution(self):
        args = self.fixture(self.records[0])
        new = NativeHorizonLP(12, self.planner)
        full = new.solve(*args)
        before = new.last_result.fun
        new.solve_prefix(*args[:5])
        prefix_value = new.last_result.fun
        self.assertLessEqual(prefix_value, before + 1e-9)
        np.testing.assert_allclose(new.last_result.eqlin.marginals[-6:], 0, atol=1e-12)
        repeated = new.solve(*args)
        for a, b in zip(full, repeated):
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
