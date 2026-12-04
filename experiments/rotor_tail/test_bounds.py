"""Check transfer validity, guarded fallback and model sharing on prior difficult states."""
import gzip
import json
from pathlib import Path
from unittest import TestCase, main

import numpy as np

from experiments.persson_ldl import problem
from experiments.scout_settle.affine_cuts import compile_witness
from . import bounds


class TransferTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = problem.inputs()[24:26]
        ref = Path(__file__).resolve().parents[1] / "persson_ldl/reference/reference.jsonl.gz"
        with gzip.open(ref, "rt") as f:
            cls.ref = {r["label"]: r for r in map(json.loads, f) if r["family"] == "demanding"}
        problem.prepare(cls.items)
        bounds.prepare(cls.items)

    def test_shared_condensed_map_and_saturated_face_multiplier(self):
        item = self.items[0]
        case = item.case
        h = self.ref[item.label]["T"]
        self.assertIs(bounds.MODELS[item.key][h], bounds.MODELS[self.items[1].key][h])
        cap = case.umax[0]
        # No recovered physical rotor is outside [0, 2*cap] at hover.
        u = np.asarray(self.ref[item.label]["queue"]) - cap
        saturated = np.abs(u.ravel()) > cap - 2e-5
        indices = np.flatnonzero(saturated)
        self.assertGreater(indices.size, 4)
        y = bounds.MODELS[item.key][h].witness(case.x0, indices, np.sign(u.ravel()[indices]))
        c, slope = compile_witness(case, [h], y)
        value = c[0] + slope[0] @ (case.A @ case.x0) + .5*((case.x0**2) @ case.q)
        self.assertLessEqual(value, self.ref[item.label]["J"] + 1e-8)
        self.assertAlmostEqual(value, self.ref[item.label]["J"], places=5)

    def test_incorrect_mask_yields_safe_bounds_and_no_state_mutation(self):
        item = self.items[0]
        case = item.case
        state = case.x0.copy()
        q = bounds.begin(item)
        t = bounds.FIRST_TRANSFER
        motors = np.tile(case.umin, (t, 1))
        motors[::2] = case.umax
        initial = motors.copy()
        lb = q.lower(t, motors, 500., 500.)
        reference = self.ref[item.label]["costs"]
        self.assertTrue(np.isfinite(lb))
        self.assertEqual(q.transfers, 1)
        for h in range(t+1,case.cap+1):
            self.assertLessEqual(q.individual(h), reference[str(h)]+1e-8)
        self.assertLessEqual(lb, min(reference[str(h)] for h in range(t+1, case.cap+1))+1e-8)
        np.testing.assert_array_equal(motors, initial)
        np.testing.assert_array_equal(case.x0, state)
        empty = bounds.begin(item)
        before = empty.floors.copy()
        empty.lower(t,np.full((t,4),np.nan),500.,500.)
        self.assertEqual(empty.transfers,0)
        np.testing.assert_array_equal(empty.floors,before)


if __name__ == "__main__":
    main()
