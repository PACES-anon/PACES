"""The recorder preserves numeric samples while bounding their retained container count."""
import unittest
import numpy as np

from experiments.piper_hold_tail.optimized import ArrayTrace


class ArrayTraceTest(unittest.TestCase):
    def test_row_content_and_dtype_survive_buffer_reuse(self):
        row = dict(q=[0.0, -0.0], contact=False, count=0)
        trace = ArrayTrace(2, row)
        row["q"][:] = [-1.0, 2.0]
        row.update(contact=True, count=1)
        trace.append(row)
        row["q"][1] = 9.0
        channels = trace.as_arrays()
        expected = dict(q=[[0., -0.], [-1., 2.]], contact=[False, True], count=[0, 1])
        for key, value in expected.items():
            reference = np.asarray(value)
            self.assertEqual(channels[key].dtype, reference.dtype)
            self.assertEqual(channels[key].tobytes(), reference.tobytes())

    def test_incomplete_changed_or_overfilled_trace_is_rejected(self):
        trace = ArrayTrace(2, {"q":0.})
        with self.assertRaises(ValueError):
            trace.as_arrays()
        with self.assertRaises(ValueError):
            trace.append({"other":0.})
        trace.append({"q":1.})
        with self.assertRaises(ValueError):
            trace.append({"q":2.})
