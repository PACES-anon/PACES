"""Check cohort identity across replanning releases and independent closed-loop trajectories."""
import unittest

from experiments.piper_no_gain import closed_loop as loop


class ClosedLoopCohortsTest(unittest.TestCase):
    def test_intersection_checks_input_hash_and_tick(self):
        def row(digest, latency):
            return dict(input_sha256=digest, latency_ns=latency)
        logs = {"optimized":{10:row("a",101),20:row("b",201),30:row("c",301)},
                "full":{10:row("a",102),20:row("c",202),30:row("b",302)},
                "gated":{10:row("z",103),20:row("b",203)}}
        counts = {"a":9, "b":9, "c":4}
        frozen = {"b":3}
        three,_ = loop.conditional_round(logs,counts,frozen,loop.METHODS)
        self.assertEqual(three[loop.NO_GAIN]["optimized"], [])
        two,_ = loop.conditional_round(logs,counts,frozen,("full","optimized"))
        self.assertEqual(two[loop.NO_GAIN]["full"], [102])
        old,_ = loop.conditional_round(logs,counts,frozen,("gated","optimized"))
        self.assertEqual(old[loop.REGISTRY]["gated"], [203])
        alone,_ = loop.conditional_round(logs,counts,frozen,("optimized",))
        self.assertEqual(alone[loop.NO_GAIN]["optimized"], [101,201])
