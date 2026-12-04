import unittest

from experiments.piper_direct_fallback import closed_loop as benchmark
from experiments.piper_no_gain import closed_loop as previous


class DirectSubgroupTest(unittest.TestCase):
    def test_direct_subgroup_requires_same_input_and_observed_previous_fallback(self):
        def row(key, opened):
            return dict(input_sha256=key, latency_ns=1000, screening=dict(gate_open=opened),
                        candidate_solves=9, stop_before=None)

        old = {10:row("a", False), 20:row("b", True), 30:row("c", False)}
        full = {**old, 30:row("other", False)}
        new = {10:row("a", True), 20:row("b", False), 30:row("c", False)}
        logs = dict(full=full, optimized=new, gated=benchmark.previous_direct_log(old))
        data, _ = previous.conditional_round(logs, {"a":9,"b":9,"c":9}, {}, previous.METHODS)
        self.assertEqual(data[previous.NO_GAIN], {method:[1000] for method in previous.METHODS})

        old[10]["candidate_solves"] = 8
        with self.assertRaises(ValueError):
            benchmark.previous_direct_log(old)

    def test_registered_direct_cases_come_from_historical_branches(self):
        registered = previous.archived_hashes()
        direct = benchmark.registered_direct(registered)
        self.assertEqual(len(registered), 147)
        self.assertEqual(len(direct), 146)
        self.assertTrue(direct.items() <= registered.items())
