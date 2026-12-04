"""Local protocol/validation checks; never connects to a board or solves a QP."""
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import json
import unittest

from . import replay, worker


class ReplayBoundary(unittest.TestCase):
    def test_each_input_sees_each_order_three_times(self):
        observed = defaultdict(Counter)
        for phase, fixture, order in replay.schedule():
            observed[fixture][order] += 1
        self.assertEqual(len(observed), 144)
        self.assertTrue(all(c == {replay.ARMS: 3, replay.ARMS[::-1]: 3} for c in observed.values()))
        self.assertEqual(len(list(replay.schedule())), 864)

    def test_reject_wrong_architecture_and_runtime_target(self):
        record = {"dependencies": {"current": {"runtime": {"hpipm_target": "GENERIC"}}}}
        worker.validate_adapter("GENERIC", 183, record)
        for target, machine in (("AVX", 62), ("GENERIC", 62), ("AVX", 183)):
            with self.assertRaises(ValueError):
                worker.validate_adapter(target, machine, record)
        wrong = deepcopy(record)
        wrong["dependencies"]["current"]["runtime"]["hpipm_target"] = "AVX"
        with self.assertRaises(ValueError):
            worker.validate_adapter("GENERIC", 183, wrong)

    def test_original_input_census_and_source_binding(self):
        samples, _, _ = replay.archive()
        self.assertEqual(len(samples), 144)
        self.assertEqual(sum(s["previous_controls"] is None for s in samples), 48)
        self.assertEqual(len({s["input_sha256"] for s in samples}), 120)
        self.assertGreaterEqual(len(replay.source_manifest()), 721)
        self.assertEqual(worker.binding()["unchanged_worker_prepared_sha256"],
                         "b516159af463aab27afd027e24d11794785194fb3086f08907798fe2fe7b5846")

    def test_reject_changed_python_or_numerical_packages(self):
        worker.validate_software((3, 12, 12), worker.PACKAGES)
        with self.assertRaises(ValueError):
            worker.validate_software((3, 8, 10), worker.PACKAGES)
        with self.assertRaises(ValueError):
            worker.validate_software((3, 12, 12), worker.PACKAGES | {"numpy": "1.20.3"})

    def test_archived_pair_and_last_queue_entry_corruption(self):
        path = replay.REFERENCE / "pairs-000.jsonl.gz"
        if not path.exists():
            self.skipTest("Historical raw x86 audit is a local-only test fixture; not required by the board bundle")
        samples, registration, _ = replay.archive()
        with gzip.open(path, "rt") as stream:
            row = json.loads(next(stream))
        pair = {a: row["outputs"][a] for a in replay.ARMS}
        sample, config = samples[row["fixture"]], registration["provenance"]["config"]
        self.assertTrue(replay.inspect_pair(pair, sample, config)["passed"])
        changed = deepcopy(pair)
        changed["paces"]["queue"][-1][-1] += 1e-3
        result = replay.inspect_pair(changed, sample, config)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["complete_bitwise_identity"])
        self.assertFalse(result["checks"]["paces_independent_replay"])


if __name__ == "__main__":
    unittest.main()
