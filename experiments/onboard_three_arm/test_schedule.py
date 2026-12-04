"""Registered counterbalancing and immutable original-input checks."""
from collections import Counter, defaultdict
from itertools import permutations
import unittest
from . import replay

class ScheduleChecks(unittest.TestCase):
    def test_complete_balanced_per_fixture_and_pass(self):
        per_fixture = defaultdict(Counter)
        per_pass = defaultdict(list)
        positions = defaultdict(Counter)
        for p, i, order in replay.schedule():
            per_fixture[i][order] += 1
            per_pass[p].append(i)
            for j, arm in enumerate(order):
                positions[i, arm][j] += 1
        self.assertEqual(len(per_fixture), 144)
        self.assertEqual(len(per_pass), 6)
        expected = Counter({x: 1 for x in permutations(('full', 'paces', 'fixed_refined'))})
        self.assertTrue(all(x == expected for x in per_fixture.values()))
        self.assertTrue(all(x == {0:2, 1:2, 2:2} for x in positions.values()))
        for p, fixtures in per_pass.items():
            self.assertEqual(fixtures, sorted(range(144), reverse=bool(p % 2)))

    def test_all_original_histories_are_retained_and_fixed_compatible(self):
        samples, _, hashes = replay.archive()
        self.assertEqual(hashes['inputs_sha256'], '85acef3138c776946287042c0de056690bf6329954ee8b1ca5b5be9d72697901')
        census = Counter((None if s['previous_controls'] is None else len(s['previous_controls']), s['elapsed_stages']) for s in samples)
        self.assertEqual(census, {(None,0):48, (30,4):96})
        self.assertEqual(len({s['input_sha256'] for s in samples}),120)

if __name__ == '__main__':
    unittest.main()
