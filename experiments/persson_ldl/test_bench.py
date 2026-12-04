"""Regression tests for paired order, strict solve statuses and upper-bound ties."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import bench


class BenchTest(unittest.TestCase):
    def test_balanced_repeats(self):
        n = 12
        stride = n*len(bench.MODES)
        steps = bench.schedule(n)
        for a in (0,2*stride):
            first = [r[:2] for r in steps[a:a+stride]]
            reverse = [r[:2] for r in steps[a+stride:a+2*stride]]
            self.assertEqual(first,list(reversed(reverse)))
            self.assertEqual(len(set(first)),stride)

    def test_flagged_candidate_disables_stop(self):
        class Sweep:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self,*unused):
                pass

            def solve(self, t):
                return dict(controls=bench.np.zeros((t,1)), status=2 if t==3 else 1,
                            iterations=25, primal_residual=0., dual_residual=0.,
                            solver_objective=0., recursive_updates=int(t>2))

        item = SimpleNamespace(case=SimpleNamespace(first=2,cap=5),platform="rotor")
        floor = SimpleNamespace(lower=lambda t: 0. if t==2 else 10.)
        with patch("experiments.persson_ldl.native.Sweep",Sweep), \
             patch.object(bench.problem,"prefix",return_value=floor), \
             patch.object(bench.problem,"recover",side_effect=lambda _,t,u:(1.,u)):
            result = bench.request(item,"paces")
        self.assertEqual([c["T"] for c in result["candidates"]],[2,3,4,5])
        self.assertEqual(result["failed_candidates"],1)
        self.assertEqual(result["T"],2)  # earliest among equal feasible candidate costs


if __name__ == "__main__":
    unittest.main()
