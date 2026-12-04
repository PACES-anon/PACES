import unittest

import numpy as np

from reproduction.budgeted_search import search_budgeted
from reproduction.prefix_lqr import Stage


def stage(target=0.0):
    return Stage(
        A=np.array([[1.0]]), B=np.array([[0.7]]), a=np.array([0.1]),
        H=np.array([[0.5]]), y=np.array([0.0]),
        C=np.array([[1.3]]), d=np.array([target]), Lr=np.array([[0.4]]),
    )


def batch_optimum(stages, x0, price):
    """Independent dense least-squares cost at one specified horizon."""
    horizon = len(stages)
    state = x0.copy()
    sensitivity = np.zeros((x0.size, horizon))
    blocks, offsets = [], []
    for k, item in enumerate(stages):
        unit = np.eye(horizon)[k:k + 1]
        blocks.extend([item.H @ sensitivity, item.Lr @ unit])
        offsets.extend([item.H @ state - item.y, np.zeros(item.Lr.shape[0])])
        state = item.A @ state + item.a
        sensitivity = item.A @ sensitivity + item.B @ unit
    blocks.append(stages[-1].C @ sensitivity)
    offsets.append(stages[-1].C @ state - stages[-1].d)
    matrix, offset = np.vstack(blocks), np.concatenate(offsets)
    controls = np.linalg.lstsq(matrix, -offset, rcond=None)[0]
    residual = matrix @ controls + offset
    return 0.5 * residual @ residual + horizon * price


class BudgetedSearchTest(unittest.TestCase):
    def test_each_budget_brackets_independent_full_optimum(self):
        x0 = np.array([1.0])
        model = [stage(target) for target in (5, 8, -5, 0.4, 3, -2, 5, 6)]
        first, last, price = 2, len(model), 0.15
        costs = [batch_optimum(model[:k], x0, price) for k in range(first, last + 1)]
        full_optimum = min(costs)
        for budget in range(first, last + 2):
            with self.subTest(budget=budget):
                visited = []

                def stages():
                    for k, item in enumerate(model, 1):
                        self.assertLessEqual(k, min(budget, last))
                        visited.append(k)
                        yield item

                result = search_budgeted(x0, stages(), first, last, price, budget)
                self.assertEqual(result.scanned, len(visited))
                self.assertAlmostEqual(result.cost, costs[result.horizon - first])
                self.assertLessEqual(result.lower_bound, full_optimum + 1e-10)
                self.assertGreaterEqual(result.cost + 1e-10, full_optimum)
                if budget == first:
                    self.assertGreater(result.gap, 0)
                    self.assertGreater(result.cost, full_optimum)
        self.assertAlmostEqual(result.gap, 0.0)

    def test_exhaustion_and_certificate_do_not_read_an_extra_stage(self):
        # Large terminal penalties leave a loose lower bound at the finite end.
        result = search_budgeted(np.ones(1), [stage(100)] * 2, 1, 2, 0, 8)
        self.assertEqual((result.scanned, result.stop_reason, result.gap), (2, "domain_end", 0.0))
        # An early certificate on this 100-stage domain needs only one model query.
        def one_query():
            yield stage()
            raise AssertionError("unneeded stage requested")
        result = search_budgeted(np.zeros(1), one_query(), 1, 100, 10, 50)
        self.assertEqual((result.scanned, result.stop_reason, result.gap), (1, "certificate", 0.0))

    def test_incomplete_model_and_insufficient_budget_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "missing model stage 2"):
            search_budgeted(np.ones(1), [stage()], 2, 10, 0, 3)
        with self.assertRaisesRegex(ValueError, "reach min_horizon"):
            search_budgeted(np.ones(1), [], 2, 10, 0, 1)
