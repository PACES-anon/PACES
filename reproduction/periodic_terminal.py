"""Reproduce the four periodic terminal-target tests in the paper."""
import json
import numpy as np

from benchmark_lqr import objective
from prefix_lqr import Stage, search


def main():
    error = np.array([-1.0, 0.0])
    zero = np.zeros(2)
    A = np.array([[1.0, 0.05], [0.0, 1.0]])
    B = np.array([[0.0], [0.05]])
    H = np.diag([1.0, np.sqrt(0.1)])
    C = np.array([[np.sqrt(50.0), 0.0]])
    price, start, cap = 0.02, 10, 80
    for phase in (0.0, 0.25, 0.5, 0.75):
        stages = []
        for t in range(1, cap + 1):
            target = 0.5 * np.sin(2 * np.pi * (t / 20 + phase))
            d = np.array([np.sqrt(50.0) * target])
            stages.append(Stage(A, B, zero, H, zero, C, d, np.array([[0.1]])))
        values = np.array([objective(error, stages[:t], price) for t in range(start, cap + 1)])
        optimum = int(np.argmin(values))
        increases = np.flatnonzero(np.diff(values) > 0)
        first = int(increases[0]) if len(increases) else len(values) - 1
        result = search(error, stages, start, price)
        assert result.horizon == optimum + start
        np.testing.assert_allclose(result.cost, values[optimum], atol=1e-9, rtol=1e-10)
        print(json.dumps(dict(phase=phase, optimum=result.horizon, cost=result.cost,
                              scanned=result.scanned, first_rise=first + start,
                              first_rise_cost=float(values[first]))))


if __name__ == "__main__":
    main()
