"""Replay a 55-candidate rotor scan and a frozen orbital request. Run from the project root."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.atcs_orbital import design
from experiments.orbital_fast.planner import Planner
from experiments.persson_ldl import bench, problem


def verify_ldl():
    item = next(item for item in problem.inputs() if item.label == 'hover-00-w0.05')
    problem.prepare([item])
    full = bench.request(item, 'full')
    assert [candidate['T'] for candidate in full['candidates']] == list(range(6, 61))
    assert full['T'] == 39
    for label, result in [('full', full)] + [(m, bench.request(item, m)) for m in ('paces', 'strengthened')]:
        assert result['failed_candidates'] == 0
        assert result['T'] == full['T'] and result['J'] == full['J']
        np.testing.assert_array_equal(result['queue'], full['queue'])
        np.testing.assert_allclose(problem.validate_queue(item, result['T'], result['queue']), result['J'])
        print(f"Recursive-LDL {label:12s}  QPs={result['qps']:2}  T={result['T']}  J={result['J']:.12g}")


def verify_orbital():
    model = design.model()
    forecast = design.preview(0, model['cap'] + 1)
    full = Planner(model, mode='atcs').plan(design.X0, *forecast)
    screened = Planner(model, mode='screen').plan(design.X0, *forecast)
    assert full.horizon == screened.horizon == 8 and full.objective == screened.objective
    np.testing.assert_array_equal(full.inputs, screened.inputs)
    assert full.inputs.shape == (8, 3)
    print(f"Orbital ATCS / screen  LPs={full.solved_lps}/{screened.solved_lps}  T={full.horizon}  J={full.objective:.12g}")


if __name__ == '__main__':
    verify_ldl()
    verify_orbital()
