"""Validate the independent fixed-horizon iLQR feedback/rollout implementation."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from docking_mpc import GOAL, Q, QF, R, TIME_COST, ZERO_INPUT, exogenous, model
from fixed_ilqr import solve_fixed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hop", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.hop.resolve()))
    from ddp import solve_hop

    for T in (12, 30):
        mx = mu = 0.0
        for seed in range(20):
            x0 = exogenous(seed)[0]
            arg = (model, x0, GOAL, ZERO_INPUT, Q, R, QF, TIME_COST, T, T, T)
            ours = solve_fixed(*arg, max_iter=1, wrap_idx=[2], horizon=T)
            ref = solve_hop(*arg, max_iter=1, wrap_idx=[2])
            mx = max(mx, float(np.max(np.abs(ours["X"] - ref["X"]))))
            mu = max(mu, float(np.max(np.abs(ours["U"] - ref["U"]))))
        print(json.dumps({"T": T, "seeds": 20, "max_state_diff": mx, "max_control_diff": mu}))
        if max(mx, mu) > 1e-6:
            raise AssertionError("fixed-horizon integration mismatch")


if __name__ == "__main__":
    main()
