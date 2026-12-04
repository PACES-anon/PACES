"""Backtracking for deterministic dynamics and a cost evaluated at the chosen horizon."""

import numpy as np


def forward_prefix(F, X, U, xg, u_ref, Q, R, terminal, time_price, horizon,
                   feedforward, feedback, wrap_idx=None):
    """Roll the unchanged-control suffix only after the candidate improves cost.

    The caller supplies a dynamically consistent nominal trajectory. A successful
    trial must pass the original finite-state checks through the entire domain.
    """
    from ddp import cost_true
    from utils import _wrap

    def cost(states, inputs):
        return cost_true(states, inputs, xg, u_ref, Q, R, terminal,
                         time_price, horizon, wrap_idx)

    old_cost = cost(X, U)
    for step_size in (1.0, 0.5, 0.25, 0.1, 0.05):
        states = np.empty_like(X)
        states[0] = X[0]
        inputs = U.copy()
        for k in range(horizon):
            error = _wrap(states[k] - X[k], wrap_idx)
            inputs[k] = U[k] + feedback[k] @ error + step_size * feedforward[k]
            states[k + 1] = F(states[k], inputs[k])
            if not np.all(np.isfinite(states[k + 1])):
                break
        else:
            # Only the active prefix enters the fixed-horizon objective.
            trial_cost = cost(states[:horizon + 1], inputs[:horizon])
            if trial_cost < old_cost:
                for k in range(horizon, len(U)):
                    states[k + 1] = F(states[k], inputs[k])
                    if not np.all(np.isfinite(states[k + 1])):
                        break
                else:
                    return states, inputs, trial_cost, True
    return X, U, old_cost, False
