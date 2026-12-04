"""Anticipate residual translation before steering onto the Scout docking target."""
import math

from experiments.scout_mujoco.planner import TAU
from experiments.scout_mujoco.run import PERIOD_NS
from experiments.scout_turn.guidance import Guidance

# The paired Scout wheel QP permits 1 m/s² acceleration on each side.
WHEEL_ACCELERATION_MPS2 = 1.0
RELEASE_S = PERIOD_NS / 1e9


class RefinedGuidance(Guidance):
    """Retain phased capture and steer from a nominal straight braking preview."""

    def __init__(self):
        super().__init__(curved=False, capture=True)

    def __call__(self, obs):
        state = super().__call__(obs)
        x, y, yaw, left, right = obs
        forward = (left + right) / 2
        c, s = math.cos(yaw), math.sin(yaw)
        if self.phase == "approach":
            # Uniform speed during the release and lag, then uniform braking.
            # The forecast defines a reference. The contact plant and wheel QP
            # both retain their original dynamics, limits and timing.
            travel = (RELEASE_S + TAU) * forward
            travel += forward * abs(forward) / (2 * WHEEL_ACCELERATION_MPS2)
            px, py = x + travel * c, y + travel * s
            if px * c + py * s < 0.:
                bearing = math.atan2(-py, -px)
                state[1] = math.remainder(yaw - bearing, 2 * math.pi)
        elif self.phase == "align":
            # Damp the residual longitudinal displacement over the wheel
            # response time; a full acquisition lead can excite the stopped base.
            state[0] = x*c + y*s + TAU * forward
        return state
