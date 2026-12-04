"""Allocate longitudinal reference travel after reserving wheel speed for turning."""
import math

from experiments.scout_mujoco.planner import SPEED_CAP, TAU, TRACK
from experiments.scout_refine.guidance import RELEASE_S, WHEEL_ACCELERATION_MPS2, RefinedGuidance

# Look ahead four release periods plus the nominal wheel response time.
TRAVEL_PREVIEW_S = 4 * RELEASE_S + TAU
YAW_ACCELERATION = 2 * WHEEL_ACCELERATION_MPS2 / TRACK


class SettlingGuidance(RefinedGuidance):
    """Retain phased capture and cap the approach reference using yaw demand."""

    def __call__(self, obs):
        state = super().__call__(obs)
        if self.phase == "approach":
            # A rest-to-rest triangular yaw-rate profile has peak sqrt(alpha*|e|).
            # |v| + track*|omega|/2 <= wheel-speed cap for a symmetric drive.
            peak_rate = min(2*SPEED_CAP/TRACK, math.sqrt(YAW_ACCELERATION*abs(state[1])))
            speed = max(0., SPEED_CAP - .5*TRACK*peak_rate)
            # Travel over a fixed preview plus stopping distance. This modifies
            # the requested displacement, while the QP computes all commands.
            travel = TRAVEL_PREVIEW_S*speed + speed**2/(2*WHEEL_ACCELERATION_MPS2)
            state[0] = math.copysign(min(abs(state[0]), travel), state[0])
        return state
