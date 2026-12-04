"""Scout pose-to-QP guidance for a fixed docking pose at the origin."""
import math

import numpy as np

from .predictor import geometry

# Same blending radii as the screened docking baseline.
BLEND_INNER_M = .12
APPROACH_M = .35
# The 12 cm terminal position tolerance also defines the exit hysteresis.
ALIGN_ENTER_M = .08
ALIGN_EXIT_M = .12
ACQUIRE_PROGRESS_M = .16
VELOCITY_DAMPING_S = .35
REVERSE_COS = -math.cos(math.pi/6)


class Guidance:
    """Episode-local phase with identical six-state QP and wheel measurements."""

    def __init__(self, curved, capture):
        self.curved = curved
        self.capture = capture
        self.phase = "approach"

    def __call__(self, obs):
        x, y, yaw, left, right = obs
        distance = math.hypot(x, y)
        along, approach_heading = geometry(obs, self.curved)
        if self.capture and distance <= ALIGN_ENTER_M:
            self.phase = "align"
        elif self.capture and self.phase == "align" and distance > ALIGN_EXIT_M:
            self.phase = "acquire"
        elif self.capture and self.phase == "approach" and distance <= APPROACH_M:
            self.phase = "acquire"
        if self.phase == "align":
            along = x*math.cos(yaw) + y*math.sin(yaw) + VELOCITY_DAMPING_S*(left + right)/2
            target_heading = 0.
        elif self.phase == "acquire":
            target_heading = approach_heading
            # Bidirectional parking can use the same tangent with the chassis
            # facing the opposite way. Reverse only within 30 degrees of
            # the antipodal tangent, avoiding sign flips near a sideways approach.
            if math.cos(yaw - target_heading) < REVERSE_COS:
                target_heading = math.remainder(target_heading + math.pi, 2*math.pi)
                # Evaluate available progress along the chosen reverse tangent.
                # The arc preview otherwise suppresses a chassis facing away.
                along, _ = geometry((x, y, yaw + math.pi, left, right), self.curved)
            facing = max(0., math.cos(yaw - target_heading))
            progress_sign = x*math.cos(target_heading) + y*math.sin(target_heading)
            along = math.copysign(min(abs(along), ACQUIRE_PROGRESS_M), progress_sign) * facing * facing
            along += VELOCITY_DAMPING_S * (left + right)/2
        else:
            weight = min(1., max(0., (distance - BLEND_INNER_M) / (APPROACH_M - BLEND_INNER_M)))
            target_heading = weight * approach_heading
        heading_error = math.remainder(yaw - target_heading, 2 * math.pi)
        return np.array([along, heading_error, left, right, left, right])
