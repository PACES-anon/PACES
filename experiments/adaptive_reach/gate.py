"""Frozen physical-state trigger developed on the original 82 observations/settings."""

from math import sqrt


def enable(case):
    """Select a bound. The planner still applies an admissible stopping test."""
    if case.B.shape != (6, 2):
        return False
    displacement, heading, left_speed, right_speed = case.x0[:4]
    speed = float(case.xmax[2])
    acceleration = float(case.umax[0])
    if max(abs(left_speed), abs(right_speed)) > .2 * speed:
        return False

    # Convert heading error to side-wheel travel using the predictor track width.
    track = case.dt / abs(case.A[1, 2])
    translation = abs(displacement)
    rotation = .5 * track * abs(heading)
    if min(translation, rotation) > .075 * max(translation, rotation):
        return False

    # Rest-to-rest travel time of the farther wheel on a speed/acceleration
    # limited profile. At a nonzero approach speed this is a trigger feature.
    distance = translation + rotation
    if distance <= speed**2 / acceleration:
        travel_time = 2 * sqrt(distance / acceleration)
    else:
        travel_time = distance / speed + speed / acceleration
    available = case.cap * case.dt
    return bool(.25 * available <= travel_time <= .65 * available)
