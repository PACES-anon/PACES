"""Position and heading references from a dock-tangent constant-curvature arc."""
import math

from experiments.scout_mujoco.planner import SPEED_CAP, TRACK

# A three-release preview of wheel-feasible nominal arc travel.
PREVIEW_S = .6


def docking_arc(x, y):
    """Signed path length and initial tangent of the short arc ending at (0,0,0).

    For a differential drive, the chord bearing is midway between the two
    tangent headings (modulo pi for reverse motion). The dock heading is zero.
    Choose the forward or reverse branch with absolute heading change <= pi.
    """
    radius = math.hypot(x, y)
    if radius == 0.:
        return 0., 0., 0.
    direction = 1. if x <= 0. else -1.
    beta = math.atan2(-direction*y, -direction*x)
    sinc = math.sin(beta)/beta if beta else 1.
    length = direction*radius/sinc
    initial_heading = 2.*beta
    curvature = -initial_heading/length
    return length, initial_heading, curvature


def geometry(obs, curved):
    """Return signed longitudinal error and world-frame approach heading."""
    x, y, yaw, _, _ = obs
    if not curved:
        bearing = math.atan2(-y, -x) if math.hypot(x,y) else 0.
        return x*math.cos(yaw) + y*math.sin(yaw), bearing
    length, heading, curvature = docking_arc(x, y)
    # v_l,r = v(1 +/- track*curvature/2). The wheel cap limits chassis
    # travel on the arc. Suppress translation when the chassis faces away.
    progress_cap = PREVIEW_S*SPEED_CAP/(1. + .5*TRACK*abs(curvature))
    facing = max(0., math.cos(yaw-heading))
    progress = math.copysign(min(abs(length), progress_cap), length)*facing**2
    return -progress, heading
