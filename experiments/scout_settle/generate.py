"""Build guarded Scout horizon planes from synthetic wheel states."""
import argparse
from dataclasses import replace
from pathlib import Path

from experiments.scout_turn.closed_loop import make_template
from experiments.scout_refine.duals import DualBank, DISTANCES, ANGLES, SPEEDS
from experiments.scout_screen.planner import ScreenPrepared
from experiments.adaptive_reach.planner import model_key
from .affine_cuts import compile_witness
import numpy as np


def additional_states():
    far = ((d,a,v,0.) for d in (.35,.5,.8,1.1,1.4,1.7,2.)
           for a in (0.,.45,.9,1.25) for v in (0.,.4,.75))
    near = ((d,a,v,diff) for d in (0., .1)
            for a in (0.,.35,.70,1.1,1.55,2.15,2.75,3.14)
            for v in (0.,.35) for diff in (-.7,-.3,0.,.3,.7))
    conditions = set()
    for d,a,v,diff in (*far,*near):
        l,r = np.clip([v-diff,v+diff],-.75,.75)
        conditions.add((-d,a,l,r,l,r))
    return sorted(conditions)


def midpoint_knots(knots):
    return np.sort(np.r_[knots,(knots[1:]+knots[:-1])/2])


def generate(out):
    case = make_template()
    planner = ScreenPrepared(case)
    original = DualBank(case)
    constants, coefficients = [], []
    def append(y):
        intercept, rhs = compile_witness(case, planner.horizons, y)
        constants.append(intercept)
        coefficients.append(rhs)
    for d in midpoint_knots(midpoint_knots(midpoint_knots(DISTANCES))):
        for a in midpoint_knots(ANGLES):
            for v in SPEEDS:
                append(original.interpolate(np.array([-d,a,v,v,v,v])))
    synthetic = additional_states()
    far_grid = {}
    for x in synthetic:
        anchor = replace(case, x0=np.array(x))
        rhs = case.A @ anchor.x0
        trajectory = []
        for h in planner.horizons:
            raw = planner.templates.raw_solution(anchor, int(h), rhs)
            trajectory.append(np.asarray(raw.z[:6*h]).reshape(h,6))
        y = np.concatenate(trajectory)
        append(y)
        if -x[0] >= .35:
            far_grid[(-x[0],x[1],x[2])] = y
    # Refine the longitudinal grid where translation dominates the cost and
    # generate supporting planes on the interpolation mesh before deployment.
    ds = (.35,.5,.8,1.1,1.4,1.7,2.)
    angles = (0.,.45,.9,1.25)
    for i in range(len(ds)-1):
        for j in range(len(angles)-1):
            for v in (0.,.4,.75):
                for t in (0.,.25,.5,.75,1.):
                    lo = (1-t)*far_grid[ds[i],angles[j],v] + t*far_grid[ds[i+1],angles[j],v]
                    hi = (1-t)*far_grid[ds[i],angles[j+1],v] + t*far_grid[ds[i+1],angles[j+1],v]
                    if 0. < t < 1.:
                        append(lo)
                        if j == len(angles)-2:
                            append(hi)
                    if t < 1. or i == len(ds)-2:
                        append(.5*(lo+hi))
    np.savez_compressed(out, model_key=model_key(case), constants=constants, coefficients=coefficients)
    print(f"{len(constants)} planes per horizon; {len(synthetic)*len(planner.horizons)} additional offline QPs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
