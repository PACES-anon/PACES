"""Interpolate equality multipliers on a synthetic grid and re-evaluate their dual values."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.adaptive_reach.planner import model_key
from experiments.scout_screen.dual import _box_minimum, EPS, TINY
from experiments.scout_screen.planner import ScreenPrepared
from experiments.multistep_reach import scout

BANK = Path(__file__).with_name("dual_bank.npz")
DISTANCES = np.array([.65, .95, 1.25, 1.55, 1.85])
ANGLES = np.array([0., .15, .35, .60])
SPEEDS = np.array([0., .27, .52, .75])


def generate(out):
    case = next(c for c in scout.cases() if c.umax[0] == 1.)
    planner = ScreenPrepared(case, scout)
    shape = (len(DISTANCES), len(ANGLES), len(SPEEDS), sum(planner.horizons), len(case.x0))
    witnesses = np.empty(shape, dtype=np.float32)
    for i, distance in enumerate(DISTANCES):
        for j, angle in enumerate(ANGLES):
            for k, speed in enumerate(SPEEDS):
                x = np.array([-distance, angle, speed, speed, speed, speed])
                anchor = replace(case, x0=x)
                rhs = case.A @ x
                y = []
                for h in planner.horizons:
                    sol = planner.templates.raw_solution(anchor, int(h), rhs)
                    y.append(np.asarray(sol.z[:6*h]).reshape(h, 6))
                witnesses[i,j,k] = np.concatenate(y)
    np.savez_compressed(out, witnesses=witnesses, model_key=model_key(case))


def _cell(knots, value):
    i = int(np.clip(np.searchsorted(knots, value)-1, 0, len(knots)-2))
    return i, float(np.clip((value-knots[i])/(knots[i+1]-knots[i]), 0., 1.))


class DualBank:
    def __init__(self, case, path=BANK):
        self.witnesses = None
        with np.load(path, allow_pickle=False) as data:
            if str(data["model_key"]) != model_key(case):
                return
            w = data["witnesses"]
        self.horizons = np.arange(case.first, case.cap+1)
        self.end = np.cumsum(self.horizons) - 1
        self.begin = self.end - self.horizons + 1
        running = np.ones(self.end[-1]+1, dtype=bool)
        running[self.end] = False
        self.running = np.flatnonzero(running)
        if w.shape != (len(DISTANCES),len(ANGLES),len(SPEEDS),self.end[-1]+1,len(case.x0)):
            raise ValueError("Unexpected dual grid shape")
        self.witnesses = w

    def interpolate(self, x):
        d, a, s = (_cell(knots, v) for knots,v in (
            (DISTANCES, -x[0]), (ANGLES, abs(x[1])), (SPEEDS, .5*(x[2]+x[3]))))
        i, v = d
        j, t = a
        k, u = s
        # The interpolant supplies arbitrary real dual multipliers. Quantizing
        # them changes tightness only; evaluate the actual stored result below.
        block = self.witnesses[i:i+2, j:j+2, k:k+2]
        w = np.array([1-v,v])[:,None,None] * np.array([1-t,t])[None,:,None] * np.array([1-u,u])
        y = np.einsum("ijk,ijknm->nm", w, block)
        if x[1] < 0.:
            y = y[:, [0,1,3,2,5,4]]
            y[:,1] *= -1.
        return y

    def lower(self, case):
        y = self.interpolate(case.x0)
        n, cap = len(case.x0), case.cap
        abs_y = np.abs(y)
        dot_slack = 8*(n+2)*EPS
        inputs = _box_minimum(case.r, -y@case.B, dot_slack*(abs_y@np.abs(case.B))+TINY,
                              case.umin, case.umax)
        k = self.running
        states = np.empty(len(y))
        z = y[k] - y[k+1]@case.A
        err = dot_slack*(abs_y[k]+abs_y[k+1]@np.abs(case.A)) + TINY
        states[k] = _box_minimum(case.q, z, err, case.xmin, case.xmax)
        y_end = y[self.end]
        states[self.end] = _box_minimum(case.qf, y_end, np.zeros_like(y_end), case.xmin, case.xmax)
        x, start = case.x0, self.begin
        initial = .5*(np.square(x)@case.q)
        clock = case.price*self.horizons
        total = np.add.reduceat(inputs+states, start)
        absolute = np.add.reduceat(np.abs(inputs)+np.abs(states), start)
        rhs_size = abs_y[start]@(np.abs(case.A)@np.abs(x))
        guard = (8*(cap+n+2)*EPS)*(absolute+rhs_size+np.abs(clock)+abs(initial)+1.)
        values = initial + clock - y[start]@(case.A@x) + total - guard
        return np.where(np.isfinite(values), values, -np.inf)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    generate(cli.parse_args().out)
