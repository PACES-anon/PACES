"""Rebuild the held-out optimizers from paired observations and the two original models."""

from dataclasses import replace
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.multistep_reach import flight, scout

OBSERVATIONS = Path(__file__).with_name("observations")
DOCK_SEEDS = range(8600, 8624)
FLIGHT_SEEDS = range(8800, 8808)
ROUTES = ("ellipse", "harmonic")
LAP_FRACTIONS = (.1, .3, .5, .7, .9)


@lru_cache(maxsize=1)
def _templates():
    # Only the common physical model/weights are reused. Every x0 is replaced.
    return flight.cases()[0], scout.cases()[0]


def scout_case(name, observation, target, acceleration):
    """Convert a measured five-state observation to the shared local Scout stop model."""
    obs = np.asarray(observation, dtype=float)
    goal = np.asarray(target, dtype=float)
    if (obs.shape != (5,) or goal.shape != (3,) or not np.isfinite(obs).all()
            or not np.isfinite(goal).all() or acceleration <= 0):
        raise ValueError("Invalid Scout observation, stop target or acceleration")
    along = (obs[0] - goal[0])*np.cos(obs[2]) + (obs[1] - goal[1])*np.sin(obs[2])
    angle = np.arctan2(np.sin(obs[2] - goal[2]), np.cos(obs[2] - goal[2]))
    return replace(_templates()[1], name=name, x0=np.array([along, angle, *obs[3:5], *obs[3:5]]),
                   umin=np.full(2, -acceleration), umax=np.full(2, acceleration))


def _flight_cases():
    base, _ = _templates()
    for seed in FLIGHT_SEEDS:
        rng = np.random.default_rng(seed)
        mild = seed < 8804
        lo, hi, zlo, zhi, v, tilt, yaw = ((.2, .6, .25, .65, .1, .04, .08) if mild
                                          else (1.1, 2.2, 1.1, 2.2, .3, .12, .12))
        error = np.zeros(12)
        error[:2] = rng.choice([-1., 1.], 2) * rng.uniform(lo, hi, 2)
        error[2] = rng.uniform(zlo, zhi)
        error[3:6] = rng.uniform(-v, v, 3)
        error[6:8] = rng.uniform(-tilt, tilt, 2)
        error[8] = rng.uniform(-yaw, yaw)
        for price in (.05, .2):
            label = "mild" if mild else "demanding"
            yield flight, replace(base, name=f"flight_{label}_{seed}_w{price:g}", x0=error, price=price)


def heldout(directory=OBSERVATIONS):
    """Return (platform, Case) pairs; the archived observation replay requires no simulator."""
    directory = Path(directory)
    cases = list(_flight_cases())
    dock = json.loads((directory/"resets.json").read_text())
    if [r["seed"] for r in dock] != list(DOCK_SEEDS):
        raise ValueError("Incomplete held-out dock archive")
    for row in dock:
        for a in scout.ACCELERATIONS:
            name = f"scout-dock-{row['seed']}-a{a:g}"
            cases.append((scout, scout_case(name, row["observation"], np.zeros(3), a)))
    for route in ROUTES:
        with gzip.open(directory/f"{route}.json.gz", "rt") as fp:
            record = json.load(fp)
        if record["route"] != route:
            raise ValueError(f"Mislabeled course: {route}")
        lap = record["lap_releases"]
        stride = round(scout.LOOKAHEAD_S / record["dt"])
        for fraction in LAP_FRACTIONS:
            k = round(lap*fraction)
            observation = record["observations"][k]
            target = record["reference"][k+stride][:3]
            for a in scout.ACCELERATIONS:
                name = f"scout-route-{route}-{round(100*fraction):02d}pct-a{a:g}"
                cases.append((scout, scout_case(name, observation, target, a)))
    if len(cases) != 84 or len({c.name for _, c in cases}) != len(cases):
        raise ValueError("Expected 84 unique planning inputs")
    return cases
