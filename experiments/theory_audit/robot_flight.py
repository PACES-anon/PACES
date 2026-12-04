"""Reconstruct the fourth accepted-pass nominal used by the 5.0 s flight certificate.

Use the frozen HOP tutorial checkout prepared by the reviewer runner, or set
HOP to that checkout. All 55 candidate values and prefix values are compared
with the flight archive before the local model is returned.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.inclined_flight import run as flight
import numpy as np
from reproduction import quadrotor_benchmark
from reproduction.prefix_lqr import Stage, recover_trajectory, search
from reproduction.quadrotor_derivatives import quad_jacobian
from experiments.bounded_quad.bounded_quad import MID, MIX, forces

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments/inclined_flight/data"


def _checkout(hop):
    if hop is None:
        hop = os.environ.get("HOP")
    if hop is None:
        candidates = (ROOT / "build/reviewer-dependencies/hop", ROOT / "upstream_hop")
        hop = next((p for p in candidates if (p / "ddp.py").is_file()), None)
    if hop is None:
        raise FileNotFoundError("Set HOP to the frozen HOP checkout or run scripts/reproduce_paces.py first.")
    path = Path(hop).resolve()
    revision = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                                      text=True)
    if revision != flight.HOP_COMMIT or changed:
        raise ValueError("The flight audit requires the clean HOP revision " + flight.HOP_COMMIT)
    return path


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def case(hop=None):
    """Return (x0, stages, min_horizon, time_price, chosen, scanned, horizon_cap)."""
    hop = _checkout(hop)
    with patch.object(sys, "path", [str(hop), *sys.path]):
        import ddp
        import lqr
        import systems
        import utils
        for module in (ddp, lqr, systems, utils):
            if Path(module.__file__).resolve().parent != hop:
                raise RuntimeError(f"{module.__name__} was imported from a different checkout")
        plant = systems.make_quadrotor(dt=flight.DT, N=flight.CAP)[0]
        now = flight.CURVE_RELEASE
        pose, = (r for r in _read(DATA / "prefix.csv") if float(r["time_s"]) == now)
        state = np.array([float(pose[k]) for k in ("x","y","z","vx","vy","vz","roll","pitch","yaw","p","q","r")])
        preview = min(now + flight.LOOKAHEAD, flight.DURATION)
        model, jacobian, _ = flight.make_model(plant, MIX, forces, MID, quad_jacobian, preview)
        z = np.r_[state - flight.ref(now), now - preview]
        plan, trials, _ = flight.solve_query(ddp, quadrotor_benchmark, model, z, jacobian, "PACES", "prefix")

        log, = (r for r in json.loads((DATA / "prefix_releases.json").read_text())
                if r["release_s"] == now)
        for field, key in (("T_star","T"), ("T_hist","accepted"),
                           ("scanned","scanned"), ("attempted_horizons","attempted")):
            if plan[field] != log[key]:
                raise ValueError(f"Reconstructed flight solve differs on {field}")
        last_accepted = max(i for i, trial in enumerate(trials) if trial[-1])
        if last_accepted+1 != log["accepted_pass"]:
            raise ValueError("Reconstructed flight solve received a different accepted pass")
        nominal_states, nominal_controls, chosen, _ = trials[last_accepted]

        # Use the figure runner's own model construction and independent Riccati
        # replay. Retain its Stage objects while it regenerates the full curve.
        stages = []
        def retain(*parts):
            stage = Stage(*parts)
            stages.append(stage)
            return stage

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "certificate.csv"
            summary = flight.audit_curve(path, model, jacobian, nominal_states, nominal_controls,
                                         chosen, retain, search, recover_trajectory, utils._wrap)
            rebuilt = _read(path)
    archived = _read(DATA / "certificate.csv")
    for name in ("t", "selected_T", "prefix_stopped_at"):
        if [r[name] for r in rebuilt] != [r[name] for r in archived]:
            raise ValueError(f"Rebuilt flight certificate differs on {name}")
    for name in ("endpoint_cost", "free_prefix_cost", "future_lower_bound", "incumbent"):
        np.testing.assert_allclose([float(r[name]) for r in rebuilt],
                                   [float(r[name]) for r in archived], rtol=0, atol=1e-10)
    scanned = log["scanned"][last_accepted]
    if (chosen, scanned, len(stages)) != (summary["T"], summary["K"], flight.CAP):
        raise ValueError("Inconsistent flight search decisions")
    x0 = np.zeros(13)
    full = search(x0, stages, flight.MINIMUM, flight.PRICE, stopping="off")
    if (full.horizon, full.scanned) != (chosen, flight.CAP):
        raise ValueError("Exhaustive and archived prefix flight decisions disagree")
    return x0, stages, flight.MINIMUM, flight.PRICE, chosen, scanned, flight.CAP
