"""Outcome-blind retained and prospective cold-start input registration."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import random

from experiments.certificate_reuse import run as old

SEED = 2026111601
NEW_COUNT = 48


def samples():
    """Keep the 144 old inputs verbatim and append 24 opposite-direction pairs.

    Difficulty is a design intention: simultaneous displacement, outward speed,
    and nonzero attitude. No output, success flag, or timing is consulted.
    Every coordinate remains inside the original cold-state coordinate envelope.
    """
    retained = old.frozen_samples()
    cold = [s["state"] for s in retained if s["previous_controls"] is None]
    lo = [min(x[j] for x in cold) for j in range(12)]
    hi = [max(x[j] for x in cold) for j in range(12)]
    rng = random.Random(SEED)
    prospective = []
    for pair in range(NEW_COUNT//2):
        # Shared magnitudes create explicit left/right antithetic pairs. Use
        # symmetric ranges for signed coordinates to keep both in the envelope.
        extent = [min(abs(lo[j]), abs(hi[j])) for j in range(12)]
        base = [0.0]*12
        base[0] = extent[0]*rng.uniform(.72, .96)
        base[1] = extent[1]*rng.uniform(.72, .96)*(1 if pair % 2 else -1)
        base[2] = lo[2]+(hi[2]-lo[2])*rng.uniform(.55, .9)
        base[3] = extent[3]*rng.uniform(.25, .85)
        base[4] = extent[4]*rng.uniform(.25, .85)*(1 if pair % 2 else -1)
        base[5] = rng.uniform(lo[5]*.75, hi[5]*.75)
        for j in range(6, 9):
            base[j] = extent[j]*rng.uniform(.25, .85)*rng.choice((-1, 1))
        for side in (-1, 1):
            state = base.copy()
            for j in (0, 1, 3, 4, 6, 7, 8):
                state[j] *= side
            label = "left" if side < 0 else "right"
            value = {"case_id": f"prospective_{pair:02d}_{label}",
                     "start_id": f"prospective_{pair:02d}_{label}",
                     "condition": "multiaxis_cold", "cycle": 0,
                     "state": state, "previous_controls": None,
                     "elapsed_stages": 0}
            value["input_sha256"] = old.input_hash(value)
            prospective.append(value)
    assert len({s["input_sha256"] for s in prospective}) == NEW_COUNT
    assert not {s["input_sha256"] for s in prospective}.intersection(
        s["input_sha256"] for s in retained)
    assert all(lo[j] <= s["state"][j] <= hi[j]
               for s in prospective for j in range(12))
    return deepcopy(retained)+prospective


def cohort(sample):
    if sample["case_id"].startswith("prospective_"):
        return "prospective_cold"
    return "retained_cold" if sample["previous_controls"] is None else "retained_warm"


def prepare(out):
    """Write the complete prospective set before measuring any of its outputs."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"inputs.json").exists() or (out/"input_registration.json").exists():
        raise FileExistsError("Input registration exists; use it without overwriting")
    values = samples()
    old.write(out/"inputs.json", values)
    old.write(out/"input_registration.json", {
        "schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED, "retained_count": 144, "prospective_count": NEW_COUNT,
        "inputs_sha256": old.digest(out/"inputs.json"),
        "generator_sha256": old.digest(__file__),
        "retained_inputs_sha256": old.digest(old.BASELINE/"inputs.json"),
        "cohorts": {k: sum(cohort(s) == k for s in values) for k in
                    ("retained_cold", "retained_warm", "prospective_cold")},
        "prospective_rule": "24 left/right pairs; simultaneous outer-envelope x/y displacement, outward x/y speed, nonzero attitude; all 12 coordinates within retained cold-state envelope",
        "selection_rule": "Outcome-blind; all 48 prospective inputs retained, including failures. No test-output tuning or replacement.",
        "scope": "Frozen per-request inputs; no new closed-loop or 5-ms first-command claim"})
    return values


def check(out):
    out = Path(out)
    values, reg = old.read(out/"inputs.json"), old.read(out/"input_registration.json")
    if reg["inputs_sha256"] != old.digest(out/"inputs.json") or values != samples():
        raise ValueError("Registered input values or generator identity changed")
    if reg["generator_sha256"] != old.digest(__file__):
        raise ValueError("Registered input generator changed")
    return values
