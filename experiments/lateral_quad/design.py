"""Blinded inputs for the second lateral-quadrotor study. SI units throughout."""
from dataclasses import asdict
from functools import lru_cache
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from ..cross_task import design as old
from ..cross_task.tasks import Case, TICKS, PERIOD, reference, disturbances

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"
TASKS = ("rotor_brake", "rotor_intercept")


def generated():
    for task in TASKS:
        for i in range(8):
            # Two replicates per (side, vertical offset); resample, do not reflect data.
            side = (1, -1)[i % 2]
            vertical = (-1, 1)[i // 2 % 2]
            seed = 817013 + i
            rng = np.random.default_rng(seed)
            x = (side*rng.uniform(.72, 1.20), 1.5+vertical*rng.uniform(.35,.62),
                 side*rng.uniform(.04,.12),side*rng.uniform(.28,.60),
                 vertical*rng.uniform(.08,.26),side*rng.uniform(.03,.14))
            yield Case(f"holdout-{task}-{i+1:02}", "rotor", task, seed, x, side)


def freeze(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty directory.")
    out.mkdir(parents=True, exist_ok=True)
    model = old.frozen_model("rotor")
    cs = list(generated())
    ts = np.arange(TICKS//PERIOD+model["cap"]+1)*model["dt"]
    arrays = {c.case_id+"_"+name: np.asarray(a, dtype="<f8") for c in cs
              for name,a in (("load", disturbances(c)), ("ref", reference(c, ts)))}
    np.savez_compressed(out/"holdout.npz", **arrays)
    old.write_json(out/"design.json", {
        "role": "Evaluation only; no controller tuning on holdout outcomes.",
        "original_design_sha256": hashlib.sha256((old.INPUT/"design.json").read_bytes()).hexdigest(),
        "original_arrays_sha256": hashlib.sha256((old.INPUT/"inputs.npz").read_bytes()).hexdigest(),
        "days_or_repetitions_independent": False,
        "cases": [asdict(c) for c in cs], "arrays_sha256": {k:old.digest(a) for k,a in arrays.items()},
        "candidate_horizons": [1,24], "budgets_ms": [50,100], "order": ["primary","reverse"],
        "primary": "revised ATCS vs PACES, shared predictor, controller and terminal policy",
        "scheduled_slots_per_episode": 40, "release_s": 0.15, "physics_s": 0.005,
        "duration_s":6.0, "dwell_s":0.5, "thresholds":model["thresholds"].tolist(),
        "holdout": "Eight independent starts/gusts in the original envelope, each reused across both reference tasks. Two per left/right x above/below stratum.",
        "audit": "Check the paired search on matched inputs; report horizon, feasibility, objective and entire physical four-motor queue. Tolerance 1e-7 absolute.",
    })


@lru_cache
def manifest():
    d = json.loads((INPUT/"design.json").read_text())
    for key, name in (("original_design_sha256","design.json"),("original_arrays_sha256","inputs.npz")):
        if hashlib.sha256((old.INPUT/name).read_bytes()).hexdigest() != d[key]:
            raise ValueError("Original cross-task inputs changed")
    return d


@lru_cache
def cohorts():
    return {"original": tuple(c for c in old.frozen_cases() if c.robot=="rotor"),
            "holdout":tuple(Case(**c) for c in manifest()["cases"])}


@lru_cache
def sealed():
    with np.load(INPUT/"holdout.npz",allow_pickle=False) as f:
        arrays = {k:f[k] for k in f.files}
    if {k:old.digest(a) for k,a in arrays.items()} != manifest()["arrays_sha256"]:
        raise ValueError("Holdout array digest mismatch")
    for a in arrays.values():
        a.flags.writeable=False
    return arrays


def bank(case):
    return sealed() if case.case_id.startswith("holdout-") else old.programs()


def load(case):
    return bank(case)[case.case_id+"_load"]


def preview(case,slot):
    return bank(case)[case.case_id+"_ref"][slot:slot+old.frozen_model("rotor")["cap"]+1]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    freeze(p.parse_args().out)
