"""Unchanged original orbital task plus prespecified unseen disturbance streams.

The initial state, reference phase, gain, constraints, sampling and thresholds
are inherited exactly from the frozen Automatica-task reconstruction. New
streams change only the independent bounded disturbance samples.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..atcs_orbital import design as original

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
COHORTS = ("original", "new")


@dataclass(frozen=True)
class Case:
    case_id: str
    seed: int
    x0: tuple
    cohort: str


def generated():
    old = tuple(Case(c.case_id, c.seed, c.x0, "original") for c in original.cases())
    new = tuple(
        Case(f"orbital_new_{i:02d}", 2026111200 + i, original.X0, "new")
        for i in range(12)
    )
    return old + new


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def manifest():
    protocol = json.loads((INPUTS / "design.json").read_text())
    for name, expected in protocol["original_files_sha256"].items():
        if digest(original.HERE / name) != expected:
            raise ValueError(f"Original orbital input changed: {name}")
    for name, expected in protocol["files_sha256"].items():
        if digest(INPUTS / name) != expected:
            raise ValueError(f"New orbital input changed: {name}")
    return protocol


def cases(cohort="all"):
    if cohort not in (*COHORTS, "all"):
        raise ValueError(f"Unknown cohort: {cohort}")
    all_cases = tuple(
        Case(**dict(item, x0=tuple(item["x0"]))) for item in manifest()["cases"]
    )
    return (
        all_cases
        if cohort == "all"
        else tuple(c for c in all_cases if c.cohort == cohort)
    )


def model():
    manifest()
    return original.model()


def preview(slot, count):
    return original.preview(slot, count)


def cone(slot):
    return original.cone(slot)


def reference(slot):
    return original.reference(slot)


def load(case):
    case_id = case if isinstance(case, str) else case.case_id
    frozen = {c.case_id: c for c in cases()}
    if case_id not in frozen:
        raise ValueError(f"Unknown orbital case: {case_id}")
    if frozen[case_id].cohort == "original":
        return original.load(case_id)
    with np.load(INPUTS / "new_disturbances.npz", allow_pickle=False) as archive:
        return archive[case_id].copy()


def freeze(out=INPUTS):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Freeze only into an empty folder")
    out.mkdir(parents=True, exist_ok=True)
    all_cases = generated()
    data = {
        c.case_id: np.random.Generator(np.random.PCG64(c.seed)).uniform(
            -original.W, original.W, size=(original.MAX_SLOTS, 6)
        )
        for c in all_cases
        if c.cohort == "new"
    }
    np.savez_compressed(out / "new_disturbances.npz", **data)
    original_files = (
        "design.py",
        "inputs/design.json",
        "inputs/model.npz",
        "inputs/disturbances.npz",
    )
    protocol = {
        "purpose": "Frozen evaluation streams for optimizing orbital search, no model or controller retuning",
        "cases": [asdict(c) for c in all_cases],
        "original_streams": 12,
        "new_streams": 12,
        "distinct_initial_states": 1,
        "new_stream_generation": "Independent numpy PCG64 uniform samples over the unchanged original W box",
        "same_reference_and_constraints": True,
        "sampling_s": original.DT_S,
        "max_slots": original.MAX_SLOTS,
        "deadlines_ms": [50, 100],
        "timing_orders": ["primary", "reverse"],
        "success_rule": "Unchanged: applied N=1, G+W membership, no sampled cone or raw input violation",
        "terminal_membership_tolerance_normalized": 1e-9,
        "constraint_tolerance_normalized": 1e-7,
        "new_stream_role": "Evaluation only; freeze before new-stream closed-loop outcomes",
        "original_files_sha256": {
            name: digest(original.HERE / name) for name in original_files
        },
        "files_sha256": {"new_disturbances.npz": digest(out / "new_disturbances.npz")},
    }
    (out / "design.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=INPUTS)
    freeze(cli.parse_args().out)
