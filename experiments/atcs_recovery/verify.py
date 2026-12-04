"""Check the complete force/state waveform against the timing host's exact replay."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from ..atcs_quad import run as base
from ..atcs_quad.plant import Plant
from .run import Feedback, gusts, schedule

COLUMNS = [
    "height_m",
    "vertical_speed_mps",
    "raw_total_N",
    "applied_total_N",
    "actual_total_N",
    "disturbance_mps2",
]
TOL = 1e-9


def same_metadata(expected, actual):
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(
            same_metadata(v, actual[k]) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(
            same_metadata(x, y) for x, y in zip(expected, actual)
        )
    if isinstance(expected, float):
        return abs(expected - actual) <= TOL
    return expected == actual


def verify(data, freeze=False):
    path = data / "traces.npz"
    if freeze and path.exists():
        raise FileExistsError("Canonical traces already exist")
    stored = {} if freeze else np.load(path, allow_pickle=False)
    worst = np.zeros(len(COLUMNS))
    exact = 0
    with gzip.open(data / "episodes.jsonl.gz", "rt") as stream:
        for (order, case, mode, budget), line in zip(schedule(), stream, strict=True):
            old = json.loads(line)
            digest = old.pop("trace_sha256")
            series = []

            class RecordedPlant(Plant):
                def step(self, motors):
                    result = super().step(motors)
                    series.append(
                        (
                            *self.state,
                            float(motors[0]) * 4,
                            self.accepted_motor_n.sum(),
                            self.motor_n.sum(),
                            self.external_acceleration,
                        )
                    )
                    return result

            f = Feedback(mode == "reanchored")
            fresh = base.episode(
                case,
                mode,
                budget,
                order,
                archive=old,
                dispatch=f,
                plant_factory=lambda c: RecordedPlant(
                    c, acceleration_samples=gusts()[str(c.seed)]
                ),
            )
            fresh["dispatch_audit"] = f.count
            local_digest = fresh.pop("trace_sha256")
            series = np.asarray(series, dtype="<f8")
            if (
                not same_metadata(old, fresh)
                or hashlib.sha256(series.tobytes()).hexdigest() != local_digest
            ):
                raise ValueError(
                    f"Episode ledger mismatch at {case.case_id} {mode} {budget} {order}"
                )
            if local_digest == digest:
                exact += 1
            if freeze:
                if local_digest != digest:
                    raise ValueError(
                        "Canonical trace must match the measured host byte-for-byte"
                    )
                stored[digest] = series
            else:
                canonical = stored[digest]
                if (
                    hashlib.sha256(canonical.tobytes()).hexdigest() != digest
                    or series.shape != canonical.shape
                ):
                    raise ValueError("Invalid archived trajectory")
                worst = np.maximum(worst, np.max(np.abs(series - canonical), axis=0))
                if np.max(worst) > TOL:
                    raise ValueError(f"Trajectory diverged at {case.case_id}: {worst}")
    if freeze:
        np.savez_compressed(path, **stored)
    else:
        stored.close()
    return dict(
        episodes=len(schedule()), exact=exact, units=COLUMNS, max_error=worst.tolist()
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--freeze-traces", action="store_true")
    args = cli.parse_args()
    print(json.dumps(verify(args.data, args.freeze_traces)))
