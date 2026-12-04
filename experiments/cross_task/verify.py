"""Verify every measured dispatch and plant sample, allowing only roundoff when replayed elsewhere."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .design import digest, schedule
from .run import run_episode


def same(expected, actual):
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(
            same(v, actual[k]) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(
            same(v, w) for v, w in zip(expected, actual)
        )
    if isinstance(expected, float):
        return abs(expected - actual) <= 1.0e-9
    return expected == actual


def verify(folder, save=False):
    filename = folder / "waveforms.npz"
    if save and filename.exists():
        raise FileExistsError(
            "Canonical waveforms must be generated in a fresh archive"
        )
    waveforms = {} if save else np.load(filename, allow_pickle=False)
    errors = {"rotor": 0.0, "arm": 0.0}
    exact = 0
    count = 0
    with gzip.open(folder / "episodes.jsonl.gz", "rt") as source:
        for (order, c, arm, budget), line in zip(schedule(), source, strict=True):
            old = json.loads(line)
            new, series = run_episode(c, arm, budget, order, archive=old)
            old_sha = old.pop("trace_sha256")
            new_sha = new.pop("trace_sha256")
            if not same(old, new):
                raise AssertionError(
                    (
                        c.case_id,
                        arm,
                        budget,
                        order,
                        "ledger",
                        [k for k in old if not same(old[k], new.get(k))],
                    )
                )
            exact += int(old_sha == new_sha)
            count += 1
            if save:
                if old_sha != new_sha:
                    raise AssertionError(
                        "Waveforms must be generated on the collection environment and match exactly"
                    )
                waveforms[old_sha] = series.astype("<f8")
            else:
                saved = waveforms[old_sha]
                if saved.shape != series.shape or digest(saved) != old_sha:
                    raise AssertionError("Archived waveform shape/hash mismatch")
                errors[c.robot] = max(
                    errors[c.robot], float(np.max(np.abs(saved - series)))
                )
                if errors[c.robot] > 1e-9:
                    raise AssertionError(
                        (c.case_id, arm, budget, order, "waveform", errors[c.robot])
                    )
    if save:
        np.savez_compressed(filename, **waveforms)
    else:
        waveforms.close()
    return dict(episodes=count, bit_identical=exact, max_abs_error=errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--save-waveforms", action="store_true")
    args = p.parse_args()
    print(json.dumps(verify(args.data, args.save_waveforms)))
