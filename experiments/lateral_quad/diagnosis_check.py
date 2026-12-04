"""Verify archived factorial inputs, every controller release, physics samples and capture criteria."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from ..cross_task.design import digest, frozen_cases, frozen_model, programs
from ..cross_task.tasks import PERIOD, metrics
from .diagnosis import CLASSES, HERE, KINDS, POLICIES, LinearMidpoint


def check(out):
    cases = {case.case_id: case for case in frozen_cases() if case.robot == "rotor"}
    m = frozen_model("rotor")
    with gzip.open(out / "episodes.jsonl.gz", "rt") as f:
        episodes = [json.loads(line) for line in f]
    groups = [
        (p, d, k, "exact" if d == "linear" else "midpoint")
        for p in POLICIES
        for d in KINDS
        for k in (True, False)
    ]
    groups += [(p, "linear", k, "midpoint") for p in POLICIES for k in (True, False)]
    expected = {(cid, *group) for cid in cases for group in groups}
    np.testing.assert_equal(len(episodes), len(expected))
    with np.load(out / "traces.npz", allow_pickle=False) as store:
        for r in episodes:
            cid, _p, d, k, i = key = tuple(
                r[n] for n in ("case_id", "policy", "dynamics", "lag", "integrator")
            )
            expected.remove(key)
            case = cases[cid]
            trace = store[r["trace_sha256"]]
            np.testing.assert_equal(digest(trace), r["trace_sha256"])
            loads = programs()[cid + "_load"]
            sim = (
                LinearMidpoint(case, m, loads, k)
                if d == "linear" and i == "midpoint"
                else CLASSES[d, k](case, m, loads)
            )
            by_tick = {q["slot"] * PERIOD: q for q in r["queries"]}
            for tick in range(len(trace)):
                if tick % PERIOD == 0:
                    q = by_tick[tick]
                    np.testing.assert_allclose(
                        sim.actual, q["initial_actual"], rtol=0, atol=1e-10
                    )
                    u = q["command"]
                sim.step(u)
                sample = np.r_[sim.state, sim.raw, sim.applied, sim.actual, loads[tick]]
                np.testing.assert_allclose(sample, trace[tick], rtol=0, atol=1e-9)
            result = metrics(
                case,
                m,
                np.vstack((case.x0, trace[:, :6])),
                trace[:, 6:8],
                trace[:, 8:10],
                trace[:, 10:12],
            )
            for name in ("success", "steps", "terminal", "violation_events"):
                np.testing.assert_equal(result[name], r[name])
    with (out / "factorial.csv").open() as f:
        for row in csv.DictReader(f):
            subset = [
                r
                for r in episodes
                if r["policy"] == row["policy"]
                and r["dynamics"] == row["dynamics"]
                and r["lag"] == (row["lag"] == "True")
                and (r["dynamics"] != "linear" or r["integrator"] == "exact")
            ]
            for name, value in (
                ("n", len(subset)),
                ("successes", sum(r["success"] for r in subset)),
                ("exits", sum(r["terminal"] == "envelope" for r in subset)),
                ("outside_W", sum(r["outside_W"] for r in subset)),
            ):
                np.testing.assert_equal(int(row[name]), value)
    print(
        f"Replayed {len(episodes)} original-case factorial and integration-sensitivity episodes."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "diagnosis_data")
    check(ap.parse_args().out)
