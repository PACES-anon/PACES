"""Reconstruct the logged PACES Scout Mini query released at 25.2 seconds.

The return-course archive supplies the physical observation and the selected
horizon. The original controller builds its nominal reference and stage
linearizations. case() materializes just the observed prefix for a witness.
Run this module to compare all 55 candidate costs with the archived full scan.
"""

import csv
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.scout_return_course import run as course
from reproduction.prefix_lqr import search

DATA = ROOT / "experiments/scout_return_course/data"
RELEASE_S = 25.2
PHYSICAL_STATE = ("x", "y", "yaw", "left_m_s", "right_m_s")


def csv_rows(filename):
    with (DATA / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def row_at_release(filename):
    rows = [
        r
        for r in csv_rows(filename)
        if math.isclose(float(r["time_s"]), RELEASE_S, rel_tol=0.0, abs_tol=1e-10)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one observation at {RELEASE_S} s in {filename}")
    return rows[0]


def controller_input():
    pose = row_at_release("prefix.csv")
    query = row_at_release("prefix_queries.csv")
    setup = json.loads((DATA / "summary.json").read_text())
    states, commands, lap = course.build_reference()
    k = round(RELEASE_S / course.DT)
    if k != lap // 2 or not math.isclose(k * course.DT, RELEASE_S):
        raise ValueError("The release is no longer the return-course audit midpoint")
    np.testing.assert_allclose(
        states[k, :3], [float(pose["ref_" + f]) for f in ("x", "y", "yaw")], atol=1e-12, rtol=0
    )
    if (setup["horizon_min"], setup["horizon_cap"], setup["time_price"]) != (
        course.MINIMUM,
        course.CAP,
        course.TIME_PRICE,
    ):
        raise ValueError("The controller settings differ from the simulation archive")
    observation = np.array([float(pose[name]) for name in PHYSICAL_STATE])
    x0 = course.tracking_error(observation, states[k])
    return x0, states, commands, k, query


def case():
    """Return x0, observed stages, first horizon, price, chosen horizon, stop and cap."""
    x0, states, commands, k, query = controller_input()
    chosen, scanned = int(query["selected_T"]), int(query["scanned"])
    if (chosen, scanned, course.CAP) != (19, 29, 60):
        raise ValueError("The logged Scout Mini certificate has changed")
    stages = list(islice(course.local_models(states, commands, k), scanned))
    result = search(x0, stages, course.MINIMUM, course.TIME_PRICE)
    if (result.horizon, result.scanned) != (chosen, scanned):
        raise ValueError("The reconstructed QR result differs from the logged release")
    np.testing.assert_allclose(result.cost, float(query["cost"]), atol=1e-12, rtol=0)
    if not result.future_lower_bound > result.cost + 1e-11 * max(
        1.0, abs(result.cost), abs(result.future_lower_bound)
    ):
        raise ValueError("The reconstructed stop lacks the controller's numerical margin")
    return x0, stages, course.MINIMUM, course.TIME_PRICE, chosen, scanned, course.CAP


def main():
    x0, stages, first, price, chosen, scanned, cap = case()
    _, states, commands, k, _ = controller_input()
    all_stages = list(course.local_models(states, commands, k))
    curve = csv_rows("certificate.csv")
    if [int(r["steps"]) for r in curve] != list(range(first, cap + 1)):
        raise ValueError("Archived candidate list does not match prescribed search domain")
    residuals = []
    for row in curve:
        if not math.isclose(float(row["release_s"]), RELEASE_S):
            raise ValueError("Unexpected release time in the exhaustive certificate")
        t = int(row["steps"])
        full = search(x0, all_stages[:t], t, price, stopping="off")
        residuals.append(abs(full.cost - float(row["candidate_cost"])))
    if max(residuals) > 1e-12:
        raise ValueError("Exhaustive fixed-horizon costs differ from the original archive")
    audit = search(x0, stages, first, price)
    files = ["prefix.csv", "prefix_queries.csv", "certificate.csv", "summary.json"]
    print(
        json.dumps(
            dict(
                experiment="scout_return_course",
                release_s=RELEASE_S,
                release_index=k,
                first_horizon=first,
                cap=cap,
                selected=chosen,
                scanned=scanned,
                cost=audit.cost,
                suffix_lower_bound=audit.future_lower_bound,
                terminal_candidates_checked=len(curve),
                max_archived_cost_abs_difference=max(residuals),
                source_sha256={f: hashlib.sha256((DATA / f).read_bytes()).hexdigest() for f in files},
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
