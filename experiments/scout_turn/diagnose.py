"""Export the original three failed 50 ms screened turning trajectories in dock coordinates."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "scout_screen" / "closed_loop_data" / "episodes.jsonl.gz"
SEEDS = (10102, 10106, 10109)


def selected(archive):
    with gzip.open(archive, "rt") as stream:
        episodes = [row for row in map(json.loads, stream)
                    if row["cohort"] == "fresh" and row["mode"] == "screen"
                    and row["budget_ms"] == 50 and not row["success"]]
    if tuple(sorted(row["seed"] for row in episodes)) != SEEDS:
        raise ValueError("The archive differs from the original screened failure cohort")
    return sorted(episodes, key=lambda row: row["seed"])


def export(archive, out):
    table = []
    for row in selected(archive):
        observations = [r["observation"] for r in row["plans"]] + [row["last_observation"]]
        for i, (x, y, yaw, left, right) in enumerate(observations):
            radius = math.hypot(x, y)
            weight = min(1., max(0., (radius - .12) / (.35 - .12)))
            blend = weight * math.atan2(-y, -x)
            table.append(dict(seed=row["seed"], family=row["family"], seconds=i/5, x_m=x, y_m=y,
                              yaw_rad=yaw, radius_m=radius, body_along_m=x*math.cos(yaw)+y*math.sin(yaw),
                              body_cross_m=-x*math.sin(yaw)+y*math.cos(yaw),
                              blended_heading_error_rad=math.remainder(yaw-blend, 2*math.pi),
                              left_wheel_mps=left, right_wheel_mps=right,
                              status=row["plans"][i]["status"] if i < len(row["plans"]) else "endpoint"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=table[0].keys(), lineterminator="\n")
        writer.writeheader()
        # Report derived geometry consistently across libm implementations.
        derived = ("radius_m", "body_along_m", "body_cross_m", "blended_heading_error_rad")
        for record in table:
            writer.writerow(record | {k: f"{record[k]:.10f}" for k in derived})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ORIGINAL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.archive, args.out)
