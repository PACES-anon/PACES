"""Replay archived combined-controller requests on the two previously unsettled turns."""
import argparse
import csv
import math
from pathlib import Path

from experiments.scout_turn import closed_loop as turn
from experiments.scout_turn.results import read_episodes
from experiments.scout_mujoco.planner import SPEED_CAP, TRACK

HISTORY = Path(__file__).resolve().parents[1] / "scout_refine"
SEEDS = (12105, 12141)


def extract(model, out):
    bench = turn.bench
    robot = bench.make_plant(model)
    tick_ns = bench.old.physics_tick(robot)
    period, slot = bench.old.PERIOD_NS//tick_ns, bench.old.PLAN_STEP_NS//tick_ns
    records = []
    for batch in ("heldout","repeat_data"):
        rows = [r for r in read_episodes(HISTORY/batch) if r["mode"]=="both" and r["seed"] in SEEDS]
        if len(rows) != 6:
            raise ValueError("Expected three budgets on both historical turns")
        for row in sorted(rows, key=lambda r:(r["seed"],r["budget_ms"])):
            robot.reset(*row["start"])
            active, source = None, 0
            first_align, saturated = None, []
            for request in row["plans"]:
                cycle = request["cycle"]
                release = cycle*period
                obs = robot.observe()
                if max(abs(a-b) for a,b in zip(obs,request["observation"],strict=True)) > 1e-8:
                    raise ValueError("Physical trajectory differs from archive")
                if request.get("phase") == "approach" and min(obs[3:]) >= .95*SPEED_CAP:
                    saturated.append(abs(request["requested_x0"][1]))
                if first_align is None and request.get("phase") == "align":
                    first_align = (release*tick_ns/1e9, math.degrees(obs[2]), (obs[4]-obs[3])/TRACK,
                                   robot.body_yaw_rate())
                active,source = bench.advance(robot,release,release+period,request.get("installed_tick"),
                                               request.get("queue"),release,active,source,slot)
            ending = bench.old.endpoint(robot)
            if first_align is None or max(abs(ending[k]-v) for k,v in row["ending"].items()) > 1e-8:
                raise ValueError("No alignment or inconsistent physical endpoint")
            if not saturated:
                raise ValueError("Expected at least one nearly saturated approach observation")
            records.append(dict(batch=batch,seed=row["seed"],budget_ms=row["budget_ms"],success=row["success"],
                                first_align_s=first_align[0],first_align_yaw_deg=first_align[1],
                                first_align_wheel_yaw_rate=first_align[2],first_align_body_yaw_rate=first_align[3],
                                near_saturated_releases=len(saturated),
                                largest_heading_request_at_saturation_rad=max(saturated), **ending))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    extract(args.model,args.out)
