"""Replay the previous 32 turning starts with a deterministic 6 ms install delay."""
import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path

from experiments.scout_turn import closed_loop as turn
from experiments.scout_turn.guidance import Guidance
from .guidance import RefinedGuidance


def measure(model, out):
    bench = turn.bench
    template = turn.make_template()
    planner = turn.ScreenPrepared(template, bench.scout)
    robot = bench.make_plant(model)
    tick_ns = bench.old.physics_tick(robot)
    period, slot = bench.old.PERIOD_NS // tick_ns, bench.old.PLAN_STEP_NS // tick_ns
    install_offset = (6_000_000 + tick_ns - 1) // tick_ns
    starts = json.loads(turn.STARTS.read_text())["heldout"]
    rows = []
    for start in starts:
        for mode, guide in (("capture", Guidance(False, True)), ("preview", RefinedGuidance())):
            family, pose = bench.old.scenario(start["seed"])
            if (family, pose) != (start["family"], start["pose"]):
                raise ValueError("Development start differs from prior turning cohort")
            robot.reset(*pose)
            active, source = None, 0
            align_s, align_heading_deg = None, None
            for cycle in range(bench.old.RELEASES):
                release = cycle * period
                observation = robot.observe()
                case = replace(template, x0=guide(observation))
                if guide.phase == "align" and align_s is None:
                    align_s = release * tick_ns / 1e9
                    align_heading_deg = abs(math.degrees(observation[2]))
                result = planner.plan(case, "screen")
                active, source = bench.advance(robot, release, release + period,
                                               release + install_offset, result["queue"],
                                               release, active, source, slot)
            ending = bench.old.endpoint(robot)
            rows.append(dict(seed=start["seed"], family=family, mode=mode,
                             fixed_delay_ms=6, success=bench.old.successful(ending, []),
                             first_align_s=align_s, align_heading_deg=align_heading_deg, **ending))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    measure(args.model, args.out)
