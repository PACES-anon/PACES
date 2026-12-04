"""Compare guidance on historical turns with a deterministic queue delay."""
import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path

from experiments.scout_turn import closed_loop as turn
from experiments.scout_refine.run import STARTS as REFINE_STARTS
from experiments.scout_refine.search import FastPrepared
from experiments.scout_refine.guidance import RefinedGuidance
from .guidance import SettlingGuidance


def measure(model, out):
    bench = turn.bench
    template = turn.make_template()
    planner = FastPrepared(template)
    robot = bench.make_plant(model)
    tick = bench.old.physics_tick(robot)
    period, slot = bench.old.PERIOD_NS//tick, bench.old.PLAN_STEP_NS//tick
    records = []
    for cohort, path in (("turn",turn.STARTS), ("refine",REFINE_STARTS)):
        for start in json.loads(path.read_text())["heldout"]:
            seed = start["seed"]
            family, pose = bench.old.scenario(seed)
            if (family, pose) != (start["family"], start["pose"]):
                raise ValueError("Historical starting pose changed")
            for delay_ms in (6,14):
                offset = (delay_ms*1_000_000 + tick-1)//tick
                for mode, guide in (("preview", RefinedGuidance()), ("reserve",SettlingGuidance())):
                    robot.reset(*pose)
                    active, source = None, 0
                    aligned = None
                    for cycle in range(bench.old.RELEASES):
                        release = cycle*period
                        obs = robot.observe()
                        case = replace(template,x0=guide(obs))
                        if aligned is None and guide.phase == "align":
                            aligned = (release*tick/1e9, abs(math.degrees(obs[2])))
                        output = planner.plan(case,"screen")
                        active, source = bench.advance(robot, release, release+period,
                            release+offset, output["queue"], release, active, source, slot)
                    end = bench.old.endpoint(robot)
                    when, angle = aligned if aligned is not None else (None,None)
                    records.append(dict(cohort=cohort,seed=seed,family=family,delay_ms=delay_ms,mode=mode,
                                        success=bench.old.successful(end, []),first_align_s=when,
                                        first_align_deg=angle,**end))
            print(f"{cohort}: completed historical seed {seed}",flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=records[0],lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,required=True)
    parser.add_argument("--out", type=Path,required=True)
    args = parser.parse_args()
    measure(args.model,args.out)
