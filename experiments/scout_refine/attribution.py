"""Separate the two pose-guidance changes on the 32 fixed-delay development starts."""
import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path

from experiments.scout_turn import closed_loop as turn
from experiments.scout_turn.guidance import Guidance
from .guidance import RefinedGuidance

HERE = Path(__file__).resolve().parent
ARMS = ("neither", "preview_only", "damping_only", "both")
FIXED_DELAY_NS = 6_000_000


class SingleFactor:
    def __init__(self, arm):
        if arm not in ("preview_only", "damping_only"):
            raise ValueError(f"Unknown single-component arm {arm}")
        self.active_phase = "approach" if arm == "preview_only" else "align"
        self.baseline = Guidance(curved=False, capture=True)
        self.refined = RefinedGuidance()

    @property
    def phase(self):
        return self.baseline.phase

    def __call__(self, observation):
        base = self.baseline(observation)
        refined = self.refined(observation)
        if self.phase != self.refined.phase:
            raise ValueError("Phase decisions must be shared at a given observation")
        return refined if self.phase == self.active_phase else base


def archived_arms(path, starts):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(s["seed"], s["family"], mode) for s in starts for mode in ("capture", "preview")}
    observed = {(int(r["seed"]), r["family"], r["mode"]) for r in rows}
    if observed != expected or len(rows) != len(expected) or any(r["fixed_delay_ms"] != "6" for r in rows):
        raise ValueError("Development reference must contain both six-ms arms on the frozen prior starts")
    for r in rows:
        r["mode"] = {"capture": "neither", "preview": "both"}[r["mode"]]
    return rows


def measure(model, reference, out):
    starts = json.loads(turn.STARTS.read_text())["heldout"]
    rows = archived_arms(reference, starts)
    bench = turn.bench
    template = turn.make_template()
    planner = turn.ScreenPrepared(template, bench.scout)
    robot = bench.make_plant(model)
    tick_ns = bench.old.physics_tick(robot)
    period = bench.old.PERIOD_NS // tick_ns
    slot = bench.old.PLAN_STEP_NS // tick_ns
    install_offset = (FIXED_DELAY_NS + tick_ns - 1) // tick_ns
    for start in starts:
        seed = start["seed"]
        family, pose = bench.old.scenario(seed)
        if (family, pose) != (start["family"], start["pose"]):
            raise ValueError("Development start differs from prior turning cohort")
        for mode in ("preview_only", "damping_only"):
            guide = SingleFactor(mode)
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
                queue = planner.plan(case, "screen")["queue"]
                active, source = bench.advance(robot, release, release + period,
                                               release + install_offset, queue,
                                               release, active, source, slot)
            end = bench.old.endpoint(robot)
            rows.append(dict(seed=seed, family=family, mode=mode, fixed_delay_ms=6,
                             success=bench.old.successful(end, []), first_align_s=align_s,
                             align_heading_deg=align_heading_deg, **end))
    rows.sort(key=lambda r: (int(r["seed"]), ARMS.index(r["mode"])))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--development", type=Path, default=HERE / "development.csv")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    measure(args.model, args.development, args.out)
