"""Select the request-level PiPER gate on four off-nominal development trajectories."""
import argparse
import json
from pathlib import Path

from experiments.piper_transfer import planner, screening
from experiments.piper_transfer.fixed_development import CASES, DevelopmentPlant
from experiments.piper_transfer.plant import PHYSICS_DT
from experiments.piper_transfer.run import CONTROL_DT, EPISODE_DURATION, freeze_input, save_json

from .gated import effort_ratio


THRESHOLDS = (0., 0.0625, 0.125, 0.25, 0.5, 1., 2., 4., 8., 16., 32., 64.)
MIN_BYPASS = 0.90


def protocol():
    return dict(
        cases=CASES, thresholds=THRESHOLDS, minimum_full_scan_bypass_fraction_per_motion_case=MIN_BYPASS,
        source="Use each non-nominal closed-loop trace under the original PACES decision and immediate delivery.",
        measurement="Count solved candidates only. The nominal episode and machine timings never enter selection.",
        selection="Admit thresholds preserving every original hold-phase early stop and bypassing at least 90% "
                  "of moving requests that originally solved all horizons, in each case. Maximize retained "
                  "moving candidate savings across cases; break ties in favor of the smaller threshold. "
                  "If none qualifies, use threshold zero.",
        feature="Weighted minimum integrated squared relative torque of a fixed-mass double integrator "
                "between the reference endpoint states in the middle horizon, divided by the time-charge spread.")


def releases(case):
    plant = DevelopmentPlant(case)
    stride = round(CONTROL_DT / PHYSICS_DT)
    ticks = round(EPISODE_DURATION / PHYSICS_DT)
    result = []
    for tick in range(0, ticks, stride):
        inputs = freeze_input(plant, tick, stride)
        plan, _ = screening.solve("paces", inputs)
        result.append(dict(tick=tick, hold=tick*PHYSICS_DT >= case["duration_s"], ratio=effort_ratio(inputs),
                           candidates=len(plan.candidates)))
        for _ in range(stride):
            plant.step(plan.commands[0])
    return result


def evaluate(rows, threshold):
    motion = [r for r in rows if not r["hold"]]
    hold = [r for r in rows if r["hold"]]
    size = len(planner.HORIZONS)
    def counts(group):
        return dict(releases=len(group), original_savings=sum(size-r["candidates"] for r in group),
                    retained_savings=sum(size-r["candidates"] for r in group if r["ratio"] <= threshold),
                    original_full_scans=sum(r["candidates"] == size for r in group),
                    full_scans_bypassed=sum(r["candidates"] == size and r["ratio"] > threshold for r in group))
    return dict(motion=counts(motion), hold=counts(hold))


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/"protocol.json", protocol())
    traces = {case["id"]: releases(case) for case in CASES}
    scores = []
    for t in THRESHOLDS:
        cases = {name:evaluate(rows, t) for name,rows in traces.items()}
        admitted = all(c["motion"]["full_scans_bypassed"] >= MIN_BYPASS*c["motion"]["original_full_scans"]
                       and c["hold"]["retained_savings"] == c["hold"]["original_savings"] for c in cases.values())
        saved = sum(c["motion"]["retained_savings"] for c in cases.values())
        scores.append(dict(threshold=t, admitted=admitted, retained_motion_savings=saved, cases=cases))
    best = max((s for s in scores if s["admitted"]), default=scores[0],
               key=lambda s: (s["retained_motion_savings"], -s["threshold"]))
    selection = dict(threshold=best["threshold"], candidates=scores)
    save_json(out/"selection.json", selection)
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
