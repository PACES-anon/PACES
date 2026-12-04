"""Reconstruct all four physical docking errors on the original release clock."""
import argparse
import json
from pathlib import Path
from experiments.scout_turn.results import LIMITS, write_csv
from . import run


class SampledPlant:
    def __init__(self, plant):
        self.plant = plant
        self.period = run.bench.old.PERIOD_NS // run.bench.old.physics_tick(plant)

    def __getattr__(self, name):
        return getattr(self.plant,name)

    def reset(self, *pose):
        self.plant.reset(*pose)
        self.tick = 0
        self.good = [self.acceptable()]

    def acceptable(self):
        end = run.bench.old.endpoint(self.plant)
        return all(end[k]<=v for k,v in LIMITS)

    def step(self, command, ticks):
        self.plant.step(command,ticks)
        self.tick += ticks
        if self.tick % self.period == 0:
            self.good.append(self.acceptable())


def reconstruct(model,data,out,primary=None):
    manifest, rows = run.load_archive(data,primary)
    robot = run.bench.make_plant(model)
    if robot.manifest != manifest["model_manifest"]:
        raise ValueError("Replay plant differs from measurement")
    probe = SampledPlant(robot)
    samples, max_error = [], 0.
    for r in rows:
        max_error = max(max_error,run.bench.verify_episode(probe,r))
        if len(probe.good)!=41:
            raise ValueError("Missing physical release or endpoint sample")
        ok = all(p["status"]!="error" for p in r["plans"])
        if (probe.good[-1] and ok) != r["success"]:
            raise ValueError("Physical terminal criterion disagrees with archive")
        failures = [k for k,v in enumerate(probe.good) if not v]
        settled = ((max(failures,default=-1)+1)/5 if r["success"] else None)
        key = {k:r[k] for k in ("cohort","seed","family","budget_ms","mode","success")}
        samples.append(key | dict(settled_s=settled, restricted_time_s=8. if settled is None else settled,
                                  settled_by_6s=settled is not None and settled<=6.))
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/"settling.csv",samples)
    checks=dict(episodes=len(rows),physical_samples=41*len(rows),
                maximum_replay_discrepancy=max_error,archive_sha256=manifest["archive_sha256"])
    (out/"settling_check.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","out","model"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--primary",type=Path)
    args=p.parse_args()
    reconstruct(args.model,args.data,args.out,args.primary)
