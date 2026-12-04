"""Sensitivity of paired P95 differences to the choice of physical starting states."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from . import bench, verify


def summarize(data, out):
    # Both prices or acceleration limits on a physical start travel together.
    items, rows, _ = verify.load(data)
    timings = defaultdict(list)
    for row in rows:
        timings[row["index"],row["mode"]].append(row["wall_ns"]*1e-6)
    result = []
    for platform in ("rotor","scout"):
        families = defaultdict(lambda:defaultdict(list))
        for i,item in enumerate(items):
            if item.platform==platform:
                suffix = "-w" if platform=="rotor" else "-a"
                group = item.label.rsplit(suffix,1)[0]
                families[item.family][group].append(i)
        rng = np.random.default_rng(20261112)
        samples = []
        for family in sorted(families):
            groups = list(families[family].values())
            if any(len(group)!=2 for group in groups):
                raise ValueError("Both settings of each start must be present")
            picks = rng.integers(0,len(groups),(10000,len(groups)))
            samples.append(np.asarray(groups)[picks].reshape(10000,-1))
        draws = np.concatenate(samples,axis=1)
        original = np.array([i for i,item in enumerate(items) if item.platform==platform])
        def per_input(mode):
            return np.array([np.median(timings[i,mode]) if item.platform==platform else np.nan
                             for i,item in enumerate(items)])
        full = per_input("full")
        base_resample = np.percentile(full[draws],95,axis=1)
        for mode in bench.MODES[1:]:
            method = per_input(mode)
            delta = base_resample - np.percentile(method[draws],95,axis=1)
            low,high = np.percentile(delta,[2.5,97.5])
            result.append(dict(platform=platform,mode=mode,physical_starts=len(original)//2,
                               inputs=len(original),resamples=len(delta),
                               p95_saving_ms=np.percentile(full[original],95)-np.percentile(method[original],95),
                               sensitivity_low_ms=low,sensitivity_high_ms=high))
    out.mkdir(parents=True,exist_ok=True)
    verify.write_csv(out/"p95_sensitivity.csv",result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    summarize(args.data,args.out)
