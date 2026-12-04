"""Reproduce old-cohort candidate work and check every returned motor-face floor."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from experiments.rotor_tail import cohort
from . import planner


def run(out):
    here=Path(__file__).resolve().parent
    with gzip.open(here.parent/"rotor_tail/reference/reference.jsonl.gz","rt") as stream:
        reference={r["label"]:r for r in map(json.loads,stream)}
    with gzip.open(here.parent/"rotor_tail/data/requests.jsonl.gz","rt") as stream:
        original={r["label"]:r for r in map(json.loads,stream)
                  if r["repeat"]==1 and r["mode"]=="window"}
    models={}
    rows=[]
    for v in cohort.inputs():
        if v.key not in models:
            models[v.key]=planner.Prepared(v.case,next(iter(models.values()),None))
        result=models[v.key].plan(v)
        ref=reference[v.label]
        old=original[v.label]
        excess=max(0.,max(value-float(ref["costs"][str(h)]) for h,value in result["lower"].items()))
        if (excess>1e-8 or result["T"]!=ref["T"] or result["J"]!=old["canonical"]["J"]
                or not np.array_equal(result["queue"],old["canonical"]["queue"])):
            raise ArithmeticError(f"Old-cohort solution or evidence differs for {v.label}")
        rows.append(dict(label=v.label,T=result["T"],old_native_qps=old["qps"],
                         new_native_qps=result["qps"],new_iterations=result["iterations"],
                         transfer_count=result["transfers"],witness_horizons=result["witness_horizons"],
                         max_independent_floor_excess=excess))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),sum(v["old_native_qps"] for v in rows),sum(v["new_native_qps"] for v in rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
