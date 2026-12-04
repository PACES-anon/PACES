"""Audit the transferred witnesses on the prior 24 difficult state/price inputs."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.persson_ldl import bench as previous
from experiments.persson_ldl import problem
from experiments.persson_ldl.native import Sweep
from . import bounds


def evaluate(out):
    items = [v for v in problem.inputs() if v.platform == "rotor" and v.family == "demanding"]
    problem.prepare(items)
    bounds.prepare(items)
    folder = Path(__file__).resolve().parents[1] / "persson_ldl"
    with gzip.open(folder / "reference/reference.jsonl.gz", "rt") as f:
        reference = {r["label"]:r for r in map(json.loads,f) if r["family"]=="demanding"}
    rows = []
    for item in items:
        case, ref = item.case, reference[item.label]
        query = bounds.begin(item)
        best, winner = np.inf, None
        maximum_excess = 0.
        with Sweep(case, **previous.SETTINGS["rotor"]) as native:
            for t in range(case.first,case.cap+1):
                native_result = native.solve(t)
                if native_result["status"] != 1:
                    raise ArithmeticError("Development prefix did not solve")
                raw = native_result["controls"]
                value, _ = problem.recover(item,t,raw)
                if value < best:
                    best, winner = value,t
                if t==case.cap:
                    break
                lb = query.lower(t,raw,value,best)
                remaining = range(t+1,case.cap+1)
                exact = [ref["costs"][str(h)] for h in remaining]
                maximum_excess = max(maximum_excess,lb-min(exact),
                                     max(query.individual(h)-j for h,j in zip(remaining,exact)))
                if lb > best + previous.GUARD*max(1.,abs(best)):
                    break
        rows.append(dict(label=item.label, price=case.price, exhaustive_T=ref["T"], selected_T=winner,
                         stop=t, full_qps=case.cap-case.first+1, tail_qps=t-case.first+1,
                         transfers=query.transfers, maximum_bound_excess=maximum_excess))
        if winner != ref["T"] or maximum_excess>1e-8:
            raise ArithmeticError(f"Independent oracle mismatch for {item.label}")
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} matched; {sum(r['full_qps']-r['tail_qps'] for r in rows)} candidate solves saved")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    evaluate(p.parse_args().out)
