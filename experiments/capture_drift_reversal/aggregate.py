"""Independently replay the reversal study without a compiler or upstream checkout."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.capture_drift_reversal.run import CELLS, SEEDS, design, digest
from experiments.deadline_docking import verify_and_summarize as replay


def write_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as file:
        out=csv.DictWriter(file,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def aggregate(source, out):
    if sys.flags.optimize:
        raise RuntimeError("Replay requires assertions.")
    raw=source/"episodes.jsonl.gz"
    meta=json.loads((source/"metadata.json").read_text())
    assert meta["complete"] and meta["episodes"]==96 and digest(raw)==meta["raw_sha256"]
    with gzip.open(raw,"rt",encoding="utf-8") as f:
        rows=list(map(json.loads,f))
    assert [(r["seed"],r["drift_condition"],r["method"]) for r in rows]==list(design())
    by={(r["seed"],r["drift_condition"],r["method"]):r for r in rows}
    worst=dict(state=0.,score=0.,observation=0.)
    original=replay.exogenous
    counts={m:Counter() for _,m in CELLS}
    seed_rows=[]
    for seed in SEEDS:
        x0,slip,noise=original(seed)
        for condition,method in CELLS:
            row=by[seed,condition,method]
            assert row["cycles"]==24 and row["deadline_ms"]==50 and row["condition"]=="disturbed" and not row["instant"]
            expected=slip.copy()
            if condition=="reversal":
                expected=np.concatenate((slip[:24],-slip[24:]))
            assert np.array_equal(row["slip_trace"],expected) and np.array_equal(row["x0"],x0)
            # Keep the original schedule, quadrature, cost and observation audit.
            # Its only substituted input is this independently constructed plant trace.
            def signals(key):
                assert key==seed
                return x0.copy(),expected.copy(),noise.copy()
            with patch.object(replay,"exogenous",signals):
                err=replay.audit(row,160)
            for key,value in err.items():
                worst[key]=max(worst[key],float(value))
            perturbation=np.array([np.subtract(p["observation"],p["actual"]) for p in row["plans"]])
            np.testing.assert_allclose(perturbation,noise,rtol=0.,atol=1e-14)
            dispatch=row["backward_dispatch"]
            assert sum(dispatch.values())==sum(len(p.get("scanned",[])) for p in row["plans"])
            counts[method].update(dispatch)
        for condition in ("persistent","reversal"):
            prior,candidate=(by[seed,condition,m] for m in ("v3","v4"))
            seed_rows.append(dict(seed=seed,condition=condition,success_v3=prior["success"],
                success_v4=candidate["success"],pos_v3=prior["pos_error"],pos_v4=candidate["pos_error"],
                cost_v3=prior["true_cost"],cost_v4=candidate["true_cost"],
                cost_difference=candidate["true_cost"]-prior["true_cost"]))
    assert {k:dict(v) for k,v in counts.items()}==meta["backward_dispatch"]
    cells=[]
    for condition,method in CELLS:
        selected=[by[s,condition,method] for s in SEEDS]
        pos=[r["pos_error"] for r in selected]
        cells.append(dict(condition=condition,method=method,**replay.summarize(selected),
                          median_pos_error_m=np.median(pos),p75_pos_error_m=np.percentile(pos,75)))
    contrasts=[]
    def contrast(what, pairs):
        rescued=[a["seed"] for a,b in pairs if b["success"] and not a["success"]]
        lost=[a["seed"] for a,b in pairs if a["success"] and not b["success"]]
        dp=[b["pos_error"]-a["pos_error"] for a,b in pairs]
        return dict(comparison=what,seeds=len(pairs),rescued=len(rescued),new_failures=len(lost),
                    rescued_seeds=" ".join(map(str,rescued)),new_failure_seeds=" ".join(map(str,lost)),
                    median_paired_pos_delta_m=np.median(dp))
    for condition in ("persistent","reversal"):
        contrasts.append(contrast(condition+"_v3_to_v4",[(by[s,condition,"v3"],by[s,condition,"v4"]) for s in SEEDS]))
    for method in ("v3","v4"):
        contrasts.append(contrast(method+"_persistent_to_reversal",[(by[s,"persistent",method],by[s,"reversal",method]) for s in SEEDS]))
    out.mkdir(parents=True,exist_ok=True)
    for filename,records in (("summary.csv",cells),("paired.csv",contrasts),("seeds.csv",seed_rows)):
        write_csv(out/filename,records)
    (out/"audit.json").write_text(json.dumps(dict(episodes=len(rows),distinct_seeds=len(SEEDS),releases=len(rows)*24,
        independent_replay_max_error=worst,backward_dispatch=meta["backward_dispatch"]),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    aggregate(a.data,a.out)
