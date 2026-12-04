"""Replay fixed Scout requests and audit the physical queues independently of the QP solver."""

import argparse
import csv
from dataclasses import replace
from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from experiments.adaptive_reach import gate
from experiments.adaptive_reach.closed_loop import tracking_state
from experiments.adaptive_reach.planner import Prepared as Original, model_key
from experiments.multistep_reach import inputs, scout
from experiments.multistep_reach.run import input_key
from experiments.scout_mujoco import planner as physical


PREVIOUS = Path(__file__).resolve().parents[1] / "adaptive_reach"
RAW = "paired.jsonl.gz"


def fixed_inputs():
    archive = PREVIOUS / "closed_loop_data"
    path = archive / "episodes.jsonl.gz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != json.loads((archive/"protocol.json").read_text())["archive_sha256"]:
        raise ValueError("The original episode archive differs from its manifest")
    template = next(c for c in scout.cases() if c.umax[0] == 1.)
    with gzip.open(path, "rt") as stream:
        for episode in map(json.loads, stream):
            for request in episode["plans"]:
                if request["status"] != "error":
                    continue
                identity = f"{episode['seed']}-{episode['budget_ms']}-{episode['mode']}-{request['cycle']}"
                meta = dict(group="rejected", id=identity, source_mode=episode["mode"],
                            source_error=request["error"])
                yield meta, replace(template, x0=tracking_state(request["observation"]))
    for owner, case in inputs.load(PREVIOUS/"data/inputs.npz"):
        if owner is scout:
            yield dict(group="controls", id=case.name), case
    for i, speeds in enumerate(((.849, .1), (.849, -.849), (.851, 0.), (0., -.851), (.758, -.856))):
        state = template.x0.copy()
        state[2:4] = state[4:6] = speeds
        yield dict(group="boundary", id=f"probe-{i+1}"), replace(template, x0=state)


def rational(value):
    return Fraction.from_float(float(value))


def first_step_feasible(case):
    """Intersect exact acceleration bounds with post-step wheel and servo-command constraints."""
    for j in (0, 1):
        v, h, g = map(rational, (case.x0[2+j], case.B[2+j, j], case.B[4+j, j]))
        lower = max(rational(case.umin[j]), (rational(case.xmin[2+j])-v)/h,
                    (rational(case.xmin[4+j])-v)/g)
        upper = min(rational(case.umax[j]), (rational(case.xmax[2+j])-v)/h,
                    (rational(case.xmax[4+j])-v)/g)
        if lower > upper:
            return False
    return True


def inspect_queue(case, result):
    """Exact actuator checks and an independent physical-coordinate cost reconstruction."""
    cmds = np.asarray(result["queue"], dtype=float)
    if cmds.shape != (result["T"], 2) or not np.isfinite(cmds).all():
        raise ValueError("Invalid queue")
    violation = {key:Fraction(0) for key in ("speed", "command", "acceleration")}
    for j in (0, 1):
        v = rational(case.x0[2+j])
        h, g = rational(case.B[2+j, j]), rational(case.B[4+j, j])
        lo, hi = rational(case.xmin[2+j]), rational(case.xmax[2+j])
        cmin, cmax = rational(case.xmin[4+j]), rational(case.xmax[4+j])
        amin, amax = rational(case.umin[j]), rational(case.umax[j])
        for target in cmds[:, j]:
            c = rational(target)
            a = (c-v)/g
            v = v + h*a
            violation["speed"] = max(violation["speed"], lo-v, v-hi)
            violation["acceleration"] = max(violation["acceleration"], amin-a, a-amax)
            violation["command"] = max(violation["command"], cmin-c, c-cmax)
    state = case.x0.copy()
    cost = case.price*len(cmds)
    for index, c in enumerate(cmds):
        wheel = state[2:4].copy()
        next_wheel = physical.RETENTION*wheel + (1-physical.RETENTION)*c
        a = (next_wheel-wheel)/case.dt
        cost += .5*(np.square(state) @ case.q + np.square(a) @ case.r)
        mean_left, mean_right = .5*(wheel + next_wheel)
        state[0] += .5*case.dt*(mean_left+mean_right)
        state[1] += case.dt*(mean_right-mean_left)/physical.TRACK
        state[2:4], state[4:6] = next_wheel, c
        if index == 0:
            first_speed = float(np.max(np.abs(next_wheel)))
    cost += .5 * (np.square(state) @ case.qf)
    return {key+"_excess": float(value) for key,value in violation.items()} | {
        "replay_cost_error": float(abs(cost-result["J"])), "first_speed":first_speed}


def request(prepared, case, mode):
    try:
        p = prepared.plan(case, mode, gate=gate.enable)
    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return dict(error=repr(exc))
    keys = ("T", "K", "J", "bounds", "candidates", "selected_repaired", "repaired_candidates",
            "max_control_correction", "max_repaired_cost_change", "overspeed_mps")
    return {key:p[key] for key in keys if key in p} | {"queue":p["queue"].tolist()}


def record(out):
    from .planner import RecoveryPrepared
    out.mkdir(exist_ok=True, parents=True)
    systems = {}
    with gzip.open(out/RAW, "xt", compresslevel=6) as stream:
        for index, (meta, case) in enumerate(fixed_inputs()):
            key = model_key(case)
            if key not in systems:
                systems[key] = Original(case, scout), RecoveryPrepared(case, scout)
            old, new = systems[key]
            baseline = request(old, case, "adaptive")
            row = dict(meta, input_sha256=input_key(case), original=baseline,
                       full=request(new, case, "full"), adaptive=request(new, case, "adaptive"))
            if meta["group"] == "rejected":
                replay = baseline if meta["source_mode"] == "adaptive" else request(old, case, meta["source_mode"])
                row["replicated_error"] = replay.get("error")
            stream.write(json.dumps(row, separators=(",",":"), allow_nan=False)+"\n")
            if (index+1)%50 == 0:
                stream.flush()
                print(f"Audited {index+1} paired requests", flush=True)


def compare(a, b):
    return dict(horizon_match=a["T"]==b["T"], objective_difference=abs(a["J"]-b["J"]),
                queue_difference=(float(np.max(np.abs(np.asarray(a["queue"])-b["queue"])))
                                  if a["T"]==b["T"] else None))


def verify_case(row, case):
    if input_key(case) != row["input_sha256"]:
        raise ValueError("Input changed")
    p = row["adaptive"]
    f = row["full"]
    old = row["original"]
    v = float(np.max(np.abs(case.x0[2:4])))
    out = {k:row[k] for k in ("group","id","input_sha256")}
    out.update(initial_speed=v, initial_excess=float(max(0., v-case.xmax[2])),
               one_step_feasible=first_step_feasible(case), source_mode=row.get("source_mode"),
               source_failure_reproduced=(row.get("replicated_error")==row.get("source_error")
                                          if row["group"]=="rejected" else None),
               original_adaptive_ok="error" not in old, adaptive_ok="error" not in p, full_ok="error" not in f)
    if "error" in p or "error" in f:
        return out
    out.update(T=p["T"], full_K=f["K"], adaptive_K=p["K"],
               selected_repaired=p["selected_repaired"], repaired_candidates=p["repaired_candidates"],
               control_correction=p["max_control_correction"], repaired_cost_change=p["max_repaired_cost_change"],
               **compare(p,f), **inspect_queue(case,p))
    if p["queue"] != f["queue"]:
        raise ValueError(f"Repaired full scan and adaptive returned different physical queues at {row['id']}")
    full_curve = {int(t):v for t,v in f["candidates"].items()}
    if min(full_curve, key=lambda t:(full_curve[t], t)) != f["T"] or full_curve[f["T"]] != f["J"]:
        raise ValueError("Full scan selected an inconsistent incumbent")
    if sorted(full_curve) != list(range(case.first,case.cap+1)):
        raise ValueError("Full reference omitted a candidate")
    out["suffix_checks"] = len(p["bounds"])
    out["suffix_excess"] = max([0.]+[float(b)-min(full_curve[s] for s in range(int(t)+1,case.cap+1))
                                      for t,b in p["bounds"].items()])
    if "error" not in old:
        out.update({"old_"+key:value for key,value in compare(old,p).items()})
    return out


def summarize(rows):
    result = {}
    for group in ("rejected", "controls", "boundary"):
        sub = [r for r in rows if r["group"] == group]
        ok = [r for r in sub if r["adaptive_ok"] and r["full_ok"]]
        agg = dict(inputs=len(sub), unique=len({r["input_sha256"] for r in sub}),
                   measured_overspeed=sum(r["initial_excess"] > 0 for r in sub))
        for key in ("source_failure_reproduced", "one_step_feasible", "original_adaptive_ok",
                    "full_ok", "adaptive_ok", "horizon_match", "selected_repaired", "old_horizon_match"):
            agg[key] = sum(int(r.get(key) or 0) for r in sub)
        for key in ("speed_excess", "acceleration_excess", "command_excess", "replay_cost_error", "suffix_excess",
                    "initial_excess", "control_correction", "repaired_cost_change", "objective_difference",
                    "queue_difference", "old_objective_difference",
                    "old_queue_difference"):
            vals = [r[key] for r in sub if r.get(key) is not None]
            agg["max_"+key] = max(vals, default=None)
        for key in ("suffix_checks", "full_K", "adaptive_K", "repaired_candidates"):
            agg[key] = sum(r[key] for r in ok)
        agg["exact_queues_ok"] = sum(max(r[k+"_excess"] for k in ("speed","command","acceleration")) == 0 for r in ok)
        agg["feasibility_agreement"] = sum(r["one_step_feasible"]==r["full_ok"]==r["adaptive_ok"] for r in sub)
        result[group] = agg
    return result


def verify(data, out):
    rows = []
    with gzip.open(data/RAW, "rt") as stream:
        for row, (meta, case) in zip(map(json.loads,stream), fixed_inputs(), strict=True):
            if any(row[k] != v for k,v in meta.items()):
                raise ValueError("Source observations are out of order")
            rows.append(verify_case(row, case))
    out.mkdir(exist_ok=True, parents=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (out/"paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    stats = summarize(rows)
    (out/"summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False)+"\n")
    print(json.dumps(stats, indent=2))
    for group, expected in (("rejected",174), ("controls",68), ("boundary",5)):
        s = stats[group]
        if (s["inputs"] != expected or s["feasibility_agreement"] != expected
                or s["horizon_match"] != s["full_ok"] or s["exact_queues_ok"] != s["full_ok"]
                or s["max_objective_difference"] > 1e-10 or s["max_replay_cost_error"] > 1e-8
                or s["max_suffix_excess"] > 1e-8):
            raise ValueError(f"Paired verification failed on {group}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure","verify"))
    parser.add_argument("--data", type=Path, help="Paired records for verify (defaults to --out)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "measure":
        record(args.out)
    verify(args.data or args.out, args.out)
