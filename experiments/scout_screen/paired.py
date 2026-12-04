"""Measure and independently audit constrained Scout searches on a frozen observation bank."""

import argparse
import csv
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import clarabel
import numpy as np
import scipy
from experiments.adaptive_reach import gate
from experiments.adaptive_reach.closed_loop import tracking_state
from experiments.adaptive_reach.planner import model_key
from experiments.multistep_reach import inputs, scout
from experiments.multistep_reach.run import input_key, write_csv
from experiments.scout_recovery import paired as recovery
from experiments.scout_recovery.planner import RecoveryPrepared


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "scout_recovery"
SCREENS = ("screen_static", "screen")
METHODS = ("full", "adaptive", *SCREENS)
GROUPS = ("historical_rejection", "heldout_scout", "previous_start")
RAW = "paired.jsonl.gz"


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def old_starts():
    source = PREVIOUS / "closed_loop_data"
    raw = source / "episodes.jsonl.gz"
    if file_hash(raw) != json.loads((source/"protocol.json").read_text())["archive_sha256"]:
        raise ValueError("The original recovery archive differs from its manifest")
    with gzip.open(raw, "rt") as fp:
        return sorted((r for r in map(json.loads,fp) if r["mode"] == "recovery_adaptive"
                       and r["cohort"] == "fresh" and r["budget_ms"] == 50), key=lambda r:r["seed"])


def prior_diagnosis():
    rows = []
    for ep in old_starts():
        plans = ep["plans"]
        elapsed = [p["wall_ns"]/1e6 for p in plans]
        ready = [p for p in plans if p["status"] == "on_time"]
        p = plans[0]
        rows.append(dict(seed=ep["seed"], first_T=p["T"], first_K=p["K"], first_qps=p["qps"],
                         first_request_ms=elapsed[0], first_installed_ms=(2*ready[0]["installed_tick"] if ready else None),
                         on_time=len(ready), releases=len(plans), qp_min=min(x["qps"] for x in plans),
                         qp_max=max(x["qps"] for x in plans), min_ms=min(elapsed), p50_ms=float(np.median(elapsed)),
                         p95_ms=float(np.percentile(elapsed,95)), max_ms=max(elapsed),
                         median_bound_ms=float(np.median([x["bound_ms"] for x in plans]))))
    return rows


def live():
    bank, seen = [], set()
    def include(group, identity, case):
        key = input_key(case)
        if key not in seen:
            seen.add(key)
            meta = dict(group=group, id=identity, input_sha256=key)
            bank.append((meta, replace(case, name=identity)))
    for row,c in recovery.fixed_inputs():
        if row["group"] == "rejected":
            include(GROUPS[0], row["id"], c)
        elif row["group"] == "controls":
            include(GROUPS[1], row["id"], c)
    template = next(c for c in scout.cases() if c.umax[0] == 1.)
    for ep in old_starts():
        initial = ep["plans"][0]
        if initial["cycle"] != 0:
            raise ValueError("Missing reset observation")
        include(GROUPS[2], "start-"+str(ep["seed"]), replace(template, x0=tracking_state(initial["observation"])))
    return bank


def freeze(out):
    bank = live()
    out.mkdir(exist_ok=True, parents=True)
    inputs.save(out/"inputs.npz", [(scout,c) for _,c in bank])
    write_csv(out/"inputs.csv", [meta for meta,_ in bank])
    write_csv(out/"previous_starts.csv", prior_diagnosis())
    return bank


def load_bank(directory):
    with (directory/"inputs.csv").open(newline="") as fp:
        metadata = list(csv.DictReader(fp))
    result = []
    for meta,(owner,c) in zip(metadata,inputs.load(directory/"inputs.npz"),strict=True):
        if owner is not scout or c.name != meta["id"] or input_key(c) != meta["input_sha256"]:
            raise ValueError("Frozen input identity differs from binary64 snapshot")
        result.append((meta,c))
    return result


def prepare(bank):
    from .planner import ScreenPrepared

    models, rows = {}, []
    for _,c in bank:
        key = model_key(c)
        if key in models:
            continue
        models[key] = {}
        warm = replace(c, x0=np.array([-.733, .028, .013, .017, .013, .017]))
        if input_key(warm) in {meta["input_sha256"] for meta,_ in bank}:
            raise ValueError("Warmup collides with an evaluation state")
        for method in METHODS:
            start = perf_counter_ns()
            controller = ScreenPrepared(c, scout) if method in SCREENS else RecoveryPrepared(c, scout)
            setup = (perf_counter_ns()-start)/1e6
            # All observation-independent setup is charged in this separate cold-start table.
            reach = controller.warm_reach(warm) if method == "adaptive" else 0.
            start = perf_counter_ns()
            controller.plan(warm, method, gate=gate.enable)
            warmup = (perf_counter_ns()-start)/1e6
            rows.append(dict(method=method, model=key, acceleration=float(c.umax[0]),
                             constructor_ms=setup, reach_setup_ms=reach, first_query_ms=warmup))
            models[key][method] = controller
    return models, rows


def trace(plan, method):
    out = {k:plan[k] for k in ("T","J","qps")}
    out.update(queue=plan["queue"].tolist(), candidates=plan["candidates"])
    if method in SCREENS:
        out.update(horizon_lowers=plan["horizon_lowers"], screened=plan["screened"], guard=plan["guard"],
                   dual_transfers=plan["dual_transfers"])
    elif method == "adaptive":
        out["bounds"] = plan["bounds"]
    return out


def measure(bank_path, out):
    bank = load_bank(bank_path)
    out.mkdir(exist_ok=True, parents=True)
    if any((out/name).exists() for name in (RAW,"requests.csv","protocol.json")):
        raise FileExistsError(f"Use a fresh timing output directory: {out}")
    root = HERE.parents[1]
    files = (HERE/"planner.py", HERE/"dual.py", Path(__file__).resolve(), HERE/"paired_protocol.md",
             PREVIOUS/"planner.py", HERE.parent/"adaptive_reach"/"planner.py",
             HERE.parent/"multistep_reach"/"common.py", HERE.parent/"multistep_reach"/"scout.py")
    sources = {str(p.relative_to(root)):file_hash(p) for p in files}
    models, cold = prepare(bank)
    write_csv(out/"setup.csv", cold)
    timings, proofs = [], {}
    for r in range(len(METHODS)):
        order = np.random.default_rng(31081+r).permutation(len(bank))
        for position,index in enumerate(order):
            meta,c = bank[index]
            key = meta["input_sha256"]
            controllers = models[model_key(c)]
            offset = (index+r) % len(METHODS)
            methods = METHODS[offset:]+METHODS[:offset]
            if key not in proofs:
                proofs[key] = {**meta,"methods":{}}
            for slot,method in enumerate(methods):
                start = perf_counter_ns()
                plan = controllers[method].plan(c,method,gate=gate.enable)
                wall = (perf_counter_ns()-start)/1e6
                record = trace(plan,method)
                if method in proofs[key]["methods"]:
                    if record != proofs[key]["methods"][method]:
                        raise ValueError(f"{meta['id']}: {method} changed across rotations")
                else:
                    proofs[key]["methods"][method] = record
                timings.append(dict(**meta, repeat=r+1, position=position, slot=slot, method=method,
                                    T=plan["T"], qps=plan["qps"], latency_ms=wall,
                                    bound_ms=plan["bound_ms"], reach_setup_ms=plan.get("cache_build_ms",0.)))
        print(f"Finished fixed-input rotation {r+1}/{len(METHODS)} ({len(bank)} inputs).",flush=True)
    if any(file_hash(root/p) != h for p,h in sources.items()):
        raise RuntimeError("A measured implementation changed during the timing batch")
    with gzip.open(out/RAW,"xt",compresslevel=6) as fp:
        for meta,c in bank:
            fp.write(json.dumps(proofs[meta["input_sha256"]],separators=(",",":"),allow_nan=False)+"\n")
    write_csv(out/"requests.csv",timings)
    write_json(out/"protocol.json",dict(inputs=len(bank),methods=METHODS,repeats=len(METHODS),threads=1,
               platform=platform.platform(),python=sys.version.split()[0],numpy=np.__version__,
               clarabel=clarabel.__version__,scipy=scipy.__version__,bank=file_hash(bank_path/"inputs.csv"),
               sources=sources,
               archive_sha256={f:file_hash(out/f) for f in (RAW,"requests.csv","setup.csv")}))


def verify_trace(case, record):
    full, adaptive, screened = (record["methods"][m] for m in ("full","adaptive","screen"))
    reference = {int(t):v for t,v in full["candidates"].items()}
    domain = set(range(case.first,case.cap+1))
    if set(reference) != domain or not np.isfinite(list(reference.values())).all():
        raise ValueError("Invalid exhaustive objective curve")
    if min(reference,key=lambda t:(reference[t],t)) != full["T"] or reference[full["T"]] != full["J"]:
        raise ValueError("Full scan inconsistent with its exhaustive curve")
    for m in METHODS:
        plan = record["methods"][m]
        if plan["T"] != full["T"] or plan["J"] != full["J"] or plan["queue"] != full["queue"]:
            raise ValueError(f"{record['id']}: {m} differs from the exhaustive decision")
        candidates = {int(t):v for t,v in plan["candidates"].items()}
        if (plan["qps"] != len(candidates) or plan["T"] not in candidates
                or any(t not in domain or v != reference[t] for t,v in candidates.items())):
            raise ValueError(f"{record['id']}: candidate cost or solve count mismatch for {m}")
    def check_screen(method):
        screened = record["methods"][method]
        costs = {int(t):v for t,v in screened["horizon_lowers"].items()}
        skipped = domain-{int(t) for t in screened["candidates"]}
        if costs.keys() != domain or not np.isfinite(list(costs.values())).all() or len(skipped) != screened["screened"]:
            raise ValueError("Missing or nonfinite horizon lower bound")
        if any(costs[t] <= full["J"]+screened["guard"] for t in skipped):
            raise ValueError("Pruned horizon does not clear a feasible incumbent with the guard")
        if any(low > reference[t]+1e-8*max(1.,abs(reference[t])) for t,low in costs.items()):
            raise ValueError("Individual horizon bound exceeds the exhaustive candidate")
        return (len(skipped), len(costs), max(0.,max(costs[t]-reference[t] for t in domain)),
                min((costs[t]-full["J"] for t in skipped),default=None))
    static_result, result = (check_screen(m) for m in SCREENS)
    for t,lower in adaptive["bounds"].items():
        suffix = min(reference[h] for h in domain if h>int(t))
        if lower > suffix+1e-8*max(1.,abs(suffix)):
            raise ValueError("Legacy PACES suffix bound exceeds an exhaustive candidate")
    physical = recovery.inspect_queue(case,screened)
    if any(physical[k+"_excess"] > 0. for k in ("speed","command","acceleration")):
        raise ValueError("Exact rational queue check failed")
    if physical["replay_cost_error"] > 1e-8:
        raise ValueError("Physical-coordinate objective disagrees")
    return {"T":full["T"],"screened":result[0],"individual_checks":result[1],
            "max_bound_excess":result[2],"min_skipped_margin":result[3],
            "static_screened":static_result[0],"static_max_bound_excess":static_result[2],
            "dual_transfers":screened["dual_transfers"],**physical}


def verify(bank_path, data, out):
    bank = load_bank(bank_path)
    archive = json.loads((data/"protocol.json").read_text())
    if archive["bank"] != file_hash(bank_path/"inputs.csv"):
        raise ValueError("Timing archive and frozen bank differ")
    if any(file_hash(data/f) != s for f,s in archive["archive_sha256"].items()):
        raise ValueError("Timing archive hash differs")
    with (data/"requests.csv").open(newline="") as fp:
        timing = list(csv.DictReader(fp))
    by_key = {}
    for r in timing:
        by_key.setdefault((r["input_sha256"],r["method"]),[]).append(r)
    proof = []
    if len(timing) != len(METHODS)**2*len(bank):
        raise ValueError("Incomplete timing rotations")
    with gzip.open(data/RAW,"rt") as fp:
        for (meta,c),record in zip(bank,map(json.loads,fp),strict=True):
            if any(meta[k]!=record[k] for k in meta):
                raise ValueError("Requested model and proof record differ")
            row = dict(meta,**verify_trace(c,record))
            for m in METHODS:
                reps = by_key[(meta["input_sha256"],m)]
                if (sorted(int(r["slot"]) for r in reps) != list(range(len(METHODS)))
                        or sorted(int(r["repeat"]) for r in reps) != list(range(1,len(METHODS)+1))
                        or any(float(r["reach_setup_ms"]) != 0. or int(r["T"])!=row["T"]
                               or int(r["qps"])!=record["methods"][m]["qps"]
                               or not np.isfinite(float(r["latency_ms"])) or float(r["latency_ms"])<=0
                               for r in reps)):
                    raise ValueError("Unbalanced timing, cold construction or inconsistent planner results")
                row[m+"_qps"] = record["methods"][m]["qps"]
                for k in ("latency_ms","bound_ms"):
                    row[m+"_"+k] = float(np.median([float(r[k]) for r in reps]))
            proof.append(row)
    from experiments.scout_recovery.witness import select_requests
    previous = json.loads((PREVIOUS/"paired_data"/"witness.json").read_text())
    template = next(c for c in scout.cases() if c.umax[0] == 1.)
    decisions = {row["input_sha256"]:row["T"] for row in proof}
    certified = {}
    for label,(_,request) in select_requests(recovery.PREVIOUS/"closed_loop_data"/"episodes.jsonl.gz").items():
        key = input_key(replace(template,x0=tracking_state(request["observation"])))
        if key in decisions:
            if decisions[key] != previous[label]["T"]:
                raise ValueError("Recovered decision disagrees with the rational certificate")
            certified[label] = decisions[key]
    stats = {"requests":len(timing),"matching_archived_exact_horizons":certified}
    zero_delivery = {"start-"+str(r["seed"]) for r in prior_diagnosis() if r["on_time"]==0}
    batches = {g: [r for r in proof if r["group"]==g] for g in GROUPS}
    batches["previous_zero_delivery"] = [r for r in proof if r["id"] in zero_delivery]
    batches["all"] = proof
    for label,subset in batches.items():
        stats[label] = g = dict(inputs=len(subset),matching_horizons_objectives_queues=len(subset),
                                individual_checks=sum(r["individual_checks"] for r in subset),
                                screened=sum(r["screened"] for r in subset),
                                static_screened=sum(r["static_screened"] for r in subset),
                                dual_transfers=sum(r["dual_transfers"] for r in subset),
                                max_static_bound_excess=max(r["static_max_bound_excess"] for r in subset),
                                max_bound_excess=max(r["max_bound_excess"] for r in subset),
                                max_replay_cost_error=max(r["replay_cost_error"] for r in subset),
                                max_physical_excess=max(max(r[k+"_excess"] for k in ("command","speed","acceleration"))
                                                        for r in subset))
        for m in METHODS:
            lat = np.array([r[m+"_latency_ms"] for r in subset])
            qps = np.array([r[m+"_qps"] for r in subset])
            g[m] = dict(total_qps=int(qps.sum()),median_qps=float(np.median(qps)),max_qps=int(qps.max()),
                        p50_ms=float(np.median(lat)),p95_ms=float(np.percentile(lat,95)),
                        median_bound_ms=float(np.median([r[m+"_bound_ms"] for r in subset])))
        g["median_paired_saving_ms"] = float(np.median([r["adaptive_latency_ms"]-r["screen_latency_ms"] for r in subset]))
        g["screen_faster_inputs"] = sum(r["adaptive_latency_ms"]>r["screen_latency_ms"] for r in subset)
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/"paired.csv",proof)
    write_json(out/"summary.json",stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze","measure","verify"))
    parser.add_argument("--bank",type=Path,default=HERE/"frozen")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--data",type=Path,help="Recorded measurement directory for verify")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.out)
    else:
        if args.action == "measure":
            measure(args.bank,args.out)
        verify(args.bank,args.data or args.out,args.out)
