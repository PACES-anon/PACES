"""Pair the two horizon searches on prior Scout turning QPs in both execution orders."""
import argparse
import csv
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter_ns

from experiments.scout_turn import closed_loop as turn  # sets numerical threads before NumPy
from experiments.scout_screen.planner import ScreenPrepared
from .duals import BANK
from .search import FastPrepared

import clarabel
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "scout_turn" / "heldout"
CYCLES = (0, 1, 2, 3, 4, 5, 15, 35)
METHODS = ("screen", "bank")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def vector_hash(vector):
    return sha256(np.asarray(vector, dtype="<f8").tobytes()).hexdigest()


def sources():
    return {p.name: digest(p) for p in (BANK, HERE / "duals.py", HERE / "search.py", Path(__file__))}


def inputs():
    base = BASE / "episodes.jsonl.gz"
    if digest(base) != json.loads((BASE / "protocol.json").read_text())["archive_sha256"]:
        raise ValueError("Prior scout_turn archive differs from its timing manifest")
    with gzip.open(base, "rt") as f:
        episodes = sorted((r for r in map(json.loads, f) if r["budget_ms"] == 50 and
                           r["mode"] == "capture"), key=lambda r: r["seed"])
    template = turn.make_template()
    result = []
    for r in episodes:
        for i in CYCLES:
            p = r["plans"][i]
            if p["status"] != "on_time" or p["cycle"] != i:
                raise ValueError("Prior request missing")
            x = np.array(p["requested_x0"])
            result.append((r["seed"], i, replace(template, x0=x), p))
    if len(result) != 32*len(CYCLES) or len({vector_hash(c.x0) for _,_,c,_ in result}) != len(result):
        raise ValueError("Expected 256 distinct, prespecified QP observations")
    return result


def controllers():
    template = turn.make_template()
    warm = replace(template, x0=np.array([-.933,.118,.091,.095,.091,.095]))
    models, setup = {}, {}
    for method, cls in zip(METHODS, (ScreenPrepared, FastPrepared)):
        started = perf_counter_ns()
        models[method] = cls(template)
        setup[method] = (perf_counter_ns()-started)/1e6
        models[method].plan(warm)
    return models, setup


def jobs(bank):
    for repeat in (0,1):
        order = np.random.default_rng(71123 + repeat).permutation(len(bank))
        for i in order:
            methods = METHODS if (i + repeat) % 2 == 0 else METHODS[::-1]
            for slot, method in enumerate(methods):
                yield bank[i], repeat, slot, method


def trace(model, case, old):
    started = perf_counter_ns()
    plan = model.plan(case)
    elapsed = perf_counter_ns()-started
    if (plan["T"] != old["T"] or plan["J"] != old["J"]
            or not np.array_equal(plan["queue"], np.array(old["queue"]))):
        raise ValueError("Selected horizon, recovered objective or motor queue differs from archive")
    return {"T": plan["T"], "J": plan["J"], "queue_sha256": vector_hash(plan["queue"]),
            "qps": plan["qps"], "wall_ns": elapsed}


def summarize(rows, out):
    groups = {"all": CYCLES, "early": CYCLES[:6], "controls": CYCLES[6:]}
    summary = []
    for group, cycles in groups.items():
        for method in METHODS:
            paired = {}
            for r in rows:
                if r["cycle"] in cycles and r["method"] == method:
                    paired.setdefault((r["seed"],r["cycle"]), []).append(r)
            if len(paired) != 32 * len(cycles):
                raise ValueError("Missing paired observations")
            times, solves = [], []
            for pair in paired.values():
                if (sorted(r["slot"] for r in pair) != [0,1] or
                        sorted(r["repeat"] for r in pair) != [0,1] or pair[0]["qps"] != pair[1]["qps"]):
                    raise ValueError("Missing rotation or inconsistent solve count")
                solves.append(pair[0]["qps"])
                times.append(np.median([r["wall_ns"]/1e6 for r in pair]))
            summary.append(dict(group=group, method=method, inputs=len(times), qps=sum(solves),
                                p50_ms=np.median(times), p95_ms=np.percentile(times,95)))
    with (out/"summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    return summary


def measure(out):
    bank = inputs()
    signatures = sources()
    models, setup = controllers()
    out.mkdir(parents=True, exist_ok=True)
    path = out/"requests.jsonl.gz"
    rows = []
    with gzip.open(path, "xt") as f:
        for (seed,i,c,old), repeat, slot, method in jobs(bank):
            r = dict(seed=seed,cycle=i,repeat=repeat,slot=slot,method=method,
                     input_sha256=vector_hash(c.x0), **trace(models[method],c,old))
            rows.append(r)
            f.write(json.dumps(r,allow_nan=False)+"\n")
    if signatures != sources():
        raise ValueError("Measurement sources changed during paired run")
    info = dict(sources=signatures, archive_sha256=digest(path),
                prior_archive_sha256=digest(BASE/"episodes.jsonl.gz"), setup_ms=setup,
                python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                clarabel=clarabel.__version__, synthetic_anchor_qps=4640, bank_bytes=BANK.stat().st_size)
    (out/"protocol.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(summarize(rows,out),indent=2))


def verify(data, out):
    bank = inputs()
    models, _ = controllers()
    manifest = json.loads((data/"protocol.json").read_text())
    path = data/"requests.jsonl.gz"
    if (digest(path) != manifest["archive_sha256"] or
            digest(BASE/"episodes.jsonl.gz") != manifest["prior_archive_sha256"] or
            sources() != manifest["sources"]):
        raise ValueError("Measurement archive or implementation differs")
    checked = set()
    with gzip.open(path, "rt") as f:
        rows = list(map(json.loads,f))
    for r, ((seed,i,c,old), repeat,slot,method) in zip(rows, jobs(bank), strict=True):
        if ((r["seed"],r["cycle"],r["repeat"],r["slot"],r["method"]) != (seed,i,repeat,slot,method)
                or r["input_sha256"] != vector_hash(c.x0) or r["wall_ns"] <= 0
                or (r["T"],r["J"],r["queue_sha256"]) != (old["T"],old["J"],vector_hash(old["queue"]))):
            raise ValueError("Invalid archived paired run")
        key = (seed,i,method)
        if key not in checked:
            live = trace(models[method],c,old)
            if (live["qps"],live["T"],live["J"],live["queue_sha256"]) != (r["qps"],r["T"],r["J"],r["queue_sha256"]):
                raise ValueError("Fresh solve differs from measured record")
            checked.add(key)
    out.mkdir(parents=True, exist_ok=True)
    summarize(rows,out)
    print(f"Verified {len(checked)} unique method/input pairs in {len(rows)} timed requests.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("measure","verify"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--data", type=Path)
    args = cli.parse_args()
    if args.action == "measure":
        measure(args.out)
    else:
        verify(args.data or args.out,args.out)
