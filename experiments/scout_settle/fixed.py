"""Re-time the prior bank and compiled cuts on identical, previously recorded wheel QPs."""
import argparse
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import platform
from time import perf_counter_ns

from experiments.scout_refine import paired
from experiments.scout_refine.search import FastPrepared
from .affine import AffinePrepared, PLANES
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"scout_refine/heldout"
CYCLES = (0,2,4,6,10,14,18,22,30,38)
METHODS = {"bank": FastPrepared, "affine": AffinePrepared}


def sources():
    paths = [HERE/name for name in ("affine.py","affine_cuts.py","fixed.py","generate.py")]
    return {p.name:paired.digest(p) for p in (*paths, PLANES)} | {
        "previous_measurement": paired.digest(DATA/"protocol.json")}


def inputs():
    raw = DATA/"episodes.jsonl.gz"
    if paired.digest(raw) != json.loads((DATA/"protocol.json").read_text())["archive_sha256"]:
        raise ValueError("Prior Scout archive does not match its measurement manifest")
    with gzip.open(raw,"rt") as stream:
        episodes = sorted((r for r in map(json.loads,stream) if r["mode"]=="both" and r["budget_ms"]==50),
                          key=lambda r:r["seed"])
    template = paired.turn.make_template()
    bank = []
    for row in episodes:
        for i in CYCLES:
            p = row["plans"][i]
            if p["cycle"] != i or "queue" not in p:
                raise ValueError("Prespecified release missing its QP solution")
            bank.append((row["seed"],i,replace(template,x0=np.array(p["requested_x0"])),p))
    if len(bank) != 320 or len({i[0] for i in bank}) != 32:
        raise ValueError("Expected 32 historical seeds with ten requests each")
    return bank


def prepare():
    case = paired.turn.make_template()
    timer, solvers = {},{}
    warm = replace(case,x0=np.array([-.933,.118,.091,.095,.091,.095]))
    for label,cls in METHODS.items():
        start = perf_counter_ns()
        solvers[label] = cls(case)
        timer[label] = (perf_counter_ns()-start)/1e6
        solvers[label].plan(warm)
    return solvers,timer


def jobs(cases):
    for repeat in range(2):
        order = np.random.default_rng(81271+repeat).permutation(len(cases))
        for j in order:
            labels = tuple(METHODS) if (j+repeat)%2==0 else tuple(reversed(METHODS))
            for slot,label in enumerate(labels):
                yield cases[j],repeat,slot,label


def summarize(rows,out):
    summary = []
    for group in ("all","approach","acquire","align"):
        for label in METHODS:
            pairs = {}
            for r in rows:
                if (r["phase"]==group or group=="all") and r["method"]==label:
                    pairs.setdefault((r["seed"],r["cycle"]),[]).append(r)
            times, counts = [],[]
            for pair in pairs.values():
                if (sorted(r["repeat"] for r in pair)!=[0,1] or
                    sorted(r["slot"] for r in pair)!=[0,1] or pair[0]["qps"] != pair[1]["qps"]):
                    raise ValueError("Order, completeness or solve count mismatch")
                times.append(np.median([r["wall_ns"]/1e6 for r in pair]))
                counts.append(pair[0]["qps"])
            summary.append(dict(group=group,method=label,inputs=len(times),qps=sum(counts),
                                p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95))))
    with (out/"summary.csv").open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=summary[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    return summary


def measure(out):
    signatures=sources()
    cases=inputs()
    solvers,setup=prepare()
    out.mkdir(parents=True,exist_ok=True)
    path=out/"requests.jsonl.gz"
    rows=[]
    with gzip.open(path,"xt") as stream:
        for (seed,i,c,p),repeat,slot,label in jobs(cases):
            r=dict(seed=seed,cycle=i,phase=p["phase"],input_sha256=paired.vector_hash(c.x0),
                   repeat=repeat,slot=slot,method=label,**paired.trace(solvers[label],c,p))
            rows.append(r)
            stream.write(json.dumps(r,allow_nan=False)+"\n")
    if signatures != sources():
        raise RuntimeError("Sources changed during timing")
    info=dict(sources=signatures,archive_sha256=paired.digest(path),setup_ms=setup,
              cycles=CYCLES,threads=1,python=platform.python_version(),platform=platform.platform(),
              numpy=np.__version__,clarabel=paired.clarabel.__version__,plane_bytes=PLANES.stat().st_size)
    (out/"protocol.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(summarize(rows,out)))


def verify(data,out):
    manifest=json.loads((data/"protocol.json").read_text())
    path=data/"requests.jsonl.gz"
    if sources()!=manifest["sources"] or paired.digest(path)!=manifest["archive_sha256"]:
        raise ValueError("Fixed-input data or source changed")
    with gzip.open(path,"rt") as stream:
        rows=list(map(json.loads,stream))
    solvers,_=prepare()
    checked=set()
    for r,((seed,i,c,p),repeat,slot,label) in zip(rows,jobs(inputs()),strict=True):
        if ((r["seed"],r["cycle"],r["phase"],r["repeat"],r["slot"],r["method"])
            != (seed,i,p["phase"],repeat,slot,label) or r["input_sha256"]!=paired.vector_hash(c.x0)
            or (r["T"],r["J"],r["queue_sha256"])!=(p["T"],p["J"],paired.vector_hash(p["queue"]))
            or r["wall_ns"]<=0):
            raise ValueError("Archived request does not match prespecified benchmark")
        key=(seed,i,label)
        if key not in checked:
            live=paired.trace(solvers[label],c,p)
            if live["qps"]!=r["qps"]:
                raise ValueError("Current candidate solve count differs")
            checked.add(key)
    out.mkdir(exist_ok=True,parents=True)
    summarize(rows,out)
    print(f"{len(checked)} method/input pairs validated against {len(rows)} timed requests.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("measure","verify"))
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--data",type=Path)
    args=cli.parse_args()
    if args.action=="measure":
        measure(args.out)
    else:
        verify(args.data or args.out,args.out)
