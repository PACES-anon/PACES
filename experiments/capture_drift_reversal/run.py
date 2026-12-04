"""Acquire one balanced batch with and without reversal of the lateral disturbance."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.docking_capture_v4.run import COMMIT, THREADS, episode, source_hashes

CELLS = (("persistent", "v3"), ("persistent", "v4"),
         ("reversal", "v3"), ("reversal", "v4"))
SEEDS = range(500, 524)
CONTROL_SOURCES = ("prefix_v3.py", "prefix_qr_v3.py", "docking_v4.py", "docking_capture.py", "model_prefix.py",
                   "native_backward.py", "native_backward.c")


def design():
    for i, seed in enumerate(SEEDS):
        for base in (0, 1, 3, 2):
            condition, method = CELLS[(base+i) % 4]
            yield seed, condition, method


def plant(docking, condition):
    def exogenous(seed):
        start, slip, noise = docking.exogenous(seed)
        if condition == "reversal":
            slip[24:] *= -1.
        return start, slip, noise
    fields = ("GOAL", "ZERO_INPUT", "Q", "R", "QF", "TIME_COST", "HMIN", "model", "wrapped")
    return SimpleNamespace(N=160, exogenous=exogenous, **{key: getattr(docking,key) for key in fields})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(hop):
    result = source_hashes(hop)
    for name in ("run.py", "aggregate.py", "PROTOCOL.md"):
        p = HERE / name
        result[str(p.relative_to(ROOT))] = digest(p)
    return result


def run(hop, out, reference):
    if sys.flags.optimize or any(os.environ.get(k)!="1" for k in THREADS):
        raise RuntimeError("Enable assertions and set all four numerical thread counts to 1.")
    sha = subprocess.check_output(["git","-C",str(hop),"rev-parse","HEAD"],text=True).strip()
    if sha != COMMIT:
        raise ValueError("Wrong upstream HOP revision")
    before = hashes(hop)
    main = json.loads(reference.read_text())
    if not main["complete"]:
        raise ValueError("The reference main batch is incomplete")
    for name in CONTROL_SOURCES:
        key = "reproduction/"+name
        if before[key] != main["sha256"][key]:
            raise ValueError("Main and reversal controller sources differ: "+key)
    sys.path[:0] = [str(hop),str(ROOT/"reproduction"),str(HERE.parent/"closed_loop")]
    import scipy
    import docking_mpc
    from docking_v4 import make_solver
    from prefix_v3 import prepare_native, solve_prefix_v3
    from native_backward import backend_counts
    from experiments.solver_performance_v3.run import build_native
    factories = {"v3": lambda: solve_prefix_v3, "v4": make_solver}
    plants = {c: plant(docking_mpc,c) for c,_ in CELLS}
    raw = out/"episodes.jsonl.gz"
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="capture-reversal-") as tmp:
        native = build_native(prepare_native,tmp)
        meta = dict(complete=False, HOP=sha, sha256=before, main_metadata_sha256=digest(reference),
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    system=platform.platform(), native=native, threads={k:os.environ[k] for k in THREADS},
                    start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),load_start=os.getloadavg())
        meta_file = out/"metadata.json"
        meta_file.write_text(json.dumps(meta,indent=2)+"\n")
        for name, factory in factories.items():
            episode(100,True,50,name,factory(),plants["persistent"],3,False)
        counts = {m: Counter() for m in factories}
        with gzip.open(raw,"xt",encoding="utf-8",compresslevel=3) as file:
            for seed, condition, name in design():
                controller = factories[name]()
                old = backend_counts()
                row = episode(seed,True,50,name,controller,plants[condition],24,False)
                new = backend_counts()
                row["drift_condition"] = condition
                row["backward_dispatch"] = {k:new[k]-old[k] for k in old}
                counts[name].update(row["backward_dispatch"])
                file.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        if hashes(hop) != before:
            raise RuntimeError("Source changed during the batch")
        meta.update(complete=True,episodes=96,raw_sha256=digest(raw),load_end=os.getloadavg(),
                    end_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                    backward_dispatch={k:dict(v) for k,v in counts.items()})
        meta_file.write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--main-meta",type=Path,required=True)
    args=parser.parse_args()
    run(args.hop.resolve(),args.out,args.main_meta)
