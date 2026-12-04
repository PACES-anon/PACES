"""Counterbalanced held-out and repeat timings for physical canonical dispatch."""
import argparse
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from experiments.persson_ldl.native import native_info
from experiments.rotor_tail import bench as previous
from . import api,cohort

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = "requests.jsonl.gz"


def sources():
    names = ("api.py","planner.py","cohort.py","bench.py","protocol.md","verify.py")
    return previous.sources() | {str((HERE/name).relative_to(previous.prior.ROOT)):previous.prior.file_digest(HERE/name)
                                 for name in names} | {
        "experiments/rotor_tail/bench.py":previous.prior.file_digest(previous.HERE/"bench.py")
    }


def as_record(r):
    row = r.copy()
    for name in ("queue","controls","search_queue","search_controls"):
        value=row[name]
        row[name+"_sha256"]=None if value is None else previous.array_digest(value)
        row[name]=None if value is None else np.asarray(value).tolist()
    for name in ("lower","suffix","head_floors","candidates"):
        row[name]={str(h):None if v is None or not np.isfinite(v) else float(v) for h,v in row[name].items()}
    return row


def measure(out, primary=None):
    if out.exists():
        raise FileExistsError(f"Choose a fresh measurement directory: {out}")
    frozen=sources()
    repeat=primary is not None
    items=cohort.inputs()
    declared=[previous.prior.model_input(i,v) for i,v in enumerate(items)]
    primary_hash=None
    if repeat:
        from .verify import load
        meta, _, _ = load(primary)
        if meta["repeat"] or meta["inputs"]!=declared:
            raise ValueError("Independent timing process requires the full primary cohort")
        primary_hash=meta["archive_sha256"]
    order=cohort.schedule(repeat)
    modes=("window","fast") if repeat else cohort.METHODS
    cache,setup=api.prepare(items,modes=modes)
    warmup=[]
    for item in items[:2]:
        state=np.zeros_like(item.case.x0)
        state[:3]=(.1,-.05,.18)
        warm=replace(item,case=replace(item.case,x0=state))
        for mode in modes:
            r=api.request(warm,mode,cache)
            if r["status"]!=1 or r["failed_candidates"]:
                raise ArithmeticError(f"Warmup failed: {mode}")
            warmup.append(dict(price=item.case.price,mode=mode,time_ns=r["elapsed_ns"]))
    out.parent.mkdir(parents=True,exist_ok=True)
    loads=[]
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"archive"
        stage.mkdir()
        with gzip.open(stage/RAW,"wt",compresslevel=6) as fp:
            for n,(i,mode,rep) in enumerate(order,1):
                item=items[i]
                tick=perf_counter_ns()
                observed=replace(item,case=replace(item.case,x0=item.case.x0.copy()))
                try:
                    result=api.request(observed,mode,cache)
                except (ArithmeticError,RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                    elapsed=perf_counter_ns()-tick
                    row=dict(status=0,error=f"{type(exc).__name__}: {exc}",wall_ns=elapsed,
                             failed_candidates=1,elapsed_ns=elapsed,T=None,J=None)
                else:
                    elapsed=perf_counter_ns()-tick
                    row=as_record(result) | dict(wall_ns=elapsed,error=None)
                row.update(index=i,label=item.label,mode=mode,repeat=rep)
                fp.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
                if n%48==0:
                    loads.append(dict(count=n,load=os.getloadavg() if hasattr(os,"getloadavg") else None))
                    fp.flush()
                    print(f"{n}/{len(order)} requests",flush=True)
        if sources()!=frozen:
            raise RuntimeError("Measured source changed during the batch")
        manifest=dict(inputs=declared,repeat=repeat,primary_archive_sha256=primary_hash,
                      archive_sha256=previous.prior.file_digest(stage/RAW),sources=frozen,
                      modes=modes,settings=api.SETTINGS,native=native_info(),setup=setup,
                      warmup=warmup,loads=loads,platform=platform.platform(),python=platform.python_version(),
                      numpy=np.__version__,threads={key:os.environ.get(key) for key in
                      ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")})
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
        stage.rename(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="action",required=True)
    for name in ("measure","verify"):
        command=commands.add_parser(name)
        command.add_argument("--out",type=Path,required=True)
        command.add_argument("--primary",type=Path)
        if name=="verify":
            command.add_argument("--data",type=Path,required=True)
    a=p.parse_args()
    from .verify import verify
    if a.action=="measure":
        measure(a.out,a.primary)
        verify(a.out,a.out,a.primary)
    else:
        verify(a.data,a.out,a.primary)
