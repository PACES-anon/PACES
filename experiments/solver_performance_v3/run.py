"""Identical-input v2/v3 timing, followed by full local audits on both paths."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import shlex
import sys
import time
from unittest.mock import patch

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.solver_performance_v2.run import (COMMIT, THREADS, attempt, check_local, get_fixtures,
                                                   hashes, write_csv)
METHODS=("v2","v3")
CORE_KEYS={"X","U","T_star","T_hist","attempted_horizons","scanned"}


def extended_result(output):
    """Timing has stopped; preserve optional algorithm counters without reading its controls twice."""
    if output is None:
        return {}
    d={}
    for k,v in output.items():
        if k in CORE_KEYS:
            continue
        if isinstance(v,(np.ndarray,np.generic)):
            v=v.tolist()
        try:
            json.dumps(v,allow_nan=False)
        except (TypeError,ValueError):
            continue
        d[k]=v
    return d


def source_hashes(hop):
    h=hashes(hop)
    paths=[HERE/"PROTOCOL.md",HERE/"run.py",HERE/"aggregate.py"]
    for ext in ("*.c","*.h","*.cpp"):
        paths.extend((ROOT/"reproduction").rglob(ext))
    for p in paths:
        h[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return h


def build_native(prepare, directory):
    """Observe actual compiler invocations; report flags and digests without local paths."""
    compiler_runs=[]
    real_run=subprocess.run
    def traced(argv,*args,**kwargs):
        command=[str(x) for x in argv]
        if "-o" in command and any(s.endswith(".c") for s in command):
            public=[]
            for i,token in enumerate(command):
                if i and command[i-1]=="-o":
                    public.append("<library>")
                elif token.endswith(".c") or Path(token).is_absolute():
                    public.append(Path(token).name)
                else:
                    public.append(token)
            compiler_runs.append(public)
        return real_run(argv,*args,**kwargs)
    with patch.object(subprocess,"run",traced):
        enabled=prepare(directory)
    if not enabled or not compiler_runs:
        raise RuntimeError("Native build/load or clean-directory compiler capture failed before warmup.")
    cc=shlex.split(os.environ.get("CC") or "cc")
    banner=real_run([*cc,"--version"],capture_output=True,text=True,check=True).stdout.splitlines()[0]
    return dict(prepared=True,compiler=Path(cc[0]).name,compiler_version=banner,
                compile_commands=compiler_runs,library_digests={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                for p in Path(directory).iterdir() if p.is_file()})


def timing(blocks, methods, ddp, bounded, physical, hop, dest, native):
    import native_backward
    meta=dict(HOP=COMMIT,platform=platform.platform(),machine=platform.machine(),numpy=np.__version__,
              scipy=scipy.__version__,python=platform.python_version(),threads={k:os.environ[k] for k in THREADS},
              sha256=source_hashes(hop),native=native,warmup={},load_start=os.getloadavg(),load_after_round={},
              utc_start=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    def save():
        (dest/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    dest.mkdir(parents=True)
    save()
    start=time.monotonic()
    with gzip.open(dest/"attempts.jsonl.gz","wt",compresslevel=3) as raw:
        for cases in blocks:
            group=cases[0].group
            for m,s in methods.items():
                row=attempt(cases[0],s,m,-1,-1,ddp,bounded,physical)
                meta["warmup"][group+"_"+m]=row.get("solver_error") or row.get("validation_error")
            for rep in range(3):
                for i,f in enumerate(cases):
                    order=METHODS if (i+rep)%2==0 else METHODS[::-1]
                    for slot,m in enumerate(order):
                        result=[None]
                        def keep(*args,**kw):
                            result[0]=methods[m](*args,**kw)
                            return result[0]
                        dispatch_before=native_backward.backend_counts()
                        row=attempt(f,keep,m,rep,slot,ddp,bounded,physical)
                        row["native_dispatch"]={k:v-dispatch_before[k] for k,v in native_backward.backend_counts().items()}
                        row["counters"]=extended_result(result[0])
                        if "U" in row:
                            u=np.asarray(row["U"])-f.args[2]
                            row["input_effort"]=.5*float(np.sum((u@f.args[4])*u))
                        raw.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
                raw.flush()
                meta["load_after_round"][f"{group}_{rep}"]=os.getloadavg()
                save()
                print(f"{group}: completed round {rep+1}",flush=True)
    meta["elapsed_s"]=time.monotonic()-start
    meta["sha256_after"]=source_hashes(hop)
    meta["sources_unchanged"]=all(meta["sha256_after"].get(k)==v for k,v in meta["sha256"].items())
    save()
    print("Formal timing complete.",flush=True)


def audit(blocks,methods,ddp,dest):
    import native_backward
    rows=[]
    for cases in blocks:
        for f in cases:
            for m,solver in methods.items():
                p=0
                prior=native_backward.backend_counts()
                def collect(X,U,result,accepted):
                    nonlocal p,prior
                    p+=1
                    ix=dict(group=f.group,case=f.key,method=m,outer=p,T=int(result.horizon),
                            K=int(result.scanned),accepted=bool(accepted))
                    if m=="v3":
                        after=native_backward.backend_counts()
                        ix["native_fallbacks"]=after["scipy"]-prior["scipy"]
                        ix["native_calls"]=after["native"]-prior["native"]
                        prior=after
                    try:
                        ix.update(check_local(f,X,U,result))
                    except Exception as exc:
                        ix["error"]=repr(exc)
                    rows.append(ix)
                with patch.object(ddp,"linearize_trajectory",f.jac):
                    try:
                        solver(f.model,*f.args,max_iter=f.passes-1,wrap_idx=f.wrap,stopping="prefix",audit_pass=collect)
                    except Exception as exc:
                        rows.append(dict(group=f.group,case=f.key,method=m,outer=p+1,error=repr(exc)))
    write_csv(dest/"local_audit.csv",rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--phase",choices=("all","time","audit"),default="all")
    a=parser.parse_args()
    if a.phase!="audit" and a.out.exists():
        parser.error("Timing needs a fresh destination.")
    if sys.flags.optimize or any(os.environ.get(k)!="1" for k in THREADS):
        parser.error("Enable assertions and set BLAS / OMP thread counts to 1 before starting Python.")
    hop=a.hop.resolve()
    if subprocess.check_output(["git","-C",str(hop),"rev-parse","HEAD"],text=True).strip()!=COMMIT:
        parser.error("Wrong HOP checkout.")
    sys.path[:0]=[str(hop),str(ROOT/"reproduction"),str(HERE.parent/"bounded_quad"),str(HERE.parent/"closed_loop")]
    import ddp
    import bounded_quad
    import docking_mpc
    from summarize import physical
    from prefix_v2 import solve_prefix_v2
    from prefix_v3 import solve_prefix_v3, prepare_native
    from experiments.solver_performance_v3.aggregate import summarize
    blocks=get_fixtures(ddp,bounded_quad,docking_mpc)
    methods={"v2":solve_prefix_v2,"v3":solve_prefix_v3}
    with tempfile.TemporaryDirectory(prefix="horizon-v3-") as directory:
        native=build_native(prepare_native,directory)
        import native_backward
        if not native_backward.native_ready():
            raise RuntimeError("Native backward dispatch is not enabled.")
        if a.phase!="audit":
            timing(blocks,methods,ddp,bounded_quad,physical,hop,a.out,native)
        if a.phase!="time":
            if a.phase=="audit":
                frozen=json.loads((a.out/"metadata.json").read_text())
                current=source_hashes(hop)
                if any(current.get(k)!=v for k,v in frozen["sha256"].items()) or native["compile_commands"]!=frozen["native"]["compile_commands"]:
                    raise RuntimeError("Code or compiler options differ from the archived timed configuration.")
            audit(blocks,methods,ddp,a.out)
            summarize(a.out)
            print("Independent local audits and paired summaries complete.",flush=True)


if __name__=="__main__":
    main()
