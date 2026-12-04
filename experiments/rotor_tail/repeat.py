"""Repeat the fixed difficult-input timing in a fresh process; compare native winners with the archive."""
import argparse
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from time import perf_counter_ns

from experiments.persson_ldl import problem
from experiments.persson_ldl.native import native_info
from experiments.persson_ldl.verify import write_csv
from . import bench, bounds, cohort, window

np = bench.np
MODES = ("previous","window")
RAW = "requests.jsonl.gz"
PERMUTATION_SEED = 20261114


def schedule():
    starts=np.random.default_rng(PERMUTATION_SEED).permutation(cohort.STARTS)
    first=[]
    for rank,start in enumerate(starts):
        prices=(0,1) if rank%2==0 else (1,0)
        for j,price in enumerate(prices):
            modes=MODES if (rank+j)%2==0 else MODES[::-1]
            first.extend((2*int(start)+price,m) for m in modes)
    return [(i,m,1) for i,m in first]+[(i,m,2) for i,m in reversed(first)]


def inputs_and_primary(directory):
    meta=json.loads((directory/"manifest.json").read_text())
    items=cohort.inputs()
    if (meta["archive_sha256"]!=bench.prior.file_digest(directory/RAW)
            or meta["sources"]!=bench.sources()
            or meta["inputs"]!=[bench.prior.model_input(i,item) for i,item in enumerate(items)]
            or meta["settings"]!=bench.prior.SETTINGS["rotor"]):
        raise ValueError("Primary dataset, model or implementation changed")
    index={}
    with gzip.open(directory/RAW,"rt") as fp:
        for line in fp:
            r=json.loads(line)
            if r["repeat"]==1 and r["mode"] in MODES:
                index[r["index"],r["mode"]]={k:r[k] for k in
                    ("T","J","controls","queue","canonical","qps","failed_candidates","head_first")}
    if set(index)!={(i,m) for i in range(len(items)) for m in MODES}:
        raise ValueError("Primary records for both methods required for all fixed inputs")
    return items,index,meta["archive_sha256"]


def source_stamps():
    return bench.sources() | {"experiments/rotor_tail/repeat.py":bench.prior.file_digest(Path(__file__))}


def checkout_info():
    project=bench.prior.ROOT
    def git(*args):
        return subprocess.check_output(["git","-C",str(project),*args],text=True).strip()
    try:
        return dict(commit=git("rev-parse","HEAD"),clean_before_timing=not git("status","--porcelain"))
    except (OSError,subprocess.CalledProcessError):
        return dict(commit=None,clean_before_timing=None)


def digest(a):
    return None if a is None else bench.array_digest(a)


def compact(result, primary):
    record={k:result[k] for k in ("wall_ns","dispatch_total_ns","setup_ns","native_solve_ns",
                                    "certificate_ns","recovery_ns","teardown_ns","bookkeeping_ns",
                                    "T","J","qps","failed_candidates","head_first")}
    record["last_horizon"]=result["candidates"][-1]["T"]
    record["iterations"]=sum(c["iterations"] for c in result["candidates"])
    record["canonical"]={k:result["canonical"][k] for k in ("T","J","status","wall_ns","iterations","error")}
    for source,target,base in ((result,record,primary),
                               (result["canonical"],record["canonical"],primary["canonical"])):
        for key in ("controls","queue"):
            fingerprint=digest(source[key])
            target[key+"_sha256"]=fingerprint
            if fingerprint!=digest(base[key]):
                # Preserve the actual numbers if the platform differs from the original build.
                target[key]=source[key]
    return record


def measure(primary,out):
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    items,index,primary_hash=inputs_and_primary(primary)
    stamp=source_stamps()
    repository=checkout_info()
    library=native_info()
    start=perf_counter_ns()
    original=problem.prepare(items)
    transferred=bounds.prepare(items)
    leading=window.prepare(items)
    preparation=perf_counter_ns()-start
    warm=[]
    for item in items[:2]:
        warm_case=replace(item,case=replace(item.case,x0=np.zeros_like(item.case.x0)))
        for mode in MODES:
            result=bench.request(warm_case,mode)
            if result["failed_candidates"] or result["canonical"]["status"]!=1:
                raise ArithmeticError("Disjoint warm-up failed")
            warm.append(dict(mode=mode,price=item.case.price,wall_ns=result["wall_ns"]))
    order=schedule()
    load=os.getloadavg if hasattr(os,"getloadavg") else lambda:None
    host=[dict(completed=0,load=load())]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"staged"
        stage.mkdir()
        with gzip.open(stage/RAW,"wt",compresslevel=6) as f:
            for ordinal,(i,mode,rep) in enumerate(order,1):
                record=compact(bench.request(items[i],mode),index[i,mode])
                f.write(json.dumps(dict(index=i,mode=mode,repeat=rep,**record),
                                   separators=(",",":"),allow_nan=False)+"\n")
                if ordinal%24==0:
                    f.flush()
                    host.append(dict(completed=ordinal,load=load()))
                    print(f"{ordinal}/{len(order)}",flush=True)
        if source_stamps()!=stamp:
            raise RuntimeError("Implementation changed during measurement")
        manifest=dict(primary_archive_sha256=primary_hash,archive_sha256=bench.prior.file_digest(stage/RAW),
                      inputs=[bench.prior.model_input(i,v) for i,v in enumerate(items)],sources=stamp,
                      methods=MODES,repetitions=2,permutation_seed=PERMUTATION_SEED,repository=repository,
                      native=library,settings=bench.prior.SETTINGS["rotor"],warmup=warm,
                      preparation_ns=preparation,model_preparation=[original,transferred,leading],
                      python=platform.python_version(),numpy=np.__version__,host=platform.platform(),
                      logical_cpus=os.cpu_count(),load_samples=host,threads={k:os.environ.get(k) for k in
                      ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")})
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
        stage.rename(out)


def vector_check(record,base,key):
    stamp=record[key+"_sha256"]
    if stamp is not None and stamp==digest(base[key]):
        return 0.
    values=record.get(key)
    if digest(values)!=stamp:
        raise ValueError("Missing numerical discrepancy evidence")
    if values is None or base[key] is None or np.shape(values)!=np.shape(base[key]):
        return None
    return float(np.max(np.abs(np.asarray(values)-base[key])))


def verify(primary,data,out):
    items,reference,primary_hash=inputs_and_primary(primary)
    meta=json.loads((data/"manifest.json").read_text())
    if (meta["primary_archive_sha256"]!=primary_hash or meta["sources"]!=source_stamps()
            or meta["archive_sha256"]!=bench.prior.file_digest(data/RAW) or meta["permutation_seed"]!=PERMUTATION_SEED
            or meta["settings"]!=bench.prior.SETTINGS["rotor"] or meta["methods"]!=list(MODES)
            or meta["repetitions"]!=2 or meta["inputs"]!=[bench.prior.model_input(i,v) for i,v in enumerate(items)]):
        raise ValueError("Primary or repeat archive provenance mismatch")
    with gzip.open(data/RAW,"rt") as fp:
        raw=[json.loads(line) for line in fp]
    if [(r["index"],r["mode"],r["repeat"]) for r in raw]!=schedule():
        raise ValueError("Unexpected repeat schedule")
    checks=[]
    for r in raw:
        base=reference[r["index"],r["mode"]]
        if (r["wall_ns"]<=0 or r["dispatch_total_ns"]!=r["wall_ns"]+r["canonical"]["wall_ns"]
                or r["wall_ns"]!=sum(r[k] for k in ("setup_ns","native_solve_ns","teardown_ns","recovery_ns","certificate_ns","bookkeeping_ns"))):
            raise ValueError("Inconsistent repeat timing")
        same=r["T"] is not None and r["T"]==base["T"]
        record=dict(index=r["index"],mode=r["mode"],repeat=r["repeat"],same_T=same,
                    same_qps=r["qps"]==base["qps"],same_head=r["head_first"]==base["head_first"],
                    failed=r["failed_candidates"],canonical_status=r["canonical"]["status"])
        passed=same and record["same_qps"] and record["same_head"] and not record["failed"] and record["canonical_status"]==1
        for label,source,ref in (("ordinary",r,base),("canonical",r["canonical"],base["canonical"])):
            if source["T"]!=r["T"]:
                passed=False
            j=abs(source["J"]-ref["J"]) if source["J"] is not None and ref["J"] is not None else None
            u=vector_check(source,ref,"controls")
            q=vector_check(source,ref,"queue")
            record[label+"_J_delta"],record[label+"_u_delta"],record[label+"_queue_delta"]=j,u,q
            record[label+"_exact"]=j==0 and u==0 and q==0
            passed=passed and j is not None and j<=bench.prior.COST_RTOL*max(1.,abs(ref["J"])) and u is not None and q is not None and max(u,q)<=bench.prior.QUEUE_ATOL
        checks.append(record | dict(passed=bool(passed)))
    idx={(r["index"],r["mode"],r["repeat"]):r for r in raw}
    summary,orders=[],[]
    for metric,field in (("ordinary","wall_ns"),("canonical","dispatch_total_ns")):
        values={m:np.array([[idx[i,m,n][field]*1e-6 for n in (1,2)] for i in range(len(items))]) for m in MODES}
        for n in (0,1):
            p,q=(float(np.percentile(values[m][:,n],95)) for m in MODES)
            orders.append(dict(metric=metric,repeat=n+1,previous_p95_ms=p,window_p95_ms=q,
                               p95_saving_ms=p-q,p95_saving_pct=100*(p-q)/p))
        med={m:np.mean(arr,axis=1) for m,arr in values.items()}  # median of two repeats
        p,q=(float(np.percentile(med[m],95)) for m in MODES)
        summary.append(dict(metric=metric,inputs=len(items),repeats=2,previous_p50_ms=float(np.median(med["previous"])),
                            window_p50_ms=float(np.median(med["window"])),previous_p95_ms=p,window_p95_ms=q,
                            p95_saving_ms=p-q,p95_saving_pct=100*(p-q)/p,
                            orders_lower=sum(r["p95_saving_ms"]>0 for r in orders if r["metric"]==metric)))
    report=dict(requests=len(raw),inputs=len(items),matched=sum(c["passed"] for c in checks),
                matched_horizons=sum(c["same_T"] for c in checks),
                exact_ordinary=sum(c["ordinary_exact"] for c in checks),
                exact_canonical=sum(c["canonical_exact"] for c in checks),
                archive_sha256=meta["archive_sha256"])
    out.mkdir(parents=True,exist_ok=True)
    for file,rows in (("summary",summary),("by_order",orders),("checks",checks)):
        write_csv(out/(file+".csv"),rows)
    (out/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
    if report["matched"]!=len(raw):
        raise ArithmeticError("Repeat decisions differed beyond tolerance or numerical solve failed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("measure","verify"))
    p.add_argument("--primary",type=Path,required=True)
    p.add_argument("--data",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.action=="measure":
        measure(a.primary,a.out)
        verify(a.primary,a.out,a.out)
    else:
        verify(a.primary,a.data or a.out,a.out)
