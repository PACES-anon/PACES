"""Replay recorded SQP iterates through both extraction paths (no online solve).

The source data stand in for acados get_all/get_stats. Both arms call the
same frozen ft_recover public bridge. This measures the extraction and
motor/state checks only. Actual KKT and closed-loop timing require native runs.
"""
import argparse
import ctypes as ct
import gzip
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
import subprocess
import sys
import tempfile

import numpy as np
from experiments.first_tick.native import NativeIO, BatchedIO
from experiments.fixed_nmpc import backend as physical
from experiments.strict_runtime import sqp

SOURCE = r"""
#include <string.h>
typedef struct {const double *u, *x, *r; int n, iterations; double time;} record;
void get_all(void *s, void *i, void *o, const char *key, void *dst) {
    record *v=s;
    if(key[0]=='u') memcpy(dst,v->u,(size_t)(4*v->n)*sizeof(double));
    else memcpy(dst,v->x,(size_t)(12*(v->n+1))*sizeof(double));
}
void eval(void *s,void *i,void *o){}
void stat(void *s,const char *key,void *dst) {
    record *v=s;
    if (!strcmp(key,"sqp_iter")) *(int *)dst=v->iterations;
    else if (!strcmp(key,"time_tot")) *(double *)dst=v->time;
    else {
        const char *keys[]={"res_stat","res_eq","res_ineq","res_comp"};
        for(int j=0;j<4;++j) if (!strcmp(key,keys[j])) *(double *)dst=v->r[j];
    }
}
"""


class Record(ct.Structure):
    _fields_ = [("u",ct.c_void_p),("x",ct.c_void_p),("r",ct.c_void_p),
                ("n",ct.c_int),("iterations",ct.c_int),("time",ct.c_double)]


def old(io, case):
    u,x,r,i,t=io.recover()
    q=u+physical.MID
    bad_u=int(np.count_nonzero(~np.isfinite(u)))
    bad_x=int(np.count_nonzero(~np.isfinite(x)))
    violation=physical.motor_violation(u)
    history=np.clip(u,case.umin,case.umax).copy()
    return [u,x,r,q,history,i,t,bad_u,bad_x,violation]


def fused(recovery,case):
    u,x,r,q,history=recovery.read(case)
    d=recovery.diagnostics
    return [u,x,r,q,history,d.iterations,d.solver_time,d.bad_u,d.bad_x,d.violation]


def quantiles(values):
    return {"p50_us":float(np.median(values))/1000, "p95_us":float(np.percentile(values,95))/1000}


def run(audit,out):
    summary=json.loads((audit/"summary.json").read_text())
    if not summary["verified"] or not summary["protocol_complete"]:
        raise ValueError("Expected verified audit")
    samples=[]
    with tempfile.TemporaryDirectory() as temp:
        directory=Path(temp)
        (directory/"fixture.c").write_text(SOURCE)
        shared=directory/("fixture.dylib" if sys.platform=="darwin" else "fixture.so")
        subprocess.run(["cc","-O2","-fPIC","-dynamiclib" if sys.platform=="darwin" else "-shared",
                        str(directory/"fixture.c"),"-o",str(shared)],check=True)
        fixture=ct.CDLL(str(shared))
        bridge=NativeIO(directory)
        lib,_=sqp.kernel(directory)
        contexts={}
        for file,sha in sorted(summary["raw_files"].items()):
            source=audit/file
            if hashlib.sha256(source.read_bytes()).hexdigest()!=sha:
                raise ValueError(f"Changed audit shard {file}")
            with gzip.open(source,"rt") as f:
                for row in map(json.loads,f):
                    output=row["outputs"]["paces"]
                    n=output["T"]
                    if n not in contexts:
                        record=Record(n=n)
                        io=BatchedIO.__new__(BatchedIO)
                        io._horizon=n
                        io.native=bridge
                        io._integer,io._time=ct.c_int(),ct.c_double()
                        io._recover_arguments=tuple(ct.cast(v,ct.c_void_p) for v in
                            (fixture.get_all,fixture.eval,fixture.stat,ct.pointer(record)))+(None,None)
                        contexts[n]=(record,io,sqp.Recovery(io,lib),physical.case_for(n))
                    record,io,recovery,case=contexts[n]
                    u,x,r=[np.asarray(output[k],dtype=np.float64) for k in
                           ("raw_controls","nominal_states","residuals")]
                    if (u.shape,x.shape,r.shape)!=((n,4),(n+1,12),(4,)):
                        raise ValueError("Unexpected archived iterate dimensions")
                    record.u,record.x,record.r=u.ctypes.data,x.ctypes.data,r.ctypes.data
                    record.iterations=output["iterations"]
                    record.time=output["solver_time_s"]
                    calls=[("original",old,io),("fused",fused,recovery)]
                    if (row["pass"]+row["fixture"])%2:
                        calls.reverse()
                    answers={}
                    times={}
                    for label,func,arg in calls:
                        start=perf_counter_ns()
                        answers[label]=func(arg,case)
                        times[label]=perf_counter_ns()-start
                    for a,b in zip(answers["original"],answers["fused"]):
                        if np.asarray(a).tobytes()!=np.asarray(b).tobytes():
                            raise ArithmeticError("Extraction/diagnostic mismatch")
                    samples.append(dict(fixture=row["fixture"],repeat=row["pass"],cold=output["previous_controls"] is None,
                                        order=[x[0] for x in calls],ns=times))
    if len(samples)!=summary["comparison_groups"] or len({(r["fixture"],r["repeat"]) for r in samples})!=len(samples):
        raise ValueError("Wrong input census")
    report=dict(role="local component replay of archived arrays, no native SQP solve or fresh KKT calculation",
                host=platform.platform(),python=sys.version.split()[0],numpy=np.__version__,
                verified_extractions=len(samples),shards=summary["raw_files"],
                candidate_source_sha256=hashlib.sha256(Path(sqp.__file__).read_bytes()).hexdigest(),
                recovery_c_sha256=hashlib.sha256(sqp.SOURCE.read_bytes()).hexdigest(),
                groups={name:{arm:quantiles([s["ns"][arm] for s in samples if test(s)])
                        for arm in ["original","fused"]} for name,test in [
                        ("all",lambda s:True),("cold",lambda s:s["cold"]),("warm",lambda s:not s["cold"])]},
                rows=samples)
    print(json.dumps({k:report[k] for k in ("role","host","verified_extractions","groups")},indent=2))
    if out is not None:
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",type=Path,default=Path("experiments/strict_latency/rental/audit"))
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    run(args.audit,args.out)
