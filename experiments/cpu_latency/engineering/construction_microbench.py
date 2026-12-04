"""Local construction-only engineering check; not planner latency evidence."""
import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

from experiments.nonlinear_screen.bounds import LocalQuadraticModel
from .owned_model import model_from_owned_linearization

FIELDS=("A","B","d","x0","goal","q","r","qf","umin","umax")
ARMS=("copy","owned")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(model):
    h=hashlib.sha256()
    for name in FIELDS:
        a=getattr(model,name)
        h.update(str((a.dtype.str,a.shape)).encode());h.update(a.tobytes())
    h.update(np.float64(model.price).tobytes())
    return h.hexdigest()


def run(out,pairs):
    if out.exists():raise FileExistsError(out)
    if pairs<48 or pairs%2:raise ValueError('Use an even count of at least 48 pairs per pass')
    if not gc.isenabled():raise ValueError('Normal GC must remain enabled')
    rng=np.random.default_rng(20261113)
    template=dict(A=rng.normal(scale=.025,size=(60,12,12))+np.eye(12)[None]*.9,
        B=rng.normal(scale=.01,size=(60,12,4)),d=rng.normal(scale=.01,size=(60,12)),
        x0=rng.normal(scale=.1,size=12),goal=np.zeros(12),q=np.ones(12),r=np.ones(4),
        qf=np.ones(12)*2,umin=-np.ones(4),umax=np.ones(4),price=1.)
    expected=snapshot(LocalQuadraticModel(**template))
    root=Path(__file__).resolve().parents[3]
    paths=(Path(__file__),Path(__file__).with_name('owned_model.py'),root/'experiments/nonlinear_screen/bounds.py')
    registration=dict(scope=__doc__,passes=6,pairs_per_pass=pairs,seed=20261113,
        generation='All fields copied into fresh input arrays outside each clock; new A/B/d every request',
        retention='One latest result per arm retained; all timings/identity checks archived',
        validation='Complete original finite/shape/weight/box/price checks plus candidate ownership/alias checks',
        planned_copy_bytes=97920,normal_gc=gc.isenabled(),gc_threshold=gc.get_threshold(),
        python=sys.version,platform=platform.platform(),machine=platform.machine(),
        timing_scope='Local shared workstation; no affinity or exclusivity claim',
        source_hashes={str(p.relative_to(root)):digest(p) for p in paths})
    out.mkdir(parents=True)
    (out/'registration.json').write_text(json.dumps(registration,indent=2)+'\n')
    records=[];latest={}
    with gzip.open(out/'observations.jsonl.gz','wt') as stream:
        for p in range(6):
            indices=range(pairs) if p%2==0 else reversed(range(pairs))
            for index in indices:
                arms=ARMS if (index+p)%2==0 else ARMS[::-1]
                for position,arm in enumerate(arms):
                    # Input allocation and random generation never enter a
                    # constructor clock; both arms see independent fresh data.
                    value={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in template.items()}
                    constructor=LocalQuadraticModel if arm=='copy' else model_from_owned_linearization
                    w0,c0=time.perf_counter_ns(),time.thread_time_ns()
                    model=constructor(**value)
                    c1,w1=time.thread_time_ns(),time.perf_counter_ns()
                    verified=snapshot(model)==expected
                    readonly=all(not getattr(model,k).flags.writeable for k in FIELDS)
                    ownership=all((getattr(model,k) is value[k])==(arm=='owned') for k in ('A','B','d'))
                    row=dict(pass_index=p+1,pair=index,arm=arm,position=position,
                        wall_ns=w1-w0,thread_cpu_ns=c1-c0,output_hash=snapshot(model),
                        verified=verified,readonly=readonly,expected_ownership=ownership)
                    records.append(row);stream.write(json.dumps(row,separators=(',',':'))+'\n')
                    latest[arm]=model
                    if not (verified and readonly and ownership):raise ValueError('Constructor contract differs')
    groups=[]
    for p in range(1,7):
        for arm in ARMS:
            rows=[r for r in records if r['pass_index']==p and r['arm']==arm]
            groups.append(dict(pass_index=p,arm=arm,requests=len(rows),**{
                field:{'p50':float(np.percentile([r[field] for r in rows],50))/1e3,
                       'p95':float(np.percentile([r[field] for r in rows],95))/1e3,
                       'max':max(r[field] for r in rows)/1e3}
                for field in ('wall_ns','thread_cpu_ns')}))
    summary=dict(scope=__doc__,unit='microseconds (raw field suffixes retain ns in observations)',
        requests=len(records),numerical_identity=True,groups=groups,
        registration_sha256=digest(out/'registration.json'),raw_sha256=digest(out/'observations.jsonl.gz'),
        sources_unchanged=all(digest(root/p)==sha for p,sha in registration['source_hashes'].items()),
        limitations='No acados/SQP, no end-to-end timing, no exclusion of outliers, no causal PMU conclusion')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for p in range(1,7):
        old,new=(next(g for g in groups if g['pass_index']==p and g['arm']==a) for a in ARMS)
        print(f"pass {p}: CPU P50 {old['thread_cpu_ns']['p50']:.3f} -> {new['thread_cpu_ns']['p50']:.3f} us; "
              f"CPU P95 {old['thread_cpu_ns']['p95']:.3f} -> {new['thread_cpu_ns']['p95']:.3f} us; "
              f"wall P95 {old['wall_ns']['p95']:.3f} -> {new['wall_ns']['p95']:.3f} us")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--pairs',type=int,default=256)
    args=parser.parse_args();run(args.out,args.pairs)


if __name__=='__main__':main()
