"""Local engineering probe of original versus column-layout forward kernels.

Synthetic model timing only: this is neither soar planning latency nor formal
admission evidence. Both dense/sparse inputs, both orders, and every request are
retained. The production controller does not use the column-layout candidate.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import tempfile
from time import perf_counter_ns

import numpy as np

from experiments.nonlinear_screen.bounds import LocalQuadraticModel
from experiments.first_tick.native_forward import ForwardBounds as Previous
from .column_forward import ForwardBounds as Columns


def model(seed, sparse):
    rng = np.random.default_rng(seed)
    cap,n,m = 60,12,4
    a = np.tile(.9*np.eye(n),(cap,1,1))+rng.normal(0,.015,(cap,n,n))
    if sparse:
        a[rng.random(a.shape)<.7] = -0.
    return LocalQuadraticModel(a,rng.normal(0,.1,(cap,n,m)),rng.normal(0,.03,(cap,n)),
        rng.normal(0,2.,n),rng.normal(0,.1,n),rng.uniform(.5,2.,n),rng.uniform(.2,1.,m),
        rng.uniform(2.,5.,n),np.full(m,-.35),np.full(m,.35),1.)


def signature(result):
    h=hashlib.sha256()
    for key in ('raw_free_lower','raw_box_dual','status'):
        h.update(result[key].tobytes())
    for value in result['free_controls']:
        h.update(b'none' if value is None else value.tobytes())
    h.update(json.dumps(result['counters'],sort_keys=True).encode())
    return h.hexdigest()


def run(out):
    out=Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    tasks=[(i,bool(i%2),model(i,bool(i%2))) for i in range(32)]
    records=[]
    with tempfile.TemporaryDirectory() as generated:
        engines={'previous':Previous(generated),'columns':Columns(generated)}
        metadata={name:engine.metadata for name,engine in engines.items()}
        for repeat in range(6):
            for i,sparse,task in tasks:
                order=('previous','columns') if (repeat+i)%2==0 else ('columns','previous')
                pair={}
                for label in order:
                    began=perf_counter_ns()
                    result=engines[label].evaluate_raw(task,range(30,61,5))
                    ns=perf_counter_ns()-began
                    digest=signature(result)
                    pair[label]=digest
                    records.append({'pass':repeat,'seed':i,'sparse':sparse,'order':list(order),
                                    'arm':label,'wall_ns':ns,'signature':digest})
                if len(set(pair.values()))!=1:
                    raise AssertionError(f'Complete raw witness mismatch: pass {repeat} seed {i}')
    (out/'observations.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in records))
    summary={'scope':'synthetic local forward-only engineering probe; no planner or formal claims',
             'platform':platform.platform(),'machine':platform.machine(),'numpy':np.__version__,
             'metadata':metadata,'requests':len(records),'matched_pairs':len(records)//2,
             'normal_gc':True,'summaries':{}}
    for label in ('previous','columns'):
        values=np.array([r['wall_ns'] for r in records if r['arm']==label])/1e6
        summary['summaries'][label]={'p50_ms':float(np.quantile(values,.5)),
            'p95_ms':float(np.quantile(values,.95)),'max_ms':float(np.max(values))}
    summary['raw_sha256']=hashlib.sha256((out/'observations.jsonl').read_bytes()).hexdigest()
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='metadata'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    run(parser.parse_args().out)
