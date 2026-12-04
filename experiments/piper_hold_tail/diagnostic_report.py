"""Rebuild incident and lifecycle summaries from the diagnostic event and per-thread clocks."""
import argparse
import json
from pathlib import Path

import numpy as np
from experiments.piper_transfer.run import digest, save_json


def quantiles_ns(values):
    return dict(count=len(values), **{f'p{q}_ms':float(np.percentile(values,q)/1e6) for q in (50,95,100)})


def read(folder):
    for name, expected in json.loads((folder/'sha256.json').read_text()).items():
        if digest(folder/name) != expected:
            raise ValueError(f'Diagnostic artifact hash mismatch: {folder/name}')
    protocol=json.loads((folder/'protocol.json').read_text())
    summary=json.loads((folder/'summary.json').read_text())
    with np.load(folder/'clocks.npz',allow_pickle=False) as data:
        rows, stages, events = (data[name] for name in ('meta','exclusive_stage_ns','gc_events'))
    np.testing.assert_array_equal(stages[:,:,0].sum(axis=1),rows[:,5]-rows[:,4])
    np.testing.assert_array_equal(stages[:,:,1].sum(axis=1),rows[:,7])
    return protocol,summary,rows,stages,events


def lifecycle(folder):
    proto,summary,rows,stages,events=read(folder)
    gen2=events[events[:,3]==2]
    request_boundary={}
    for name, pos in (('in_requests',gen2[:,4]>=0),('outside_requests',gen2[:,4]<0)):
        which=gen2[pos]
        wall=(which[:,1]-which[:,0])/1e6
        request_boundary[name]=dict(count=len(which), total_wall_ms=float(wall.sum()),
                                    total_thread_cpu_ms=float(which[:,2].sum()/1e6),
                                    max_wall_ms=float(np.max(wall,initial=0)))
    kernel={}
    for name,entry in proto['cgroup_cpu_before'].items():
        a,b=entry['stats'],proto['cgroup_cpu_after'][name]['stats']
        if 'throttled_usec' in a:
            kernel[name]=b['throttled_usec']-a['throttled_usec']
    cases=[]
    for r in summary['slow_returns']:
        cases.append({k:r[k] for k in ('method','budget_ms','round','tick','service_ms','thread_cpu_ms',
                                        'runqueue_ms','gc_in_service','involuntary_switches','voluntary_switches',
                                        'minor_faults','major_faults','solves')} |
                     dict(canonical_qp_exclusive_cpu_ms=r['stage_ms']['canonical_qp'][1],
                          other_ungc_qp_thread_cpu_ms=r['thread_cpu_ms']-r['stage_ms']['gc'][1]-r['stage_ms']['canonical_qp'][1]))
    gated_hold=(rows[:,2]==summary['method_id'].index('gated'))&(rows[:,3]>=3000)
    return dict(launched=len(rows),gen2=request_boundary,service_exceeding_20_ms=cases,
                gated_hold_service=quantiles_ns(rows[gated_hold,6]),
                kernel_cgroup_throttled_usec_delta=kernel,
                linux_runqueue_ms_max_all_requests=float(np.max(rows[:,8])/1e6),
                archive_sha256=digest(folder/'sha256.json'))


def exact(folder):
    _,summary,rows,stages,events=read(folder)
    history=json.loads((folder/'historical.json').read_text())
    result=[]
    # The six target/neighbor ticks are unique in this registered pair of episodes.
    if len({h['tick'] for h in history}) != len(history):
        raise ValueError('Ambiguous historical tick')
    for h in history:
        target=rows[:,3]==h['tick']
        qp=stages[target,summary['stage_order'].index('canonical_qp'),1]
        if not np.all(rows[target,13]==h['solves']) or not np.all(rows[target,14]==h['horizon']):
            raise ValueError('Candidate work differs from archived request')
        result.append(h | dict(replay_service=quantiles_ns(rows[target,6]), qp_exclusive_cpu=quantiles_ns(qp),
                               maximum_runqueue_ms=float(rows[target,8].max()/1e6)))
    return dict(frozen_requests=result, solves=len(rows),archive_sha256=digest(folder/'sha256.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    save_json(args.out,dict(legacy=lifecycle(args.data/'lifecycle'),array=lifecycle(args.data/'array'),
                            exact=exact(args.data/'exact')))


if __name__=='__main__':
    main()
