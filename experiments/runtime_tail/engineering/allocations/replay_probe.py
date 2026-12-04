"""Engineering-only replay of all observations from the original eight starts.

No plant inputs, tolerances or arithmetic change. No GC scheduling changes.
Each arm runs in a fresh process. Numerical arrays and all work decisions are
compared exactly against the frozen preceding development archive.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np
from experiments.runtime_tail import controller,run
from experiments.tail_latency.controller import Controller as FrozenController

IGNORED = {"cycle","release_tick","state","delivery_status","scheduled_install_tick",
           "voluntary_context_switches","involuntary_context_switches"}


def semantic(value):
    if isinstance(value,dict):
        return {key:semantic(item) for key,item in value.items()
                if key not in IGNORED and not key.endswith('_ns') and not key.endswith('_time_s')
                and not key.startswith('gc_')}
    if isinstance(value,list):return [semantic(item) for item in value]
    return value


def signature(record):
    return hashlib.sha256(json.dumps(semantic(record),sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def difference(left,right,path=''):
    if type(left)!=type(right):return path+' type'
    if isinstance(left,dict):
        if left.keys()!=right.keys():return path+' keys '+str(set(left)^set(right))
        for key in left:
            out=difference(left[key],right[key],path+'/'+key)
            if out:return out
    elif isinstance(left,list):
        if len(left)!=len(right):return path+' length'
        for i,(a,b) in enumerate(zip(left,right)):
            out=difference(a,b,path+'/'+str(i))
            if out:return out
    elif left!=right:return path+' '+repr(left)+' != '+repr(right)
    return ''


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--generated',type=Path,required=True);p.add_argument('--arm',choices=['frozen','legacy_legacy','legacy_arrays','address_legacy','address_arrays'],required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    observations=[];starts=set();inputs=[];config=None
    for shard in sorted(a.archive.glob('episodes-*.jsonl.gz')):
        for line in gzip.open(shard,'rt'):
            e=json.loads(line)
            if e['phase']!='primary':continue
            assert e['cohort']=='development' and e['mode']=='paces'
            starts.add(e['start_id']);config=e['config']
            for record in e['plans']:
                observations.append((e['case_id'],record));inputs.append({key:record[key] for key in ('state','previous_controls','elapsed_stages')})
    assert len(starts)==8 and len(observations)==320
    if a.arm=='frozen':active=FrozenController('paces',config,a.generated)
    else:
        pointer,output=a.arm.split('_')
        active=controller.Controller('paces',config|{'pointer_mode':pointer,'output_mode':output},a.generated)
    summary={'scope':'engineering only; original eight development starts; not retained-case evidence',
             'arm':a.arm,'starts':sorted(starts),'source_archive':str(a.archive),
             'source_manifest_sha256':run.digest(a.archive/'manifest.json'),
             'inputs_sha256':hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest(),
             'cpu_affinity':sorted(os.sched_getaffinity(0)),'python':platform.python_version(),
             'source_hashes':{str(path):run.digest(path) for path in sorted(Path('experiments/runtime_tail').glob('*.py'))},
             'comparisons':0,'exact_matches':0,'failed':[],'gc_scheduling':'normal unchanged; callback observation only','orders':{}}
    with gzip.open(a.out/'observations.jsonl.gz','wt') as out:
        for order,sequence in (('primary',observations),('reverse',list(reversed(observations)))):
            metrics=[]
            for index,(case,record) in enumerate(sequence):
                active.reset();active.previous=None if record['previous_controls'] is None else np.array(record['previous_controls'],dtype=float)
                result=run.timed_request(active,record['state'],record['elapsed_stages'])
                equal=signature(record)==signature(result)
                summary['comparisons']+=1;summary['exact_matches']+=int(equal)
                if not equal:
                    summary['failed'].append({'order':order,'case':case,'cycle':record['cycle'],
                                              'difference':difference(semantic(record),semantic(result))})
                row={'order':order,'index':index,'case':case,'cycle':record['cycle'],'match':equal,
                     'archived_semantic_sha256':signature(record),'fresh_semantic_sha256':signature(result),
                     'T':result.get('T'),'J':result.get('J'),'qps':result.get('qps'),
                     'proposal_qps':result.get('proposal_qps'),'refinement_qps':result.get('refinement_qps'),
                     'refinement_fallback':result.get('refinement_fallback')}
                row.update({key:value for key,value in result.items() if key.endswith('_ns') or key.startswith('gc_')})
                out.write(json.dumps(row,allow_nan=False)+'\n');metrics.append(row)
            walls=np.array([r['wall_ns'] for r in metrics])/1e6
            summary['orders'][order]={'requests':len(metrics),'p50_ms':float(np.median(walls)),
                                      'p95_ms':float(np.percentile(walls,95)),'max_ms':float(max(walls)),
                                      'gc_requests':sum(r['gc_collection_ns']>0 for r in metrics),
                                      'gc_collections':np.sum([r['gc_collections'] for r in metrics],axis=0).tolist(),
                                      'gc_collected_objects':np.sum([r['gc_collected_objects'] for r in metrics],axis=0).tolist(),
                                      'gc_total_ms':sum(r['gc_collection_ns'] for r in metrics)/1e6}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({key:summary[key] for key in ('arm','comparisons','exact_matches','orders','failed')},indent=2))
    if summary['failed']:raise SystemExit('Semantic differences detected')

if __name__=='__main__':main()
