"""Original-development engineering replay, never a retained-case selection run.

All six registered bound configurations and Full receive exactly the archived
state, complete causal queue and actual shift. Normal GC and complete request
timing are unchanged. Each process runs one arm; numerical hashes pair arms
outside the request timer. This replay cannot select a production configuration.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np

from experiments.execution_tail.controller import Controller, PREVIOUS_CONFIG
from experiments.runtime_tail.run import timed_request, digest

IGNORE={'cycle','release_tick','state','delivery_status','scheduled_install_tick',
        'voluntary_context_switches','involuntary_context_switches'}
DECISIONS=('T','J','local_QP_J','solver_nominal_J','common_rollout_J','queue','raw_queue',
           'raw_controls','nominal_states','states','initial_controls','previous_controls',
           'initial_horizon','status','iterations','residuals','scheme','refinement_fallback',
           'failed_exact_memory_reset','refinement_work_complete','refinement_attempts',
           'failed_refinement_attempt','refinement_qps','error','converged','correction',
           'initial_defect','raw_box_violation','raw_control_nonfinite_count',
           'raw_state_nonfinite_count','raw_violating_motor_samples',
           'material_raw_violating_motor_samples','trajectory_defect','nominal_domain_error',
           'predicted_ground','raw_queue_available','raw_queue_nonfinite_samples')
ARRAYS=('queue','raw_queue','raw_controls','nominal_states','states','initial_controls','residuals')


def semantic(value):
    if isinstance(value,dict):return {k:semantic(v) for k,v in value.items()
                                     if k not in IGNORE and not k.endswith('_ns') and not k.endswith('_time_s') and not k.startswith('gc_')}
    if isinstance(value,list):return [semantic(v) for v in value]
    return value


def signature(value):
    return hashlib.sha256(json.dumps(semantic(value),sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def decision(record):return {key:record[key] for key in DECISIONS if key in record}


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--generated',type=Path,required=True)
    p.add_argument('--engine',choices=('reference','prepared','specialized'),required=True)
    p.add_argument('--stop',action='store_true');p.add_argument('--mode',choices=('full','paces'),default='paces')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    observations=[];starts=set();inputs=[]
    for shard in sorted(a.archive.glob('episodes-*.jsonl.gz')):
        for line in gzip.open(shard,'rt'):
            episode=json.loads(line)
            if episode['phase']!='primary':continue
            assert episode['cohort']=='development' and episode['mode']=='paces'
            starts.add(episode['start_id'])
            for record in episode['plans']:
                observations.append((episode['case_id'],record))
                inputs.append({key:record[key] for key in ('state','previous_controls','elapsed_stages')})
    assert len(starts)==8 and len(observations)==320
    config=PREVIOUS_CONFIG|{'bound_engine':a.engine,'stop_on_exclusion':a.stop}
    active=Controller(a.mode,config,a.generated)
    summary={'scope':'engineering only; eight original development starts, two conditions; no retained cases',
             'engine':a.engine,'stop_on_exclusion':a.stop,'mode':a.mode,'starts':sorted(starts),
             'source_archive':str(a.archive),'source_manifest_sha256':digest(a.archive/'manifest.json'),
             'inputs_sha256':signature(inputs),'cpu_affinity':sorted(os.sched_getaffinity(0)),
             'python':platform.python_version(),'gc_scheduling':'normal unchanged',
             'source_hashes':{str(f):digest(f) for f in sorted(Path('experiments/execution_tail').glob('*.py'))},
             'bounds_metadata':None if active.bounder is None else active.bounder.metadata,
             'comparisons':0,'decision_matches':0,'complete_semantic_matches':0,'array_byte_matches':0,
             'failures':[],'orders':{}}
    with gzip.open(a.out/'observations.jsonl.gz','wt') as stream:
        for order,sequence in (('primary',observations),('reverse',list(reversed(observations)))):
            rows=[]
            for index,(case,record) in enumerate(sequence):
                active.reset();active.previous=None if record['previous_controls'] is None else np.array(record['previous_controls'],dtype=float)
                result=timed_request(active,record['state'],record['elapsed_stages'])
                same=signature(decision(record))==signature(decision(result))
                array_same=all(np.asarray(record.get(key),dtype=np.float64).tobytes()==np.asarray(result.get(key),dtype=np.float64).tobytes() for key in ARRAYS)
                semantic_same=signature(record)==signature(result)
                summary['comparisons']+=1;summary['decision_matches']+=int(same)
                summary['complete_semantic_matches']+=int(semantic_same);summary['array_byte_matches']+=int(array_same)
                if not same or not array_same or ('error' in result):
                    summary['failures'].append({'order':order,'case':case,'cycle':record['cycle'],'error':result.get('error'),
                                                'different_fields':[key for key in DECISIONS if signature(record.get(key))!=signature(result.get(key))]})
                traces=result.get('search_trace',[])
                row={'order':order,'index':index,'case':case,'cycle':record['cycle'],
                     'source_decision_sha256':signature(decision(record)),'decision_sha256':signature(decision(result)),
                     'source_semantic_sha256':signature(record),'semantic_sha256':signature(result),
                     'decision_match':same,'array_byte_match':array_same,'complete_semantic_match':semantic_same,
                     'T':result.get('T'),'J':result.get('J'),'qps':result.get('qps'),
                     'proposal_qps':result.get('proposal_qps'),'refinement_qps':result.get('refinement_qps'),
                     'candidate_orders':[t['order'] for t in traces],
                     'riccati_solves':sum(v.get('riccati_solves',0) for t in traces for v in t['bound_evaluations']),
                     'riccati_stages':sum(v.get('riccati_stages',0) for t in traces for v in t['bound_evaluations'])}
                row.update({k:v for k,v in result.items() if k.endswith('_ns') or k.startswith('gc_')})
                stream.write(json.dumps(row,allow_nan=False)+'\n');rows.append(row)
            walls=np.array([r['wall_ns'] for r in rows])/1e6
            certificates=np.array([r.get('certificate_ns',0) for r in rows])/1e6
            initial=[r for r in rows if r['cycle']==0]
            summary['orders'][order]={'requests':len(rows),'p50_ms':float(np.median(walls)),
                'p95_ms':float(np.percentile(walls,95)),'p99_ms':float(np.percentile(walls,99)),'max_ms':float(max(walls)),
                'certificate_p95_ms':float(np.percentile(certificates,95)),
                'requests_above_5_ms':int(sum(walls>5.)),'initial_requests':len(initial),
                'initial_requests_above_5_ms':sum(r['wall_ns']>5e6 for r in initial),
                'proposal_qps':sum(r['proposal_qps'] for r in rows),'refinement_qps':sum(r['refinement_qps'] for r in rows),
                'riccati_solves':sum(r['riccati_solves'] for r in rows),'riccati_stages':sum(r['riccati_stages'] for r in rows),
                'gc_requests':sum(r['gc_collection_ns']>0 for r in rows),'gc_total_ms':sum(r['gc_collection_ns'] for r in rows)/1e6}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({key:summary[key] for key in ('engine','stop_on_exclusion','mode','comparisons','decision_matches','array_byte_matches','complete_semantic_matches','orders','failures')},indent=2))
    if summary['failures']:raise SystemExit('Canonical output regression')
    if a.mode=='paces' and not a.stop and summary['complete_semantic_matches']!=summary['comparisons']:
        raise SystemExit('Non-stopped implementation changed semantic output')

if __name__=='__main__':main()
