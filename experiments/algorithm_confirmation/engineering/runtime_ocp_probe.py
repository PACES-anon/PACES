"""Native identity and owned-object census only; no latency claim or selection.

Run every retained complete input before and after static formulation release.
The same original timer and normal GC execute; clocks are kept but are expressly
instrumented, order-confounded engineering observations, never performance data.
"""
import argparse
import gc
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
from experiments.algorithm_confirmation import selection
from experiments.algorithm_latency.engineering import costate_development as development
from experiments.execution_tail import audit
from experiments.first_tick import run as timer
from . import heap_lifetime, runtime_ocp

FIELDS=('J','queue','raw_queue','raw_controls','states','nominal_states','residuals')
OPTIONAL=('initial_controls','initial_refinement_costates','common_rollout_J','solver_nominal_J',
          'planner_time_price','local_QP_J')


def identity(left,right):
    arrays={k:audit.numeric_difference(left.get(k),right.get(k)) for k in FIELDS}
    for k in OPTIONAL:
        if k in left or k in right:arrays[k]=audit.numeric_difference(left.get(k),right.get(k))
    scalar={k:left.get(k)==right.get(k) for k in ('T','status','converged','error','qps','proposal_qps','refinement_qps','refinement_fallback')}
    return {'arrays':arrays,'scalars':scalar,'bitwise':all(scalar.values()) and all(v.get('bitwise') and v.get('finite') for v in arrays.values())}


def files():
    paths=[Path(__file__),Path(heap_lifetime.__file__),Path(runtime_ocp.__file__)]
    return {str(p.relative_to(selection.ROOT)):selection.digest(p) for p in paths}


def worker(task):
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot
    verify_runtime('AVX',require_loaded=False)
    declaration=task['declaration'];mode=task['mode'];out=Path(task['out'])
    control=development.instantiate(declaration['factory'],mode,declaration['config'],Path(task['generated']))
    options=lambda:options_snapshot(control if hasattr(control,'refiners') else SimpleNamespace(refiners={30:control}))
    original_options=options();initial_gc=(gc.isenabled(),gc.get_threshold())
    if not initial_gc[0]:raise ValueError('Normal GC required')
    samples=selection.read(task['samples']);answers=[]
    def requests():
        result=[]
        for sample in samples:
            control.reset()
            control.previous=None if sample['previous_controls'] is None else np.asarray(sample['previous_controls'],dtype=float)
            record=timer.timed_request(control,sample['state'],sample['elapsed_stages'])
            development.check_queue(sample['state'],record,mode)
            result.append(record)
        return result
    before=requests();before_heap=heap_lifetime.controller_census(control)
    metadata=runtime_ocp.compact_controller(control)
    after_heap=heap_lifetime.controller_census(control);after=requests()
    comparisons=[identity(a,b) for a,b in zip(before,after,strict=True)]
    with gzip.open(out/(mode+'.jsonl.gz'),'wt') as stream:
        for sample,a,b,c in zip(samples,before,after,comparisons,strict=True):
            stream.write(json.dumps({'input':sample,'before':a,'after':b,'comparison':c},allow_nan=False)+'\n')
    result={'mode':mode,'pairs':len(comparisons),'bitwise_pairs':sum(c['bitwise'] for c in comparisons),
        'all_outputs_valid':all('error' not in r for r in before+after),
        'fallback_pairs':sum(bool(r.get('refinement_fallback')) for r in before),
        'before_heap':before_heap,'after_heap':after_heap,'metadata':metadata,
        'options_unchanged':original_options==options(),'actual_options':original_options,
        'gc_policy_unchanged':initial_gc==(gc.isenabled(),gc.get_threshold()),
        'runtime':verify_runtime('AVX',require_loaded=True),'affinity':sorted(os.sched_getaffinity(0)),
        'source_hashes':files(),'raw_sha256':selection.digest(out/(mode+'.jsonl.gz')),
        'scope':'Native identity and heap census only; no performance comparison. The complete retained observations are reused, not held out.'}
    selection.write(out/(mode+'.json'),result)


def run(args):
    admitted=selection.verify(args.selection,reconstruct_raw=False)
    runtime=development.runtime_workers.runtime_provenance(args.runtimes)
    if args.out.exists() or args.generated.exists():raise FileExistsError('Use fresh probe trees')
    args.out.mkdir(parents=True);args.generated.mkdir(parents=True)
    samples=[];seen=set()
    with gzip.open(args.audit/'pairs.jsonl.gz','rt') as stream:
        for line in stream:
            sample=json.loads(line)['sample'];key=(sample['case_id'],sample['cycle'])
            if key in seen:continue
            seen.add(key);samples.append({k:sample[k] for k in ('case_id','cycle','state','previous_controls','elapsed_stages','input_sha256')})
    if len(samples)!=144:raise ValueError('Incomplete retained census')
    selection.write(args.out/'inputs.json',samples)
    registration={'selection_sha256':admitted['selection_sha256'],'sources':files(),
        'input_archive_sha256':selection.digest(args.audit/'pairs.jsonl.gz'),
        'inputs_sha256':selection.digest(args.out/'inputs.json'),'runtime':runtime,
        'modes':['full','paces','fixed_refined'],'pairs_per_mode':144,
        'scope':'Identity/census preflight. No numerical-source changes, GC policy changes, selection or performance claims.'}
    selection.write(args.out/'registration.json',registration)
    spec=runtime['specification']['current'];results={}
    for mode in registration['modes']:
        env=os.environ.copy()|spec['env'];env['PYTHONPATH']=str(selection.ROOT)+os.pathsep+env.get('PYTHONPATH','')
        for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):env[key]='1'
        task={'mode':mode,'declaration':admitted['selected_declaration'],'generated':str((args.generated/mode).resolve()),
            'out':str(args.out.resolve()),'samples':str((args.out/'inputs.json').resolve())}
        completed=subprocess.run([spec['python'],'-B','-m','experiments.algorithm_confirmation.engineering.runtime_ocp_probe','worker'],input=json.dumps(task),text=True,
            env=env,cwd=selection.ROOT,capture_output=True)
        (args.out/(mode+'.stdout.log')).write_text(completed.stdout);(args.out/(mode+'.stderr.log')).write_text(completed.stderr)
        if completed.returncode:raise RuntimeError('Native preflight failed: '+mode)
        results[mode]=selection.read(args.out/(mode+'.json'));print(mode,results[mode]['bitwise_pairs'],'/144',flush=True)
    streams={mode:gzip.open(args.out/(mode+'.jsonl.gz'),'rt') for mode in ('full','paces')}
    cross=[identity(json.loads(a)['after'],json.loads(b)['after']) for a,b in zip(streams['full'],streams['paces'],strict=True)]
    for stream in streams.values():stream.close()
    passed=all(r['pairs']==r['bitwise_pairs']==144 and r['all_outputs_valid'] and r['options_unchanged'] and r['gc_policy_unchanged'] for r in results.values()) and all(v['bitwise'] for v in cross) and registration['sources']==files()
    selection.write(args.out/'summary.json',{'passed':passed,'arms':results,'current_full_paces_bitwise':sum(v['bitwise'] for v in cross),
        'registration_sha256':selection.digest(args.out/'registration.json'),'sources_unchanged':registration['sources']==files(),
        'performance_tested':False,'candidate_admitted':False})
    if not passed:raise ValueError('Native preflight rejected')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','worker'])
    for k in ('selection','runtimes','audit','out','generated'):p.add_argument('--'+k,type=Path)
    args=p.parse_args()
    if args.action=='worker':worker(json.load(sys.stdin))
    else:run(args)


if __name__=='__main__':main()
