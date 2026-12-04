"""Retained 144-observation six-pass audit of the explicitly sealed controller.

Three uninstrumented timing routes use the original balanced schedule. Separate
post-timing Full/PACES workers capture selected QP pi, including skipped cold
seeds. Old/current outputs are diagnostic; current Full/PACES and current source
replay must preserve every decision and complete numerical vector.
"""
import argparse
from copy import deepcopy
import gc
import gzip
import json
import os
from pathlib import Path
import platform
import shutil
import time
import traceback
import numpy as np

from . import selection,run as campaign
from experiments.execution_tail import audit as base
from experiments.execution_tail.order_confirmation import run as balanced
from experiments.dispatch_latency import audit_policy as original_policy
from experiments.algorithm_latency.engineering import costate_development as development
from experiments.algorithm_latency.engineering import costate_mechanism as mechanism
from experiments.algorithm_latency.engineering.causal_timing import runtime_identity
from experiments.first_tick.run import timing_valid

ROOT,HERE=selection.ROOT,Path(__file__).resolve().parent
read,write,digest=selection.read,selection.write,selection.digest
MODES=balanced.MODES
PASSES=ORDERS=balanced.PASSES
CYCLES=base.CYCLES
RULE=dict(balanced.RULE)|{'role':'Selected-algorithm retained same-input audit; all performance outcomes remain confirmation, never selection',
    'validation':'After all timed workers close, 144 Full and 144 PACES observer requests capture owned selected QP pi. These clocks never enter timing statistics.'}


def sources(admitted):
    return campaign.source_map(admitted)|{str((HERE/name).relative_to(ROOT)):digest(HERE/name)
                                         for name in ('audit.py','audit_protocol.md')}


def collect(data,selection_path,*,reconstruct_raw=False):
    data=Path(data)
    if data.name!='immediate':raise ValueError('Use the new retained immediate cohort')
    registered=campaign.check_registration(data.parent,selection_path,reconstruct_raw=reconstruct_raw)
    admitted=selection.verify(selection_path,reconstruct_raw=False)
    manifest=read(data/'manifest.json');replay=read(data/'verification.json')
    if campaign.check_episode_census(data,registered,'immediate')!=192 or not manifest['run_completed']:
        raise ValueError('The complete 192-episode retained immediate cohort is required')
    if manifest.get('error') is not None or manifest.get('close_errors'):
        raise ValueError('Immediate execution did not complete cleanly')
    if not replay.get('verified') or not replay.get('complete') or replay['manifest_sha256']!=digest(data/'manifest.json'):
        raise ValueError('Immediate cohort needs its matching complete physical replay')
    setup,closed=read(data/'setup.json'),read(data/'close_metadata.json')
    if not all(campaign.native_worker_checks(setup,closed,registered).values()):
        raise ValueError('Source physical workers changed native options or environment')
    wanted=[t['case_id'] for t in registered['schedules']['immediate'] if t['mode']=='paces']
    samples,missing=base.select_samples(development.frozen.archive_rows(data),wanted)
    registry=balanced.fixture_registry(samples,missing)
    files={'manifest.json':digest(data/'manifest.json'),'verification.json':digest(data/'verification.json'),
           'setup.json':digest(data/'setup.json'),'close_metadata.json':digest(data/'close_metadata.json')}
    files.update({a['file']:digest(data/a['file']) for a in manifest['archives']})
    provenance={'source_manifest_sha256':digest(data/'manifest.json'),'source_replay_sha256':digest(data/'verification.json'),
        'campaign_registration_sha256':digest(data.parent/'registration.json'),'source_files':files,
        'selection_sha256':admitted['selection_sha256'],'candidate_id':admitted['selected_candidate_id'],
        'declaration':admitted['selected_declaration'],'config':admitted['selected_declaration']['config'],
        'sources':sources(admitted),'runtime':registered['runtime'],'affinity':registered['affinity'],
        'inputs_sha256':registered['inputs_sha256'],'sampling_rule':base.RULE|{'old_backend_regression':'Full old/current vectors are diagnostic; algorithm changes may alter the selected horizon, initializer and controller output.'},'timing_rule':RULE,
        'samples':len(samples),'missing':missing,'samples_sha256':base.value_hash(samples),
        'fixture_registry':registry,'fixture_registry_sha256':base.value_hash(registry),
        'expected_observations':144,'expected_pairs':864,'expected_timed_requests':2592,
        'expected_validation_requests':288}
    return samples,provenance


def record(reply):
    value=deepcopy(mechanism.record(reply))
    value['worker_roundtrip_ns']=reply.get('roundtrip_ns')
    return value


def initialization(left,right,source,config):
    comparison=mechanism.complete_comparison(left,right)
    try:
        seeds={name:development.seed_contract(config,source,value)
               for name,value in (('left',left),('right',right))}
        shape=all(np.shape(value.get('initial_controls'))==(60,4) and np.shape(value.get('residuals'))==(4,)
                  for value in (left,right))
        valid=bool(comparison['bitwise'] and shape and all(v['passed'] for v in seeds.values())
                   and seeds['left']['seed_expected']==seeds['right']['seed_expected'])
        return {'bitwise':valid,'seed_contract':seeds,'shapes_complete':shape,
                'additional_arrays':comparison.get('additional_arrays',{}),'complete_output':comparison['complete']}
    except Exception as exc:return {'bitwise':False,'error':str(exc)}


def diagnostics(row,config):
    values=original_policy.diagnostics(row)
    source=row['sample']['source_plan']
    values['current_initialization_identity']={
        'full_paces':initialization(row['full'],row['paces'],source,config),
        'source_replay':initialization(source,row['paces'],source,config)}
    traces=row['paces'].get('search_trace',[])
    values['original_exact_guards']=all(p['guard']==1e-7*max(1.,abs(p['upper']))
        for trace in traces for p in trace.get('excluded',{}).values())
    values['source_witness_trace_identity']=bool(traces) and base.output_hash({'trace':traces})==base.output_hash({'trace':source.get('search_trace',[])})
    return values


def compact(row):
    value=base.summary_row(row)
    for mode in MODES:value[mode]['worker_roundtrip_ns']=row[mode].get('worker_roundtrip_ns')
    return value


def worker_checks(setup,closed,provenance):
    labels=['timed/'+mode for mode in MODES]+['validation/'+mode for mode in ('full','paces')]
    checks=development.frozen.verify_workers(setup,closed,labels,provenance['runtime'],provenance['affinity'])
    from experiments.shared_face.controller import SHARED_FACE_CONFIG
    options=setup.get('timed/previous_paces',{}).get('actual_options')
    dependency=provenance['runtime']['dependencies']['current']
    runtime={'target':'AVX','manifest_sha256':dependency['runtime_sha256'],
             'library_hashes':dependency['runtime']['library_hashes']}
    for label in labels:
        a,b=setup.get(label,{}),closed.get(label,{})
        mode=label.split('/')[1];config=SHARED_FACE_CONFIG if mode=='previous_paces' else provenance['config']
        checks[label]=bool(checks.get(label) and options and a.get('actual_options')==b.get('actual_options')==options
            and a.get('config')==config and a.get('declared_mode')==mode
            and a.get('declared_factory')==provenance['declaration']['factory']
            and a.get('audit_observer_installed')==label.startswith('validation/')
            and runtime_identity(a.get('worker_runtime_attestation',{}))==runtime==runtime_identity(b.get('runtime_attestation',{})))
    return checks


def indexed_samples(samples,registry):
    """Keep complete registered slots, including gaps caused by physical exits."""
    indices={tuple(key):index for index,key in enumerate(registry)}
    if len(indices)!=len(registry):raise ValueError('Duplicate registered validation slot')
    result={}
    for sample in samples:
        key=(sample['case_id'],sample['cycle'])
        if key not in indices or indices[key] in result:raise ValueError('Unexpected or duplicate validation source')
        result[indices[key]]=sample
    return result


def validation_checks(rows,timed_hashes,samples,config,registry):
    details=[];seen=set();available=indexed_samples(samples,registry)
    for row in rows:
        index=row['fixture_index']
        if index not in available or index in seen:raise ValueError('Duplicate or unexpected validation fixture')
        seen.add(index);sample=available[index]
        if row['input_sha256']!=sample['input_sha256']:raise ValueError('Validation causal input changed')
        outputs={mode:record(row[mode]) for mode in ('full','paces')}
        pi={mode:row[mode].get('result',{}).get('selected_qp_costates') for mode in outputs}
        checks={};seeds={}
        for mode,plan in outputs.items():
            try:
                values=np.asarray(pi[mode],float)
                checks[mode+'_pi_finite_complete']=values.shape==(plan.get('T'),12) and np.isfinite(values).all()
                seeds[mode]=development.seed_contract(config,sample,plan,pi[mode],require_owned_qp=True)
                checks[mode+'_declared_seed']=seeds[mode]['passed']
                accepted=original_policy.acceptance(plan)
                checks[mode+'_original_native_quality']=accepted['contract_passed'] and accepted['native_kkt_converged']
                original_policy.verify_nonlinear_queue(sample['state'],plan)
                checks[mode+'_independent_queue_replay']='error' not in plan
                hashes=timed_hashes.get((index,mode),{})
                checks[mode+'_all_timed_outputs_identical']=set(hashes)==set(PASSES) and set(hashes.values())=={base.output_hash(plan)}
            except Exception as exc:checks[mode+'_validation_exception']=False;seeds[mode]={'error':str(exc)}
        difference=base.numeric_difference(pi['full'],pi['paces'])
        checks['selected_qp_pi_bitwise']=difference['bitwise'] and difference['finite']
        comparison=mechanism.complete_comparison(outputs['full'],outputs['paces'],full_reference=True)
        checks['complete_full_paces_bitwise']=comparison['bitwise']
        details.append({'fixture_index':index,'checks':{k:bool(v) for k,v in checks.items()},
            'passed':all(checks.values()),'selected_qp_pi':difference,'seed_contract':seeds,'comparison':comparison})
    return {'verified':len(samples)==144 and seen==set(range(144)) and all(r['passed'] for r in details),
            'fixtures':len(seen),'requests':2*len(seen),'details':details,
            'scope':'Separate unmeasured native requests; owned selected QP pi on both routes, including skipped cold seeds. Full proof/outputs and every timed non-timing output hash must agree.'}


def summarize(rows,provenance,pi_summary,environment):
    result=balanced.summarize(rows,provenance)
    result=original_policy.summarize(result,rows,provenance['config'])
    gates={k:v for k,v in result['verification_gates'].items() if k not in
        ('old_new_identity_when_required','old_new_horizon_preserved','no_kkt_convergence_regression')}
    extra={key:sum(r['current_initialization_identity'][key]['bitwise'] for r in rows)
           for key in ('full_paces','source_replay')}
    gates.update({'current_'+key+'_initialization_and_residuals':len(rows)==864 and value==864 for key,value in extra.items()})
    gates.update(environment)
    gates.update({'validation_owned_qp_pi_complete':pi_summary['verified'],
        'all_current_native_kkt_converged':all(r['acceptance'][mode]['native_kkt_converged'] for r in rows for mode in ('full','paces')),
        'every_original_exact_guard':all(r['original_exact_guards'] for r in rows),
        'source_witness_evaluation_trace_identity':all(r['source_witness_trace_identity'] for r in rows)})
    view=[row|{'full':row['previous_paces']} for row in rows]
    _,old_new=balanced.timing_summaries(view)
    renamed=[]
    for item in old_new['per_pass']:
        names={'full_p95_ms':'previous_paces_p95_ms','paces_minus_full_p95_ms':'paces_minus_previous_p95_ms'}
        value={names.get(k,k):v for k,v in item.items()};value['p95_regresses']=value['paces_minus_previous_p95_ms']>1e-6
        renamed.append(value)
    result.update(verified=bool(all(gates.values())),verification_gates=gates,
        role=RULE['role'],scope='Retained same-input timing; independent of physical budgets and engineering selection',
        comparison_policy=original_policy.policy(provenance['config'])|{'name':'selected_causal_costate_same_runtime',
            'old_new_bitwise_required':False,'old_new_horizon_equal_required':False,
            'scope':'Only current Full/PACES and current source replay must be identical. Every old/current numerical and convergence difference is diagnostic and retained.'},
        current_initialization_bitwise_matches=extra,validation_pi_summary={k:v for k,v in pi_summary.items() if k!='details'},
        current_implementation_identity_verified=all(gates[k] for k in ('new_full_paces_bitwise','new_source_replay_bitwise',
            'every_arm_cross_pass_identity','current_full_paces_initialization_and_residuals','current_source_replay_initialization_and_residuals')),
        previous_current_bitwise_identity_verified=result['old_backend_regression_bitwise_matches']==len(rows),
        legacy_three_way_implementation_identity_verified=result['strict_implementation_identity_verified'],
        strict_implementation_identity_verified=all(gates[k] for k in ('new_full_paces_bitwise','new_source_replay_bitwise',
            'every_arm_cross_pass_identity','current_full_paces_initialization_and_residuals','current_source_replay_initialization_and_residuals')),
        previous_paces_repeat_sensitivity=old_new|{'per_pass':renamed,'comparator':'Actual frozen shared-face PACES on the same AVX runtime','regression_tie_ms':1e-6},
        previous_paces_regressed_passes=[r['pass'] for r in renamed if r['component']=='wall_ns' and r['p95_regresses']],
        first_tick_by_order=[{'order':g['order'],'mode':g['mode'],'requests':g['first_requests'],
            'requests_above_5_ms':g['first_requests_above_5_ms'],'wall_ms':g['first_wall_ms']} for g in result['timing_by_order']],
        old_new_identity_scope='Diagnostic only; no old/current equality, unchanged-horizon or convergence-identity gate',
        raw_failures_scope='All invalid/current discrepancies and all old/current differences retained; a failed performance confirmation never changes the selection')
    return result


def verify(data,out,selection_path):
    """Rebuild raw comparisons/statistics without any solver or new measurement."""
    from experiments.cpu_latency.engineering.report import write_compressed
    out=Path(out);samples,provenance=collect(data,selection_path)
    reg,done=read(out/'registration.json'),read(out/'completion.json')
    if reg['provenance']!=provenance or done['registration_sha256']!=digest(out/'registration.json'):
        raise ValueError('Audit registration/source/selection changed')
    tasks=balanced.ordered_samples(samples,provenance['fixture_registry'])
    expected_schedule=[[phase,index,list(balanced.solver_order(index,p))] for phase,p,index,_ in tasks]
    if reg['schedule']!=expected_schedule:raise ValueError('Registered retained timing schedule changed')
    required={'pairs.jsonl.gz','validation_pi.jsonl.gz','metadata.json','closed.json','worker_logs.json'}
    if not required.issubset(done['files']):raise ValueError('Incomplete audit evidence binding')
    for name,expected in done['files'].items():
        if digest(selection.child(out,name))!=expected:raise ValueError('Completed audit evidence changed: '+name)
    for name,expected in read(out/'worker_logs.json')['files'].items():
        if done['files'].get(name)!=expected:raise ValueError('Worker log not bound to completion')
    checks=worker_checks(read(out/'metadata.json'),read(out/'closed.json'),provenance)
    rows=[];timed_hashes={};validation_errors=[]
    with gzip.open(out/'pairs.jsonl.gz','rt') as stream:
        for number,line in enumerate(stream):
            if number>=len(tasks):raise ValueError('Extra retained timing row')
            row=json.loads(line);phase,p,index,sample=tasks[number]
            if row['sample']!=sample or row['timing_order']!=phase or row['fixture_index']!=index:
                raise ValueError('Complete observation/warm history or order changed')
            if row['solver_execution_order']!=list(balanced.solver_order(index,p)):
                raise ValueError('Recorded solver permutation changed')
            for key,left,right,isfull in (('comparison',row['full'],row['paces'],True),
                ('source_replay',sample['source_plan'],row['paces'],False),
                ('old_backend_regression',row['previous_paces'],row['paces'],False)):
                if row[key]!=base.compare(left,right,full_reference=isfull):raise ValueError('Saved numerical comparison changed')
            for key,value in diagnostics(row,provenance['config']).items():
                if row.get(key)!=value:raise ValueError('Saved initialization/quality/witness evidence changed')
            for mode in MODES:
                plan=row[mode]
                try:
                    original_policy.verify_nonlinear_queue(sample['state'],plan)
                    if not timing_valid(plan):raise ValueError('Incomplete timing telemetry')
                    if plan['wall_minus_thread_cpu_ns']!=plan['wall_ns']-plan['thread_cpu_ns']:
                        raise ValueError('Thread CPU residual changed')
                    if base.value_hash({k:plan.get(k) for k in ('previous_controls','elapsed_stages')})!=base.value_hash(
                        {k:sample[k] for k in ('previous_controls','elapsed_stages')}):
                        raise ValueError('Restored complete warm history differs')
                except Exception as exc:validation_errors.append({'fixture':index,'pass':phase,'mode':mode,'error':str(exc)})
                group=timed_hashes.setdefault((index,mode),{})
                if phase in group:raise ValueError('Duplicate timed input/pass')
                group[phase]=base.output_hash(plan)
            rows.append(compact(row))
    with gzip.open(out/'validation_pi.jsonl.gz','rt') as stream:validation=[json.loads(line) for line in stream]
    pi_summary=validation_checks(validation,timed_hashes,samples,provenance['config'],provenance['fixture_registry'])
    write_compressed(out/'validation_diagnostics.json.gz',pi_summary['details'])
    environment={'registered_complete_execution':done['run_completed'] and done.get('error') is None and not done.get('close_errors'),
        'all_worker_native_options_runtime_gc':len(checks)==5 and all(checks.values()),
        'sources_inputs_runtime_unchanged':done['sources_unchanged'] and done['runtime_inputs_unchanged'],
        'complete_nonlinear_queue_and_timing_validation':not validation_errors,
        'retained_census_complete':len(samples)==144 and len(rows)==len(tasks)==864 and not provenance['missing']}
    try:result=summarize(rows,provenance,pi_summary,environment)
    except Exception as exc:
        result={'verified':False,'verification_gates':environment|{'complete_summary_reconstruction':False},
            'pairs':len(rows),'timed_requests':3*len(rows),'expected_pairs':864,
            'validation_pi_summary':{k:v for k,v in pi_summary.items() if k!='details'},
            'error':str(exc),'traceback':traceback.format_exc(),'scope':'Incomplete/failed audit retained; no performance or publication admission'}
    result.update(registration_sha256=digest(out/'registration.json'),archive_sha256=digest(out/'pairs.jsonl.gz'),
        selection_sha256=provenance['selection_sha256'],candidate_id=provenance['candidate_id'],
        worker_checks=checks,validation_errors=validation_errors,summary_source_sha256=digest(__file__),
        source_manifest_sha256=provenance['source_manifest_sha256'],selection_changed=False,
        validation_diagnostics_sha256=digest(out/'validation_diagnostics.json.gz'))
    write(out/'summary.json',result)
    return result


def audit(data,out,generated,selection_path,runtimes,hop):
    out,generated=Path(out),Path(generated)
    if out.exists() or generated.exists():raise FileExistsError('Use fresh retained audit output/generated trees')
    if platform.system()!='Linux' or len(os.sched_getaffinity(0))!=1 or not gc.isenabled():
        raise ValueError('Require one pinned Linux CPU and normal GC')
    samples,provenance=collect(data,selection_path,reconstruct_raw=True)
    runtime=development.runtime_workers.runtime_provenance(runtimes)
    if runtime!=provenance['runtime'] or sorted(os.sched_getaffinity(0))!=provenance['affinity']:
        raise ValueError('Audit CPU/runtime differs from the source physical campaign')
    tasks=balanced.ordered_samples(samples,provenance['fixture_registry'])
    out.mkdir(parents=True);generated.mkdir(parents=True)
    registration={'schema':1,'role':RULE['role'],'provenance':provenance,
        'schedule':[[phase,index,list(balanced.solver_order(index,p))] for phase,p,index,_ in tasks],
        'created_unix_ns':time.time_ns(),'selection_changed':False}
    write(out/'registration.json',registration)
    active={};metadata={};closed={};close_errors={};error=None;completed=False
    for name in ('pairs.jsonl.gz','validation_pi.jsonl.gz'):
        with gzip.open(out/name,'wt'):pass
    write(out/'metadata.json',metadata);write(out/'closed.json',closed)
    spec=runtime['specification']['current'];declaration=provenance['declaration']
    def open_worker(label,mode,observe=False):
        client=development.Worker(spec,generated/label,declaration['factory'],declaration['config'],mode,Path(hop),observe)
        active[label]=client;metadata[label]=client.metadata;write(out/'metadata.json',metadata)
        return client
    def close_worker(label):
        closed[label]=active[label].close();del active[label];write(out/'closed.json',closed)
    try:
        for mode in MODES:open_worker('timed/'+mode,mode)
        with gzip.open(out/'pairs.jsonl.gz','wt',compresslevel=6) as stream:
            for number,(phase,p,index,sample) in enumerate(tasks):
                order=balanced.solver_order(index,p)
                outputs={mode:record(active['timed/'+mode].request(sample)) for mode in order}
                row={'timing_order':phase,'fixture_index':index,'solver_execution_order':list(order),'sample':sample,**outputs,
                    'comparison':base.compare(outputs['full'],outputs['paces'],full_reference=True),
                    'source_replay':base.compare(sample['source_plan'],outputs['paces']),
                    'old_backend_regression':base.compare(outputs['previous_paces'],outputs['paces'])}
                row.update(diagnostics(row,provenance['config']))
                stream.write(base.canonical(row)+'\n');stream.flush()
                if (number+1)%24==0:print(f'retained same input: {number+1}/{len(tasks)} pairs',flush=True)
        for mode in MODES:close_worker('timed/'+mode)
        for mode in ('full','paces'):open_worker('validation/'+mode,mode,True)
        with gzip.open(out/'validation_pi.jsonl.gz','wt',compresslevel=6) as stream:
            for i,sample in indexed_samples(samples,provenance['fixture_registry']).items():
                replies={mode:active['validation/'+mode].request(sample) for mode in ('full','paces')}
                stream.write(base.canonical({'fixture_index':i,'input_sha256':sample['input_sha256'],**replies})+'\n');stream.flush()
        for mode in ('full','paces'):close_worker('validation/'+mode)
        completed=True
    except Exception as exc:
        error={'error':str(exc),'traceback':traceback.format_exc()};write(out/'execution_failure.json',error)
    finally:
        for label,client in list(active.items()):
            try:closed[label]=client.close()
            except Exception as exc:close_errors[label]={'error':str(exc),'traceback':traceback.format_exc()}
        write(out/'metadata.json',metadata);write(out/'closed.json',closed)
        source_same=all((ROOT/n).is_file() and digest(ROOT/n)==h for n,h in provenance['sources'].items())
        try:
            _,after=collect(data,selection_path)
            unchanged=after==provenance and development.runtime_workers.runtime_provenance(runtimes)==runtime
        except Exception:unchanged=False
        logs={}
        for path in generated.rglob('*.log'):
            target=out/'worker_logs'/path.relative_to(generated);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target);logs[str(target.relative_to(out))]=digest(target)
        write(out/'worker_logs.json',{'files':logs})
        files={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file() and p.name!='registration.json'}
        write(out/'completion.json',{'registration_sha256':digest(out/'registration.json'),'files':files,
            'run_completed':completed,'error':error,'close_errors':close_errors,
            'sources_unchanged':source_same,'runtime_inputs_unchanged':unchanged})
    return verify(data,out,selection_path)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('audit','verify'))
    for key in ('selection','data','out','generated','runtimes','hop'):parser.add_argument('--'+key,type=Path)
    args=parser.parse_args()
    if any(getattr(args,key) is None for key in ('selection','data','out')):parser.error('Supply --selection --data --out')
    if args.action=='audit':
        if any(getattr(args,key) is None for key in ('generated','runtimes','hop')):parser.error('audit requires --generated --runtimes --hop')
        result=audit(args.data,args.out,args.generated,args.selection,args.runtimes,args.hop)
    else:result=verify(args.data,args.out,args.selection)
    print(json.dumps({'verified':result['verified'],'pairs':result['pairs'],'verification_gates':result['verification_gates']},indent=2))
    return 0 if result['verified'] else 2


if __name__=='__main__':raise SystemExit(main())
