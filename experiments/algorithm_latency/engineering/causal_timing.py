"""Six-pass original-development timing with independent post-timing Full audits.

An explicit registry supplies candidates. No candidate, winner, affinity change,
or remote execution is inferred. The historical arm is the actual frozen
shared-face controller. Timed workers have no observer; only validation Full
workers capture selected canonical QP costates after all timed workers close.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import gc
import gzip
import math
import os
from pathlib import Path
import platform
import shutil
import time
import traceback

from . import costate_development as development
from . import costate_mechanism as mechanism
from . import probe

ROOT=probe.ROOT
HERE=Path(__file__).resolve().parent
BASELINE=development.PREVIOUS
COUNT=96
PASSES=6
read,write,digest,value_hash=probe.read,probe.write,probe.digest,probe.value_hash


def schedule(names,count=COUNT):
    names=tuple(names)
    if len(names)<2 or len(set(names))!=len(names) or BASELINE not in names:
        raise ValueError('Distinct declared candidates and actual historical PACES required')
    rows=[]
    for p in range(PASSES):
        for i in (range(count) if p%2==0 else reversed(range(count))):
            shift=(i+p//2)%len(names);order=names[shift:]+names[:shift]
            if p%2:order=order[::-1]
            rows.append({'pass':p+1,'fixture':i,'candidates':list(order)})
    return rows


def sources(items):
    return development.sources(items)|{str((HERE/name).relative_to(ROOT)):digest(HERE/name)
        for name in ('causal_timing.py','causal_timing_protocol.md')}


def fixture_checks(samples,registration):
    """Census and complete-value binding, independently of an external summary."""
    starts={s['start_id'] for s in read(ROOT/'experiments/shared_face/inputs.json')['starts'] if s['cohort']=='development'}
    expected={(s,c,k) for s in starts for c in ('nominal','gust') for k in probe.CYCLES}
    identities=[(s['start_id'],s['condition'],s['cycle']) for s in samples]
    if len(starts)!=8 or len(samples)!=COUNT or len(set(identities))!=COUNT or set(identities)!=expected:
        raise ValueError('Exactly the original 8 starts × 2 conditions × 6 cycles required')
    if len(registration['fixtures'])!=COUNT or any(s['cohort']!='development' for s in samples):
        raise ValueError('Missing or non-development fixture evidence')
    for i,s in enumerate(samples):
        entry=registration['fixtures'][i]
        if entry['fixture']!=i or entry['complete_sample_sha256']!=value_hash(s):
            raise ValueError('Complete fixture or registered order changed')
        restored=value_hash({k:s['source_plan'][k] for k in ('state','previous_controls','elapsed_stages')})
        if restored!=s['restored_input_sha256'] or restored!=entry['input_sha256']:
            raise ValueError('Complete causal input changed')
    return True


def runtime_identity(value):
    return {k:value.get(k) for k in ('target','manifest_sha256','library_hashes')}


def worker_checks(setup,closed,labels,registration):
    checks=development.frozen.verify_workers(setup,closed,labels,registration['runtime'],registration['affinity'])
    reference=setup.get('timed/'+BASELINE,{})
    options=reference.get('actual_options')
    expected=registration['runtime']['dependencies']['current']
    expected_runtime={'target':'AVX','manifest_sha256':expected['runtime_sha256'],
                      'library_hashes':expected['runtime']['library_hashes']}
    for label in labels:
        a,b=setup.get(label,{}),closed.get(label,{})
        checks[label]=bool(checks.get(label) and options
            and a.get('actual_options')==b.get('actual_options')==options
            and runtime_identity(a.get('worker_runtime_attestation',{}))==expected_runtime
            ==runtime_identity(b.get('runtime_attestation',{}))
            and a.get('audit_observer_installed')==(label.startswith('full/')))
    return checks


def _acceptance(record):
    from experiments.dispatch_latency.audit_policy import acceptance
    try:return acceptance(record)
    except Exception as exc:return {'contract_passed':False,'native_kkt_converged':False,'error':str(exc)}


def _replay(state,record):
    from experiments.dispatch_latency.audit_policy import verify_nonlinear_queue
    try:
        verify_nonlinear_queue(state,record)
        return {'verified':'error' not in record}
    except Exception as exc:return {'verified':False,'error':str(exc)}


def _seed(config,source,record,pi=None,owned=False):
    try:return development.seed_contract(config,source,record,pi,require_owned_qp=owned)
    except Exception as exc:return {'passed':False,'error':str(exc)}


def summarize(out):
    import numpy as np
    from experiments.execution_tail import audit
    from experiments.first_tick.run import timing_valid
    from experiments.cpu_latency.engineering.report import stats,write_compressed
    from experiments.shared_face.engineering.probe import bound_work
    out=Path(out);reg,done=read(out/'registration.json'),read(out/'completion.json')
    if digest(out/'registration.json')!=done['registration_sha256']:raise ValueError('Timing registration changed')
    required={'observations.jsonl.gz','full_audit.jsonl.gz','metadata.json','closed.json','worker_logs.json',
        'candidate_registry.json','fixtures.jsonl.gz','fixture_registration.json','fixture_completion.json'}
    if not required.issubset(done['files']):raise ValueError('Missing complete timing evidence binding')
    for name,expected in done['files'].items():
        if digest(out/name)!=expected:raise ValueError('Timing evidence changed: '+name)
    logs=read(out/'worker_logs.json')['files']
    if not set(logs).issubset(done['files']):raise ValueError('Worker log missing from completion binding')
    for name,expected in logs.items():
        if digest(out/name)!=expected:raise ValueError('Worker log changed: '+name)
    items=development.validate_registry(read(out/'candidate_registry.json'))
    if items!=reg['candidates'] or digest(out/'candidate_registry.json')!=reg['registry_sha256']:
        raise ValueError('Declared candidate registry changed')
    names=tuple(sorted(items))+(BASELINE,)
    expected_schedule=schedule(names)
    if reg['schedule']!=expected_schedule:raise ValueError('Registered timing balance changed')
    samples=probe.read_gzip(out/'fixtures.jsonl.gz');fixture_checks(samples,read(out/'fixture_registration.json'))
    provenance=reg['source']
    for name,key in (('fixtures.jsonl.gz','archive_sha256'),('fixture_registration.json','registration_sha256'),
                     ('fixture_completion.json','completion_sha256')):
        if digest(out/name)!=provenance[key]:raise ValueError('Source fixture binding differs')
    full={};full_details={};full_rows=probe.read_gzip(out/'full_audit.jsonl.gz')
    for row in full_rows:
        key=(row['candidate'],row['fixture'])
        if row['candidate'] not in items or not 0<=row['fixture']<COUNT or key in full:
            raise ValueError('Unexpected or duplicate independent Full input')
        sample=samples[row['fixture']];source=sample['source_plan']
        if row['input_sha256']!=sample['restored_input_sha256']:raise ValueError('Full restored input changed')
        full[key]=row['output'];record=mechanism.record(row['output'])
        pi=row['output'].get('result',{}).get('selected_qp_costates')
        full_details[key]={'quality':_acceptance(record),'queue_replay':_replay(source['state'],record),
            'seed_contract':_seed(items[row['candidate']]['config'],source,record,pi,owned=True)}

    seen=set();observed=[];records=defaultdict(list);details=defaultdict(list);hashes=defaultdict(dict)
    for row in probe.read_gzip(out/'observations.jsonl.gz'):
        key=(row['pass'],row['fixture'])
        if key in seen or not 1<=row['pass']<=PASSES or not 0<=row['fixture']<COUNT or set(row['outputs'])!=set(names):
            raise ValueError('Unexpected timed candidate/input census')
        seen.add(key);observed.append({k:row[k] for k in ('pass','fixture','candidates')})
        sample=samples[row['fixture']];source=sample['source_plan']
        if row['input_sha256']!=sample['restored_input_sha256']:raise ValueError('Timed causal input differs')
        baseline=mechanism.record(row['outputs'][BASELINE]);old_quality=_acceptance(baseline)
        for name,reply in row['outputs'].items():
            plan=mechanism.record(reply);quality=_acceptance(plan);replay=_replay(source['state'],plan)
            if name==BASELINE:
                comparison=mechanism.complete_comparison(source,plan)
                seed={'passed':'initial_refinement_costates' not in plan and 'refinement_seed_policy' not in plan}
            else:
                full_reply=full.get((name,row['fixture']),{})
                full_plan=mechanism.record(full_reply)
                comparison=mechanism.complete_comparison(full_plan,plan,full_reference=True)
                seed=_seed(items[name]['config'],source,plan,
                    full_reply.get('result',{}).get('selected_qp_costates'),owned=True)
            current_input={k:plan.get(k) for k in ('previous_controls','elapsed_stages')}
            expected_input={k:source[k] for k in current_input}
            restored=bool(value_hash(current_input)==value_hash(expected_input))
            wall=plan.get('wall_ns');valid=timing_valid(plan) and isinstance(wall,(int,float)) and math.isfinite(wall) and wall>=0
            valid=bool(valid and plan.get('wall_minus_thread_cpu_ns')==wall-plan['thread_cpu_ns'])
            complete_hash=audit.output_hash(plan);hashes[(name,row['fixture'])][row['pass']]=complete_hash
            ns=lambda key:plan.get(key)*1e-6 if isinstance(plan.get(key),(int,float)) else None
            component=lambda key:(plan.get('policy_component_cpu_ns',{}).get(key)*1e-6
                if isinstance(plan.get('policy_component_cpu_ns',{}).get(key),(int,float)) else None)
            work=bound_work(plan)
            records[name].append({'pass':row['pass'],'fixture':row['fixture'],'cycle':sample['cycle'],
                'case_id':sample['case_id'],'input_sha256':sample['restored_input_sha256'],
                'wall_ms':wall*1e-6 if valid else None,'timing_valid':valid,'cpu_ms':ns('thread_cpu_ns'),
                'certificate_ms':ns('certificate_ns'),'search_cpu_ms':component('search'),'refine_cpu_ms':component('refine'),
                'proposal_qps':plan.get('proposal_qps'),'refinement_qps':plan.get('refinement_qps'),
                'quality':quality,'queue_replay':replay,'seed_contract':seed,'restored_history':restored,
                'lost_convergence':bool(old_quality['native_kkt_converged'] and not quality['native_kkt_converged']),
                'complete_bitwise':comparison['bitwise'],'bound_work':work,
                'error':plan.get('error'),'rpc_roundtrip_ns':reply.get('roundtrip_ns')})
            details[name].append({'pass':row['pass'],'fixture':row['fixture'],'complete_comparison':comparison,
                'old_new_diagnostic':mechanism.complete_comparison(baseline,plan)})

    labels=['timed/'+name for name in names]+['full/'+name for name in sorted(items)]
    metadata,closed=read(out/'metadata.json'),read(out/'closed.json')
    workers=worker_checks(metadata,closed,labels,reg)
    full_expected={(name,i) for name in items for i in range(COUNT)}
    common={'run_completed':done['run_completed'] and done.get('error') is None and not done.get('close_errors'),
        'complete_timed_census':seen=={(p,i) for p in range(1,PASSES+1) for i in range(COUNT)},
        'exact_balanced_schedule':observed==expected_schedule,
        'complete_independent_full_census':set(full)==full_expected,
        'registered_workers_runtime_options_gc':bool(workers) and all(workers.values()) and set(workers)==set(labels),
        'sources_unchanged':done['sources_unchanged'] and reg['engineering_sources']==sources(items)
            and len(reg['sources'])==160 and all(digest(ROOT/n)==h for n,h in reg['sources'].items()),
        'runtime_registry_inputs_unchanged':done['runtime_inputs_unchanged']}
    grouped={name:probe.groups_for(records[name]) for name in names}
    candidates={}
    for name in names:
        rows=records[name]
        repeats=[{'fixture':i,'hashes':hashes[(name,i)],'matched':set(hashes[(name,i)])==set(range(1,PASSES+1))
            and len(set(hashes[(name,i)].values()))==1} for i in range(COUNT)]
        checks=common|{'complete_requests':len(rows)==COUNT*PASSES,
            'original_acceptance':all(r['quality']['contract_passed'] for r in rows),
            'native_kkt_no_loss':all(not r['lost_convergence'] for r in rows),
            'all_original_source_kkt_preserved':all(not _acceptance(samples[r['fixture']]['source_plan'])['native_kkt_converged']
                or r['quality']['native_kkt_converged'] for r in rows),
            'all_queue_replays':all(r['queue_replay']['verified'] for r in rows),
            'declared_costate_seeding':all(r['seed_contract']['passed'] for r in rows),
            'restored_complete_history':all(r['restored_history'] for r in rows),
            'full_or_historical_source_bitwise':all(r['complete_bitwise'] for r in rows),
            'six_pass_output_identity':all(r['matched'] for r in repeats),
            'all_certificate_work_known':all(r['bound_work']['all_work_known'] for r in rows)}
        if name in items:
            refs=[full_details.get((name,i),{}) for i in range(COUNT)]
            checks['independent_full_original_quality']=all(r.get('quality',{}).get('contract_passed')
                and r.get('quality',{}).get('native_kkt_converged') and r.get('queue_replay',{}).get('verified')
                and r.get('seed_contract',{}).get('passed') for r in refs)
        latency=probe.latency_checks(grouped[name],grouped[BASELINE])
        perpass=[]
        for group in grouped[name]:
            part=[r for r in rows if r['pass']==group['pass']]
            extra={key:stats(r[key] for r in part) for key in ('cpu_ms','certificate_ms','search_cpu_ms','refine_cpu_ms','proposal_qps','refinement_qps')}
            perpass.append(group|extra)
        candidates[name]={'declaration':items.get(name,{'factory':'experiments.shared_face.controller:make_controller'}),
            'quality_gates':checks,'quality_passed':all(checks.values()),'latency_gates':latency,
            'development_timing_passed':bool(all(checks.values()) and all(latency.values())),
            'per_pass':perpass,'repeat_identity':repeats}
    payload={'requests':dict(records),'comparisons':dict(details),'full_validation':[
        {'candidate':key[0],'fixture':key[1],**value} for key,value in full_details.items()]}
    diagnostics=write_compressed(out/'diagnostics.json.gz',payload)
    result={'schema':1,'role':'explicit_candidate_six_pass_development_timing','registration_sha256':digest(out/'registration.json'),
        'summary_source_sha256':digest(__file__),'common_gates':common,'worker_checks':workers,'candidates':candidates,
        'timing_passed':[name for name in items if candidates[name]['development_timing_passed']],
        'selected_candidate_id':None,'selection_performed':False,'formal_admission_performed':False,
        'requests':sum(len(rows) for rows in records.values()),'expected_requests':len(names)*COUNT*PASSES,
        'independent_full_requests':len(full),'expected_independent_full_requests':len(items)*COUNT,
        'diagnostics':diagnostics,'error':done.get('error'),
        'scope':'All 96 original development labels, six balanced passes. Every returned failure retained. No physical success/cost result or automatic formal winner is inferred.'}
    write(out/'summary.json',result);return result


def run(args):
    if args.out.exists() or args.generated.exists():raise FileExistsError('Use fresh timing output/generated trees')
    if platform.system()!='Linux' or len(os.sched_getaffinity(0))!=1 or not gc.isenabled():
        raise ValueError('Require one pinned Linux CPU and normal GC')
    items=development.validate_registry(read(args.candidates));names=tuple(sorted(items))+(BASELINE,)
    samples,numeric,provenance,source_directory=mechanism.load_fixtures(args.fixtures)
    fixture_registration=read(source_directory/'registration.json');fixture_checks(samples,fixture_registration)
    runtime=development.runtime_workers.runtime_provenance(args.runtimes);spec=runtime['specification']['current']
    extra=sources(items)
    args.out.mkdir(parents=True);args.generated.mkdir(parents=True)
    for source,name in ((source_directory/'fixtures.jsonl.gz','fixtures.jsonl.gz'),
        (source_directory/'registration.json','fixture_registration.json'),(source_directory/'completion.json','fixture_completion.json'),
        (args.candidates,'candidate_registry.json')):shutil.copyfile(source,args.out/name)
    registration={'schema':1,'role':'explicit_candidate_six_pass_development_timing','candidates':items,
        'registry_sha256':digest(args.candidates),'sources':numeric,'engineering_sources':extra,'source':provenance,
        'runtime':runtime,'affinity':sorted(os.sched_getaffinity(0)),'host':platform.node(),
        'schedule':schedule(names),'normal_gc':True,'created_unix_ns':time.time_ns(),
        'expected_requests':len(names)*COUNT*PASSES,'expected_full_requests':len(items)*COUNT,
        'timer':'Original within-worker timed_request; all model, certificate, solver and validation cost included',
        'observer':'Only independent Full workers after all timing workers close',
        'selected_candidate_id':None}
    write(args.out/'registration.json',registration)
    active={};metadata={};closed={};close_errors={};error=None;completed=False
    for name in ('observations.jsonl.gz','full_audit.jsonl.gz'):probe.write_gzip(args.out/name,[])
    write(args.out/'metadata.json',metadata);write(args.out/'closed.json',closed)
    def open_worker(label,item,mode,observe=False):
        client=development.Worker(spec,args.generated/label,item['factory'],item['config'],mode,args.hop,observe)
        active[label]=client;metadata[label]=client.metadata;write(args.out/'metadata.json',metadata)
        return client
    def close_worker(label):
        closed[label]=active[label].close();del active[label];write(args.out/'closed.json',closed)
    try:
        for name in names:
            item=items[name] if name in items else next(iter(items.values()))
            open_worker('timed/'+name,item,'paces' if name in items else BASELINE)
        with gzip.open(args.out/'observations.jsonl.gz','wt',compresslevel=6) as stream:
            for index,task in enumerate(registration['schedule']):
                sample=samples[task['fixture']]
                replies={name:active['timed/'+name].request(sample['source_plan']) for name in task['candidates']}
                stream.write(probe.canonical(task|{'input_sha256':sample['restored_input_sha256'],'outputs':replies})+'\n');stream.flush()
                if (index+1)%COUNT==0:print(f'causal timing: {index+1}/{COUNT*PASSES} complete fixture rows',flush=True)
        for name in names:close_worker('timed/'+name)
        with gzip.open(args.out/'full_audit.jsonl.gz','wt',compresslevel=6) as stream:
            for name,item in items.items():
                label='full/'+name;client=open_worker(label,item,'full',observe=True)
                for i,sample in enumerate(samples):
                    stream.write(probe.canonical({'candidate':name,'fixture':i,'input_sha256':sample['restored_input_sha256'],
                        'output':client.request(sample['source_plan'])})+'\n');stream.flush()
                close_worker(label)
        completed=True
    except Exception as exc:
        error={'error':str(exc),'traceback':traceback.format_exc()};write(args.out/'execution_failure.json',error)
    finally:
        for label,client in list(active.items()):
            try:closed[label]=client.close()
            except Exception as exc:close_errors[label]={'error':str(exc),'traceback':traceback.format_exc()}
        write(args.out/'metadata.json',metadata);write(args.out/'closed.json',closed)
        sources_same=all((ROOT/name).is_file() and digest(ROOT/name)==expected for name,expected in (numeric|extra).items())
        try:
            runtime_same=(development.runtime_workers.runtime_provenance(args.runtimes)==runtime
                and digest(args.candidates)==registration['registry_sha256']
                and all(digest(source_directory/name)==provenance[key] for name,key in
                    (('fixtures.jsonl.gz','archive_sha256'),('registration.json','registration_sha256'),('completion.json','completion_sha256'))))
        except Exception:runtime_same=False
        logs={}
        for path in args.generated.rglob('*.log'):
            target=args.out/'worker_logs'/path.relative_to(args.generated);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target);logs[str(target.relative_to(args.out))]=digest(target)
        write(args.out/'worker_logs.json',{'files':logs})
        files={str(p.relative_to(args.out)):digest(p) for p in args.out.rglob('*') if p.is_file() and p.name!='registration.json'}
        write(args.out/'completion.json',{'registration_sha256':digest(args.out/'registration.json'),'files':files,
            'run_completed':completed,'error':error,'close_errors':close_errors,
            'sources_unchanged':sources_same,'runtime_inputs_unchanged':runtime_same})
    result=summarize(args.out)
    print(probe.canonical({'common_gates':result['common_gates'],'timing_passed':result['timing_passed'],'selected_candidate_id':None}))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--summarize',type=Path)
    for key in ('candidates','fixtures','runtimes','hop','out','generated'):parser.add_argument('--'+key,type=Path)
    args=parser.parse_args()
    if args.summarize:result=summarize(args.summarize)
    else:
        if any(getattr(args,key) is None for key in ('candidates','fixtures','runtimes','hop','out','generated')):
            parser.error('Supply explicit --candidates --fixtures --runtimes --hop --out --generated')
        result=run(args)
    return 0 if all(result['common_gates'].values()) else 2


if __name__=='__main__':raise SystemExit(main())
