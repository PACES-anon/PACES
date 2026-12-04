"""Closed-loop development on the original eight starts before selection.

Only latency-admitted family representatives enter this preregistered stage.
Full physical episodes run inside isolated workers; archival replay invokes no
solver. Retained 24-start outcomes are never used by this module.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import platform
import time
import traceback
import numpy as np
from experiments.refinement_latency.engineering.native_profile import ROOT,digest,read,write
from . import probe

BASELINE='previous_paces'
FIXED='fixed_refined'
GROUPS=(('immediate','primary',0),('measured','primary',50),('measured','primary',100),
        ('measured','reverse',50),('measured','reverse',100))


def representatives(summary):
    families=defaultdict(list)
    for name in summary['admission_candidates']:
        if name!=probe.BASELINE:
            row=summary['candidates'][name]
            if (not row['quality_admitted'] or not row['latency_admitted']
                    or not all(row['quality_gates'].values()) or not all(row['latency_gates'].values())):
                raise ValueError('Probe shortlist contains a failed candidate')
            families[probe.family(row['config'])].append(name)
    return sorted(min(names,key=lambda n:(summary['candidates'][n]['worst_pass_p95_ms'],n))
                  for names in families.values())


def schedule(inputs,names):
    from experiments.shared_face.design import cases
    tasks=[];names=tuple(names)
    if not names or len(set(names))!=len(names):raise ValueError('Distinct nonempty development arms required')
    selected=cases(inputs,'development')
    if (len(selected)!=16 or len({c['start_id'] for c in selected})!=8
            or len({(c['start_id'],c['condition']) for c in selected})!=16):
        raise ValueError('Exactly the original eight development starts and both conditions are required')
    for kind,phase,budgets in [('immediate','primary',(0,)),('measured','primary',(50,100)),('measured','reverse',(50,100))]:
        part=[]
        for i,case in enumerate(selected):
            for j,budget in enumerate(budgets if i%2==0 else budgets[::-1]):
                shift=(i+j)%len(names);order=names[shift:]+names[:shift]
                if (i//len(names)+j)%2:order=order[::-1]
                part.extend(case|{'kind':kind,'phase':phase,'budget_ms':budget,'candidate':name} for name in order)
        tasks.extend(part if phase=='primary' else reversed(part))
    return tasks


def sources():
    from .probe import engineering_sources
    paths=('experiments/algorithm_latency/engineering/development.py',
           'experiments/algorithm_latency/engineering/development_protocol.md',
           'experiments/algorithm_latency/workers.py')
    return engineering_sources()|{name:digest(ROOT/name) for name in paths}


def probe_evidence(path, *, archived=False):
    """Bind the shortlist to its full completed probe, not an arbitrary list."""
    names={k:('probe_'+k+'.json' if archived else k+'.json') for k in ('summary','registration','completion')}
    summary,registration,completion=(read(path/names[k]) for k in ('summary','registration','completion'))
    registered=digest(path/names['registration'])
    if summary['registration_sha256']!=registered or completion['registration_sha256']!=registered:
        raise ValueError('Probe registration/completion binding differs')
    if (not completion['run_completed'] or not completion['sources_unchanged'] or not completion['runtime_inputs_unchanged']
            or not summary['common_gates'] or not all(summary['common_gates'].values())):
        raise ValueError('Probe was incomplete or failed a common quality gate')
    if (summary['numerical_sources']!=registration['sources'] or len(registration['sources'])!=160
            or registration['candidates']!=probe.catalog()):
        raise ValueError('Probe numerical sources or declared candidate catalog differ')
    linked={'raw_sha256':'observations.jsonl.gz','full_raw_sha256':'full_audit.jsonl.gz',
            'preflight_sha256':'preflight.jsonl.gz','fixture_sha256':'fixtures.jsonl.gz'}
    if any(summary[k]!=completion['files'][name] for k,name in linked.items()):
        raise ValueError('Probe summary does not cover completed raw evidence')
    if summary['admission_candidates']!=probe.shortlist(summary['candidates']):
        raise ValueError('Probe shortlist differs from its registered ranking')
    if not archived:
        for name,expected in completion['files'].items():
            if digest(path/name)!=expected:raise ValueError('Probe raw evidence changed: '+name)
        if registration['engineering_sources']!=probe.engineering_sources():
            raise ValueError('Probe engineering implementation changed')
        if any(digest(ROOT/name)!=expected for name,expected in registration['sources'].items()):
            raise ValueError('Probe frozen numerical implementation changed')
    representatives(summary)
    return summary,registration,completion


def archive_rows(out):
    manifest=read(out/'manifest.json')
    names=[s['file'] for s in manifest['archives']]
    if len(set(names))!=len(names):raise ValueError('Duplicate development archive')
    for shard in manifest['archives']:
        if digest(out/shard['file'])!=shard['sha256']:raise ValueError('Development raw archive changed')
        count=0
        with gzip.open(out/shard['file'],'rt') as stream:
            for line in stream:count+=1;yield json.loads(line)
        if count!=shard['episodes']:raise ValueError('Development shard census differs')


def verify(hop,out):
    """Reintegrate logged commands with the original independent Python plant."""
    from experiments.fixed_nmpc import run as physical
    from experiments.dispatch_latency.audit_policy import verify_nonlinear_queue
    manifest=read(out/'manifest.json');f=physical.physical.plant(hop);count=requests=0;peak=0.
    for episode in archive_rows(out):
        plans=[p for p in episode['plans'] if p['delivery_status']!='busy'];cursor=0
        def replay(state,elapsed):
            nonlocal cursor,requests
            original=plans[cursor];cursor+=1;requests+=1
            np.testing.assert_allclose(state,original['state'],rtol=0,atol=2e-10)
            assert elapsed==original['elapsed_stages']
            if 'error' not in original:verify_nonlinear_queue(state,original)
            return deepcopy(original)
        replayed=physical.simulate(f,replay,np.asarray(episode['x0']),episode['condition'],episode['budget_ms'],episode['kind']=='immediate')
        assert cursor==len(plans)
        for key in ('states','motors','last_valid_state','endpoint_errors'):
            a,b=np.asarray(replayed[key],dtype=float),np.asarray(episode[key],dtype=float)
            np.testing.assert_allclose(a,b,rtol=0,atol=2e-10,equal_nan=True)
            if a.size and np.isfinite(a).any():peak=max(peak,float(np.nanmax(np.abs(a-b))))
        for key in ('installed','exit','elapsed_ticks','completed','endpoint_capture','success','applied_violating_motor_samples','invalid_requests','cost_is_full_duration'):
            assert replayed[key]==episode[key],key
        for key in ('observed_cost','observed_stage_cost','selection_cost'):
            if episode[key] is None:assert replayed[key] is None
            else:np.testing.assert_allclose(replayed[key],episode[key],rtol=2e-13,atol=2e-8)
        assert [p['delivery_status'] for p in replayed['plans']]==[p['delivery_status'] for p in episode['plans']]
        count+=1
    if count!=manifest['episodes']:raise ValueError('Replay does not cover every available episode')
    result={'verified':True,'complete':count==manifest['expected_episodes'],'episodes':count,'requests':requests,
            'maximum_state_difference':peak,'manifest_sha256':digest(out/'manifest.json')}
    write(out/'verification.json',result);return result


def group_metrics(episodes,kind):
    from experiments.dispatch_latency.audit_policy import acceptance
    from experiments.first_tick.run import timing_valid
    plans=[p for ep in episodes for p in ep['plans'] if p['delivery_status']!='busy']
    first=[ep['plans'][0] for ep in episodes if ep['plans']]
    accepted=[acceptance(p) for p in plans]
    valid_times=[timing_valid(p) and isinstance(p.get('wall_ns'),(int,float))
                 and np.isfinite(p['wall_ns']) and p['wall_ns']>=0 for p in plans]
    first_valid=[timing_valid(p) and isinstance(p.get('wall_ns'),(int,float))
                 and np.isfinite(p['wall_ns']) and p['wall_ns']>=0 for p in first]
    expected_tick=0 if kind=='immediate' else 1
    installs=[[event['tick'] for event in ep['installed'] if event['cycle']==0] for ep in episodes]
    raw_known=all(type(p.get('raw_violating_motor_samples')) is int and p['raw_violating_motor_samples']>=0 for p in plans)
    full=bool(episodes) and all(ep['cost_is_full_duration'] and isinstance(ep['observed_cost'],(int,float))
                              and np.isfinite(ep['observed_cost']) for ep in episodes)
    return {'episodes':len(episodes),'requests':len(plans),
        'successes':sum(ep['success'] for ep in episodes),'complete':full,
        'exits':sum(ep['exit'] is not None for ep in episodes),
        'invalid_requests':sum(ep['invalid_requests'] for ep in episodes),
        'applied_violations':sum(ep['applied_violating_motor_samples'] for ep in episodes),
        'raw_violations':sum(p['raw_violating_motor_samples'] for p in plans) if raw_known else None,
        'raw_violation_counts_known':raw_known,
        'contracts_passed':sum(row['contract_passed'] for row in accepted),
        'native_converged':sum(row['native_kkt_converged'] for row in accepted),
        'timing_valid_requests':sum(valid_times),
        'on_time':sum(p['delivery_status']=='on_time' for p in plans),
        'first_tick':sum(events==[expected_tick] for events in installs),
        'first_install_ticks':installs,
        'first_scheduled_tick':sum(p.get('scheduled_install_tick')==expected_tick for p in first),
        'p95_ms':float(np.quantile([p['wall_ns']/1e6 for p in plans],.95)) if plans and all(valid_times) else None,
        'first_p95_ms':float(np.quantile([p['wall_ns']/1e6 for p in first],.95)) if first and all(first_valid) else None,
        'total_cost':sum(ep['observed_cost'] for ep in episodes) if full else None}


def summarize(out):
    from experiments.shared_face import design
    registration,manifest=read(out/'registration.json'),read(out/'manifest.json')
    completion=read(out/'completion.json')
    if completion['registration_sha256']!=digest(out/'registration.json') or manifest['registration_sha256']!=digest(out/'registration.json'):
        raise ValueError('Development registration changed')
    required={'manifest.json','setup.json','close_metadata.json','verification.json','worker_logs.json',
              'probe_summary.json','probe_registration.json','probe_completion.json'}|{r['file'] for r in manifest['archives']}
    if not required.issubset(completion['files']):raise ValueError('Incomplete development evidence binding')
    for name,expected in completion['files'].items():
        if digest(out/name)!=expected:raise ValueError('Development evidence changed: '+name)
    previous,_,_=probe_evidence(out,archived=True)
    if (digest(out/'probe_summary.json')!=registration['probe_summary_sha256']
            or digest(out/'probe_registration.json')!=registration['probe_registration_sha256']
            or digest(out/'probe_completion.json')!=registration['probe_completion_sha256']):
        raise ValueError('Development is bound to a different probe')
    selected=representatives(previous)
    if (registration['candidates']!={n:previous['candidates'][n]['config'] for n in selected}
            or registration['probe_worst_p95']!={n:previous['candidates'][n]['worst_pass_p95_ms'] for n in selected}
            or registration['numerical_sources']!=previous['numerical_sources']):
        raise ValueError('Development representatives or frozen numerical sources changed')
    inputs=read(ROOT/'experiments/shared_face/inputs.json');design.validate_frozen(inputs)
    names=tuple(sorted(registration['candidates']))+(BASELINE,FIXED)
    expected=schedule(inputs,names)
    if registration['schedule']!=expected or registration['expected_episodes']!=len(expected):
        raise ValueError('Development schedule differs from the original eight-start design')
    verification=read(out/'verification.json')
    if verification['manifest_sha256']!=digest(out/'manifest.json'):raise ValueError('Replay does not cover these raw files')
    rows=list(archive_rows(out));tasks=registration['schedule']
    if len(rows)>len(tasks):raise ValueError('Unexpected extra development episodes')
    for row,task in zip(rows,tasks):
        if not all(row.get(k)==v for k,v in task.items()):raise ValueError('Development raw task/order mismatch')
    groups=defaultdict(list)
    for row in rows:groups[(row['candidate'],row['kind'],row['phase'],row['budget_ms'])].append(row)
    metrics={(name,*key):group_metrics(groups[(name,*key)],key[0]) for name in names for key in GROUPS}
    worker_checks=verify_workers(read(out/'setup.json'),read(out/'close_metadata.json'),names,registration['runtime'],registration['affinity'])
    common={'source_integrity':manifest['sources_unchanged'] and completion['sources_unchanged']
            and sources()==registration['sources'] and registration['criteria_sha256']==digest(Path(__file__).with_name('development_protocol.md')),
        'numeric_source_integrity':all(digest(ROOT/p)==h for p,h in registration['numerical_sources'].items()),
        'input_integrity':digest(ROOT/'experiments/shared_face/inputs.json')==registration['inputs_sha256'],
        'complete_schedule':manifest['run_completed'] and completion['run_completed'] and len(rows)==len(tasks)==manifest['episodes']==manifest['expected_episodes'],
        'physical_replay':verification['verified'] and verification['episodes']==len(rows),
        'runtime_unchanged':manifest['runtime_unchanged'] and completion['runtime_unchanged'],
        'worker_runtime_and_scheduling':set(worker_checks)==set(names) and all(worker_checks.values()),
        'no_execution_failure':completion.get('error') is None and not completion.get('close_errors')}
    candidates={}
    for name,config in registration['candidates'].items():
        quality=dict(common);cost={};latency={};total=0.;worst=0.;detail=[]
        for kind,phase,budget in GROUPS:
            key=(kind,phase,budget);new=metrics[(name,*key)];old=metrics[(BASELINE,*key)];fixed=metrics[(FIXED,*key)]
            prefix=f'{kind}_{phase}_{budget}'
            quality[prefix+'_census']=new['episodes']==16 and new['requests']==320 and new['complete']
            quality[prefix+'_safety']=new['raw_violation_counts_known'] and new['exits']==new['invalid_requests']==new['applied_violations']==new['raw_violations']==0
            quality[prefix+'_original_contracts']=new['contracts_passed']==320
            quality[prefix+'_complete_valid_timing']=new['timing_valid_requests']==old['timing_valid_requests']==320
            quality[prefix+'_success_noninferior']=new['successes']>=old['successes']
            quality[prefix+'_kkt_noninferior']=new['native_converged']>=old['native_converged']
            quality[prefix+'_delivery_noninferior']=new['on_time']>=old['on_time']
            if kind=='measured':
                cost[prefix+'_cost_nonincreasing']=bool(new['total_cost'] is not None and old['total_cost'] is not None and new['total_cost']<=old['total_cost']+1e-10*max(1.,abs(old['total_cost'])))
                latency[prefix+'_p95_nonincreasing']=new['p95_ms'] is not None and old['p95_ms'] is not None and new['p95_ms']<=old['p95_ms']
                latency[prefix+'_first_tick_all']=new['first_tick']==16
                total+=new['total_cost'] if new['total_cost'] is not None else float('inf')
                worst=max(worst,new['p95_ms'] if new['p95_ms'] is not None else float('inf'))
            detail.append({'kind':kind,'phase':phase,'budget_ms':budget,'candidate':new,'previous_paces':old,'fixed_refined':fixed})
        gates=quality|cost|latency
        candidates[name]={'config':config,'quality_gates':quality,'cost_gates':cost,'latency_gates':latency,
            'admitted':bool(all(gates.values())),'total_measured_cost':total if np.isfinite(total) else None,
            'worst_measured_p95_ms':worst if np.isfinite(worst) else None,'groups':detail}
    admitted=sorted(n for n,r in candidates.items() if r['admitted'])
    selected=None
    if admitted:
        best=min(candidates[n]['total_measured_cost'] for n in admitted)
        tied=[n for n in admitted if candidates[n]['total_measured_cost']<=best+1e-8*max(1.,abs(best))]
        selected=min(tied,key=lambda n:(candidates[n]['worst_measured_p95_ms'],registration['probe_worst_p95'][n],n))
        admitted=[selected]+[n for n in admitted if n!=selected]
    result={'schema':1,'role':'closed_loop_development_admission','registration_sha256':digest(out/'registration.json'),
        'criteria_sha256':digest(Path(__file__).with_name('development_protocol.md')),'summary_source_sha256':digest(__file__),
        'manifest_sha256':digest(out/'manifest.json'),'verification_sha256':digest(out/'verification.json'),
        'common_gates':common,'worker_checks':worker_checks,'episodes':len(rows),'expected_episodes':len(tasks),
        'execution_failure':completion.get('error'),'close_errors':completion.get('close_errors',{}),
        'candidates':candidates,'admission_candidates':admitted,
        'selected_candidate_id':selected,'selected_config':None if selected is None else candidates[selected]['config']}
    write(out/'summary.json',result);return result


def verify_workers(setup,closed,names,runtime,expected_affinity):
    checks={};affinity=None;threshold=None;identity=None
    dependency=runtime['dependencies']['current']['sha256']
    for name in names:
        try:
            initial=setup[name];final=closed[name]
            a,b=initial['worker_process_state'],final['process_state']
            first,after=initial['worker_runtime_attestation'],final['runtime_attestation']
            first_id=probe.runtime_identity(first);after_id=probe.runtime_identity(after)
            if affinity is None:affinity=a['affinity'];threshold=a['gc_threshold'];identity=first_id
            checks[name]=bool(a['affinity']==b['affinity']==affinity==expected_affinity and len(affinity)==1
                and a['pid']==b['pid']
                and a['gc_enabled'] is True and b['gc_enabled'] is True
                and a['gc_threshold']==b['gc_threshold']==threshold
                and first_id==after_id==identity and identity['target']=='AVX'
                and initial['worker_dependency_sha256']==final['dependency_sha256']==dependency
                and all(a['thread_environment'].get(k)==b['thread_environment'].get(k)=='1'
                        for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')))
        except (KeyError,TypeError,ValueError):checks[name]=False
    if set(setup)!=set(names) or set(closed)!=set(names):
        checks={name:False for name in names}
    return checks


def run(args):
    from experiments.algorithm_latency import controller,workers
    from experiments.shared_face import design
    if args.out.exists() or args.generated.exists():raise FileExistsError('Use fresh development trees')
    if platform.system()!='Linux' or len(os.sched_getaffinity(0))!=1:
        raise ValueError('Development timing requires one pinned Linux CPU')
    summary,probe_registration,probe_completion=probe_evidence(args.probe);chosen=representatives(summary)
    if not chosen:raise ValueError('No latency-admitted candidate; do not select from retained outcomes')
    configs={n:summary['candidates'][n]['config'] for n in chosen}
    inputs=read(ROOT/'experiments/shared_face/inputs.json');design.validate_frozen(inputs)
    names=tuple(sorted(configs))+ (BASELINE,FIXED);tasks=schedule(inputs,names)
    runtime=workers.runtime_provenance();source_map=sources()
    args.out.mkdir(parents=True);args.generated.mkdir(parents=True)
    for name in ('summary','registration','completion'):
        (args.out/('probe_'+name+'.json')).write_bytes((args.probe/(name+'.json')).read_bytes())
    registration={'schema':1,'role':'closed_loop_development','candidates':configs,'representative_rule':'minimum worst-pass P95 in each admitted pi/tail family, tie by ID',
        'probe_summary_sha256':digest(args.probe/'summary.json'),'probe_registration_sha256':digest(args.probe/'registration.json'),
        'probe_completion_sha256':digest(args.probe/'completion.json'),
        'probe_worst_p95':{n:summary['candidates'][n]['worst_pass_p95_ms'] for n in chosen},
        'sources':source_map,'numerical_sources':summary['numerical_sources'],'inputs_sha256':digest(ROOT/'experiments/shared_face/inputs.json'),
        'schedule':tasks,'expected_episodes':len(tasks),'runtime':runtime,'affinity':sorted(os.sched_getaffinity(0)),
        'criteria_sha256':digest(Path(__file__).with_name('development_protocol.md')),'created_unix_ns':time.time_ns()}
    write(args.out/'registration.json',registration)
    active={};setup={};archives=[];stream=None;completed=False;error=None;close_errors={};closed={};task=None
    write(args.out/'setup.json',setup)
    try:
        for name in names:
            mode=BASELINE if name==BASELINE else FIXED if name==FIXED else 'paces'
            config=controller.PREVIOUS_CONFIG if name==BASELINE else next(iter(configs.values())) if name==FIXED else configs[name]
            active[name]=workers.Worker(mode,config,args.generated/name,args.hop,runtime)
            setup[name]=active[name].metadata
            write(args.out/'setup.json',setup)
        for i,task in enumerate(tasks):
            if i%8==0:
                if stream is not None:stream.close();archives[-1]['sha256']=digest(args.out/archives[-1]['file'])
                file=f'episodes-{i//8:03d}.jsonl.gz';archives.append({'file':file,'episodes':0})
                stream=gzip.open(args.out/file,'wt',compresslevel=6)
            ep=active[task['candidate']].episode(task['x0'],task['condition'],task['budget_ms'],task['kind']=='immediate')
            ep.update(task);stream.write(probe.canonical(ep)+'\n');stream.flush();archives[-1]['episodes']+=1
            if (i+1)%16==0:print(f'closed-loop development: {i+1}/{len(tasks)}',flush=True)
        completed=True
    except Exception as exc:
        error={'error':str(exc),'traceback':traceback.format_exc(),'task':task,
               'completed_episodes':sum(row['episodes'] for row in archives)}
        write(args.out/'execution_failure.json',error)
    finally:
        for name,worker in active.items():
            try:closed[name]=worker.close()
            except Exception as exc:
                close_errors[name]={'error':str(exc),'traceback':traceback.format_exc()}
        write(args.out/'close_metadata.json',closed)
        if stream is not None:stream.close();archives[-1]['sha256']=digest(args.out/archives[-1]['file'])
        try:runtime_unchanged=workers.runtime_provenance()==runtime
        except Exception as exc:
            runtime_unchanged=False
            close_errors['runtime_recheck']={'error':str(exc),'traceback':traceback.format_exc()}
        manifest={'schema':1,'archives':archives,'episodes':sum(r['episodes'] for r in archives),'expected_episodes':len(tasks),
            'registration_sha256':digest(args.out/'registration.json'),'sources_unchanged':sources()==source_map,
            'runtime_unchanged':runtime_unchanged,'run_completed':completed}
        write(args.out/'manifest.json',manifest)
    try:verify(args.hop,args.out)
    except Exception as exc:
        write(args.out/'verification.json',{'verified':False,'complete':False,'episodes':None,
              'error':str(exc),'traceback':traceback.format_exc(),'manifest_sha256':digest(args.out/'manifest.json')})
    evidence=['manifest.json','setup.json','close_metadata.json','verification.json',
              'probe_summary.json','probe_registration.json','probe_completion.json']+[r['file'] for r in archives]
    if (args.out/'execution_failure.json').exists():evidence.append('execution_failure.json')
    logs={str(path.relative_to(args.generated)):digest(path) for path in args.generated.rglob('*.log')}
    write(args.out/'worker_logs.json',{'root':str(args.generated.resolve()),'files':logs})
    evidence.append('worker_logs.json')
    write(args.out/'completion.json',{'registration_sha256':digest(args.out/'registration.json'),
        'files':{name:digest(args.out/name) for name in evidence},
        'sources_unchanged':manifest['sources_unchanged'],'runtime_unchanged':manifest['runtime_unchanged'],
        'run_completed':completed,'error':error,'close_errors':close_errors})
    result=summarize(args.out)
    print(json.dumps({'admission_candidates':result['admission_candidates'],'selected_candidate_id':result['selected_candidate_id']}),flush=True)
    if not all(result['common_gates'].values()):raise SystemExit(2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--probe',type=Path);p.add_argument('--hop',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--generated',type=Path);p.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    if a.summarize:summarize(a.out)
    else:run(a)
