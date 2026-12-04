"""Explicit-registry development for costate/causal candidates; no default winner."""
import argparse
from collections import defaultdict
from copy import deepcopy
import gc
import gzip
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from . import costate_mechanism as mechanism
from . import development as frozen
from experiments.algorithm_latency import workers as runtime_workers

ROOT,HERE=mechanism.ROOT,Path(__file__).resolve().parent
FACTORIES={
    'experiments.algorithm_latency.engineering.costate_variants:make_controller',
    'experiments.algorithm_latency.engineering.causal_controller:make_controller'}
PREVIOUS,FIXED='previous_paces','fixed_refined'
read,write,digest=mechanism.read,mechanism.write,mechanism.digest


def validate_registry(value):
    if value.get('schema')!=1 or value.get('role')!='development_candidates':raise ValueError('Declare an explicit development registry')
    items=value.get('candidates')
    if not items:raise ValueError('Default registry is empty; no candidate or winner is inferred')
    if not isinstance(items,dict):raise ValueError('Candidates must be a named mapping')
    for name,item in items.items():
        if not re.fullmatch('[a-z][a-z0-9_]*',name) or name in (PREVIOUS,FIXED):raise ValueError('Invalid or reserved candidate ID')
        if set(item)!={'factory','config'} or item['factory'] not in FACTORIES:raise ValueError('Use an explicitly registered candidate factory')
        module=importlib.import_module(item['factory'].split(':')[0])
        if module.configuration(item['config'])!=item['config']:raise ValueError('Store the complete canonical configuration')
    return deepcopy(items)


def sources(items):
    names=('costate_development.py','costate_development_protocol.md','development.py','development_protocol.md')
    paths=[HERE/name for name in names]+[HERE.parent/'workers.py']
    if any('causal_controller' in item['factory'] for item in items.values()):
        paths.extend(HERE/name for name in ('causal_controller.py','causal_pilot.py'))
    return mechanism.sources()|{str(p.relative_to(ROOT)):digest(p) for p in paths}


def instantiate(factory,mode,config,generated):
    if mode in (PREVIOUS,FIXED):
        from experiments.shared_face import controller
        return controller.make_controller('paces' if mode==PREVIOUS else FIXED,controller.SHARED_FACE_CONFIG,generated)
    if mode not in ('full','paces') or factory not in FACTORIES:raise ValueError('Unknown development factory/mode')
    module,name=factory.split(':');return getattr(importlib.import_module(module),name)(mode,config,generated)


def fixtures(directory):
    """Recheck original development census and complete state/history hashes."""
    samples,_,evidence,_=mechanism.load_fixtures(Path(directory))
    entries=read(Path(directory)/'registration.json')['fixtures']
    for i,sample in enumerate(samples):
        if entries[i]['fixture']!=i or entries[i]['input_sha256']!=sample['restored_input_sha256']:
            raise ValueError('Fixture index or registered complete input hash differs')
    return samples,evidence


def native_option_checks(setup,closed,audit_setup,audit_closed,reference,items):
    """Every actual SQP/GN option must equal the historical option at that N."""
    from experiments.shared_face.controller import SHARED_FACE_CONFIG
    grid={str(n) for n in range(SHARED_FACE_CONFIG['n_min'],SHARED_FACE_CONFIG['n_max']+1,SHARED_FACE_CONFIG['horizon_step'])}
    def matches(start,end,expected):
        if set(start)!=set(expected) or set(end)!=set(expected) or set(reference)!=grid:return False
        for name,keys in expected.items():
            wanted={n:reference[n] for n in keys}
            if start[name].get('actual_options')!=wanted or end[name].get('actual_options')!=wanted:return False
        return True
    physical={name:({'30'} if name==FIXED else grid) for name in (*items,PREVIOUS,FIXED)}
    audited={mode+'/'+name:grid for name in items for mode in ('full','paces')}
    return {'physical_options_equal_historical':matches(setup,closed,physical),
            'input_audit_options_equal_historical':matches(audit_setup,audit_closed,audited)}


class Worker(mechanism.probe.Client):
    def __init__(self,spec,generated,factory,config,mode,hop,observe=False):
        env=os.environ.copy()|spec['env'];env['PYTHONPATH']=str(ROOT)+os.pathsep+env.get('PYTHONPATH','')
        for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):env[name]='1'
        generated.mkdir(parents=True,exist_ok=True);self.log=(generated/'worker.log').open('w')
        self.process=subprocess.Popen([spec['python'],'-u','-m',__package__+'.costate_development','--worker'],
            cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        response=self.call({'action':'initialize','factory':factory,'config':config,'mode':mode,
                           'generated':str(generated.resolve()),'hop':str(hop.resolve()),'observe':observe})
        if not response.get('ok'):
            self.close();raise RuntimeError('Development worker initialization failed: '+str(response))
        self.metadata=response['result']

    def episode(self,state,condition,budget_ms,immediate):
        response=self.call({'action':'episode','state':state,'condition':condition,'budget_ms':budget_ms,'immediate':immediate})
        if not response.get('ok'):raise RuntimeError('Development worker episode failed: '+str(response))
        return response['result']

    def close(self):
        result=super().close()
        if not result.get('ok'):raise RuntimeError('Development worker shutdown failed: '+str(result))
        return result['result']


class ObservedPool:
    """Only untimed input-audit workers capture the actual selected QP pi."""
    def __init__(self,original):self.original=original;self.pi={}
    def __getattr__(self,name):return getattr(self.original,name)
    def solve(self,model,N,*args,**kwargs):
        answer=self.original.solve(model,N,*args,**kwargs)
        if 'multipliers' in answer:self.pi[N]=np.array(answer['multipliers'],dtype=np.float64,copy=True)
        return answer


def seed_contract(config,source,plan,selected_pi=None,require_owned_qp=False):
    """Per-request declaration, using only restored history and selected N."""
    policy=config['costate_policy'];N=plan.get('T');cold=source.get('previous_controls') is None
    minimum=config['n_min']
    seeded=(policy=='nonlinear' or policy=='qp_all' or policy=='qp_skip_minimum_cold' and not(cold and N==minimum)
            or policy=='qp_long' and isinstance(N,int) and N>minimum)
    actual=plan.get('initial_refinement_costates')
    known=isinstance(N,int) and N in range(config['n_min'],config['n_max']+1,config['horizon_step'])
    expected_policy='nonlinear_seed_adjoint' if policy=='nonlinear' else 'selected_qp_costates_prepared'
    if seeded:
        value=np.asarray(actual,dtype=float)
        valid=known and value.shape==(N,12) and np.isfinite(value).all() and plan.get('refinement_seed_policy')==expected_policy
        equal=None
        if policy!='nonlinear' and require_owned_qp:
            saved=np.asarray(selected_pi,dtype=float)
            equal=saved.shape==value.shape and saved.tobytes()==value.tobytes() and np.isfinite(saved).all()
            valid=valid and equal
    else:
        valid=known and 'initial_refinement_costates' not in plan and 'refinement_seed_policy' not in plan;equal=None
    return {'passed':bool(valid),'policy':policy,'cold':cold,'selected_horizon':N,'minimum':minimum,
            'seed_expected':bool(seeded),'owned_selected_qp_bitwise':None if equal is None else bool(equal)}


def worker():
    output=os.fdopen(os.dup(sys.stdout.fileno()),'w',buffering=1);os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc import run as physical
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot
    from types import SimpleNamespace
    active=None;plant=None;observer=None
    def options():return options_snapshot(active if hasattr(active,'refiners') else SimpleNamespace(refiners={30:active}))
    for line in sys.stdin:
        stop=False
        try:
            message=json.loads(line)
            if message['action']=='initialize':
                if active is not None:raise ValueError('Worker already initialized')
                verify_runtime('AVX',require_loaded=False)
                if not gc.isenabled() or len(os.sched_getaffinity(0))!=1:raise ValueError('Require normal GC and pinned CPU')
                active=instantiate(message['factory'],message['mode'],message['config'],Path(message['generated']))
                if message['observe']:
                    if message['mode'] not in ('full','paces'):raise ValueError('Only candidate input audits may observe QP pi')
                    observer=ObservedPool(active.pool);active.pool=observer
                plant=physical.physical.plant(Path(message['hop']))
                result=deepcopy(active.metadata)|{'worker_process_state':runtime_workers.process_state(),
                    'worker_runtime_attestation':verify_runtime('AVX',require_loaded=True),
                    'worker_dependency_sha256':digest(os.environ['FIXED_NMPC_DEPENDENCIES']),
                    'worker_pid':os.getpid(),'actual_options':options(),'declared_factory':message['factory'],
                    'declared_mode':message['mode'],'audit_observer_installed':observer is not None}
            elif message['action']=='request':
                source=message['source'];active.reset()
                active.previous=None if source['previous_controls'] is None else np.array(source['previous_controls'],dtype=float)
                if observer is not None:observer.pi={}
                plan=timer.timed_request(active,source['state'],source['elapsed_stages'])
                result={'record':plan,'selected_qp_costates':None if observer is None else observer.pi.get(plan.get('T')),
                    'scope':('Input-audit request only; observer work is not a physical performance observation' if observer is not None
                             else 'Uninstrumented offline same-input request; the timer excludes reset/restore and IPC')}
            elif message['action']=='episode':
                if observer is not None:raise ValueError('Instrumented audit workers cannot execute measured physical episodes')
                active.reset()
                result=physical.simulate(plant,lambda state,elapsed:timer.timed_request(active,state,elapsed),
                    np.asarray(message['state']),message['condition'],message['budget_ms'],immediate=message['immediate'])
            elif message['action']=='close':
                result={'process_state':runtime_workers.process_state(),'runtime_attestation':verify_runtime('AVX',require_loaded=True),
                    'dependency_sha256':digest(os.environ['FIXED_NMPC_DEPENDENCIES']),'actual_options':options()};stop=True
            else:raise ValueError('Unknown development worker action')
            reply={'ok':True,'result':physical.safe_json(result)}
        except Exception as exc:reply={'ok':False,'error':str(exc),'traceback':traceback.format_exc()}
        output.write(mechanism.canonical(reply)+'\n')
        if 'result' in locals():del result
        del reply,message
        if stop:break


def check_queue(state,plan,mode):
    """Reuse the existing fixed-arm branch distinction, retaining all tolerances."""
    from experiments.fixed_nmpc import run as physical
    from experiments.first_tick import run as timer
    from experiments.dispatch_latency.audit_policy import verify_nonlinear_queue
    if not timer.timing_valid(plan):raise ValueError('Incomplete wall/CPU/GC diagnostics')
    if plan['wall_minus_thread_cpu_ns']!=plan['wall_ns']-plan['thread_cpu_ns']:raise ValueError('CPU residual differs')
    if 'error' in plan:return
    if mode!=FIXED:
        verify_nonlinear_queue(state,plan);return
    checked=physical.validate_queue(state,plan)
    for name in ('queue','raw_queue','states','common_rollout_J','correction','raw_box_violation',
                 'raw_violating_motor_samples','material_raw_violating_motor_samples'):
        np.testing.assert_allclose(checked[name],plan[name],rtol=2e-11,atol=5e-10)
    if 'planner_time_price' in plan or plan['T']!=30:raise ValueError('Fixed anchor horizon/objective changed')
    for name in ('nominal_domain_error','predicted_ground','trajectory_defect'):
        if checked[name] is None or isinstance(checked[name],bool):
            if plan[name]!=checked[name]:raise ValueError('Fixed queue domain diagnostic differs')
        else:np.testing.assert_allclose(checked[name],plan[name],rtol=2e-11,atol=5e-10)
    residual=np.asarray(plan['residuals'],float)
    converged=bool(plan['status']==0 and np.isfinite(residual).all() and np.max(residual)<=physical.backend.TOL)
    if plan['status'] not in (0,2) or plan['iteration_limit']!=(plan['status']==2) or plan['converged']!=converged:
        raise ValueError('Fixed-anchor convergence contract changed')


def verify(hop,out):
    from experiments.fixed_nmpc import run as physical
    manifest=read(out/'manifest.json');f=physical.physical.plant(hop);count=requests=0;peak=0.
    for episode in frozen.archive_rows(out):
        plans=[p for p in episode['plans'] if p['delivery_status']!='busy'];cursor=0
        def replay(state,elapsed):
            nonlocal cursor,requests
            original=plans[cursor];cursor+=1;requests+=1
            np.testing.assert_allclose(state,original['state'],rtol=0,atol=2e-10)
            if elapsed!=original['elapsed_stages']:raise ValueError('Elapsed controller history differs')
            check_queue(state,original,episode['candidate'])
            return deepcopy(original)
        repeated=physical.simulate(f,replay,np.asarray(episode['x0']),episode['condition'],episode['budget_ms'],episode['kind']=='immediate')
        if cursor!=len(plans):raise ValueError('Unreplayed request')
        for key in ('states','motors','last_valid_state','endpoint_errors'):
            a,b=np.asarray(repeated[key],float),np.asarray(episode[key],float)
            np.testing.assert_allclose(a,b,rtol=0,atol=2e-10,equal_nan=True)
            if a.size and np.isfinite(a).any():peak=max(peak,float(np.nanmax(np.abs(a-b))))
        for key in ('installed','exit','elapsed_ticks','completed','endpoint_capture','success','applied_violating_motor_samples','invalid_requests','cost_is_full_duration'):
            if repeated[key]!=episode[key]:raise ValueError('Physical outcome differs: '+key)
        for key in ('observed_cost','observed_stage_cost','selection_cost'):
            if episode[key] is None:
                if repeated[key] is not None:raise ValueError('Censored cost differs')
            else:np.testing.assert_allclose(repeated[key],episode[key],rtol=2e-13,atol=2e-8)
        if [p['delivery_status'] for p in repeated['plans']]!=[p['delivery_status'] for p in episode['plans']]:raise ValueError('Delivery history differs')
        count+=1
    if count!=manifest['episodes']:raise ValueError('Not every archived episode was replayed')
    value={'verified':True,'complete':count==manifest['expected_episodes'],'episodes':count,'requests':requests,
           'maximum_state_difference':peak,'manifest_sha256':digest(out/'manifest.json')}
    write(out/'verification.json',value);return value


def input_audit(out,items):
    from experiments.dispatch_latency.audit_policy import acceptance,verify_nonlinear_queue
    samples,_=fixtures(out/'mechanism')
    rows=mechanism.probe.read_gzip(out/'input_audit.jsonl.gz');seen=set();details=defaultdict(list)
    for row in rows:
        key=(row['candidate'],row['fixture'])
        if key in seen or row['candidate'] not in items or row['input_sha256']!=samples[row['fixture']]['restored_input_sha256']:
            raise ValueError('Input audit census or restored input changed')
        seen.add(key)
        full,screen=(mechanism.record(row[mode]) for mode in ('full','paces'))
        comparison=mechanism.complete_comparison(full,screen,full_reference=True)
        quality={};replays={};seeds={}
        source_quality=acceptance(samples[row['fixture']]['source_plan'])
        for mode,plan in (('full',full),('paces',screen)):
            try:quality[mode]=acceptance(plan)
            except Exception as exc:quality[mode]={'contract_passed':False,'error':str(exc)}
            try:verify_nonlinear_queue(samples[row['fixture']]['source_plan']['state'],plan);replays[mode]=True
            except Exception:replays[mode]=False
            seeds[mode]=seed_contract(items[row['candidate']]['config'],samples[row['fixture']]['source_plan'],plan,
                row[mode].get('result',{}).get('selected_qp_costates'),require_owned_qp=True)
        details[row['candidate']].append({'fixture':row['fixture'],'comparison':comparison,'quality':quality,
            'source_quality':source_quality,'queue_replay':replays,'seed_contract':seeds})
    summary={name:{'observations':len(details[name]),'complete':{(name,i) for i in range(96)}.issubset(seen),
        'full_paces_bitwise':all(r['comparison']['bitwise'] for r in details[name]),
        'original_contracts':all(v['contract_passed'] for r in details[name] for v in r['quality'].values()),
        'source_kkt_convergence_preserved':all(not r['source_quality']['native_kkt_converged'] or
            all(v.get('native_kkt_converged') is True for v in r['quality'].values()) for r in details[name]),
        'independent_queue_replay':all(v for r in details[name] for v in r['queue_replay'].values()),
        'request_specific_seed_contract':all(v['passed'] for r in details[name] for v in r['seed_contract'].values()),
        'same_full_paces_trigger':all(r['seed_contract']['full']['seed_expected']==r['seed_contract']['paces']['seed_expected'] for r in details[name])} for name in items}
    return summary,dict(details)


def summarize(out):
    from experiments.shared_face import design
    out=Path(out);reg,done,manifest=(read(out/name) for name in ('registration.json','completion.json','manifest.json'))
    if done['registration_sha256']!=digest(out/'registration.json') or manifest['registration_sha256']!=digest(out/'registration.json'):
        raise ValueError('Development registration changed')
    required={'manifest.json','setup.json','close_metadata.json','audit_setup.json','audit_close.json','input_audit.jsonl.gz',
              'verification.json','worker_logs.json','candidate_registry.json'}|{r['file'] for r in manifest['archives']}
    if not required.issubset(done['files']):raise ValueError('Incomplete development evidence binding')
    for name,expected in done['files'].items():
        if digest(out/name)!=expected:raise ValueError('Development evidence changed: '+name)
    for name,expected in reg['mechanism_files'].items():
        if digest(out/'mechanism'/name)!=expected:raise ValueError('Bound mechanism evidence changed: '+name)
    items=validate_registry(read(out/'candidate_registry.json'))
    if items!=reg['candidates']:raise ValueError('Registry differs from registration')
    inputs=read(ROOT/'experiments/shared_face/inputs.json');design.validate_frozen(inputs)
    names=tuple(sorted(items))+(PREVIOUS,FIXED);tasks=frozen.schedule(inputs,names)
    if reg['schedule']!=tasks:raise ValueError('Original eight-start schedule changed')
    replay=read(out/'verification.json')
    if replay['manifest_sha256']!=digest(out/'manifest.json'):raise ValueError('Replay binding changed')
    episodes=list(frozen.archive_rows(out))
    if len(episodes)>len(tasks) or any(any(row.get(k)!=v for k,v in task.items()) for row,task in zip(episodes,tasks)):
        raise ValueError('Raw development task/order mismatch')
    groups=defaultdict(list)
    for row in episodes:groups[(row['candidate'],row['kind'],row['phase'],row['budget_ms'])].append(row)
    metrics={(name,*key):frozen.group_metrics(groups[(name,*key)],key[0]) for name in names for key in frozen.GROUPS}
    setup,closed=read(out/'setup.json'),read(out/'close_metadata.json')
    worker_checks=frozen.verify_workers(setup,closed,names,reg['runtime'],reg['affinity'])
    audit_setup,audit_closed=read(out/'audit_setup.json'),read(out/'audit_close.json')
    audit_names=[mode+'/'+name for name in sorted(items) for mode in ('full','paces')]
    audit_workers=frozen.verify_workers(audit_setup,audit_closed,audit_names,reg['runtime'],reg['affinity'])
    reference=read(out/'mechanism/metadata.json')['timed/historical_shared_face']['result']['options']
    option_checks=native_option_checks(setup,closed,audit_setup,audit_closed,reference,items)
    audited,details=input_audit(out,items)
    common={'complete_run':done['run_completed'] and manifest['run_completed'] and len(episodes)==len(tasks)==manifest['episodes'],
       'sources_unchanged':done['sources_unchanged'] and reg['engineering_sources']==sources(items) and all(digest(ROOT/n)==h for n,h in reg['sources'].items()),
       'inputs_unchanged':digest(ROOT/'experiments/shared_face/inputs.json')==reg['inputs_sha256'],
       'runtime_unchanged':done['runtime_unchanged'],'worker_environment':all(worker_checks.values()) and len(worker_checks)==len(names),
       'audit_environment':all(audit_workers.values()) and len(audit_workers)==len(audit_names),
       'native_options_unchanged':all(option_checks.values()),
       'observer_only_in_input_audit':all(v.get('audit_observer_installed') is False for v in setup.values()) and
            all(v.get('audit_observer_installed') is True for v in audit_setup.values()),
       'physical_replay':replay['verified'] and replay['episodes']==len(episodes),
       'execution_completed_without_exception':done.get('error') is None and not done.get('close_errors')}
    candidates={}
    for name,item in items.items():
        quality=dict(common)|{'audit_'+k:(v==96 if k=='observations' else v) for k,v in audited[name].items()};cost={};latency={};detail=[]
        for kind,phase,budget in frozen.GROUPS:
            key=(kind,phase,budget);new=metrics[(name,*key)];old=metrics[(PREVIOUS,*key)];fixed=metrics[(FIXED,*key)]
            label=f'{kind}_{phase}_{budget}'
            quality[label+'_census']=new['episodes']==16 and new['requests']==320 and new['complete']
            quality[label+'_safety']=new['raw_violation_counts_known'] and new['exits']==new['invalid_requests']==new['applied_violations']==new['raw_violations']==0
            quality[label+'_original_contracts']=new['contracts_passed']==320
            quality[label+'_complete_valid_timing']=new['timing_valid_requests']==old['timing_valid_requests']==320
            quality[label+'_success_noninferior']=new['successes']>=old['successes']
            quality[label+'_kkt_noninferior']=new['native_converged']>=old['native_converged']
            quality[label+'_delivery_noninferior']=new['on_time']>=old['on_time']
            quality[label+'_request_specific_seed_contract']=all(seed_contract(item['config'],p,p)['passed']
                for ep in groups[(name,*key)] for p in ep['plans'] if p['delivery_status']!='busy')
            if kind=='measured':
                cost[label+'_cost_nonincreasing']=bool(new['total_cost'] is not None and old['total_cost'] is not None and new['total_cost']<=old['total_cost']+1e-10*max(1.,abs(old['total_cost'])))
                latency[label+'_p95_nonincreasing']=new['p95_ms'] is not None and old['p95_ms'] is not None and new['p95_ms']<=old['p95_ms']
                latency[label+'_first_tick_all']=new['first_tick']==16
            detail.append({'kind':kind,'phase':phase,'budget_ms':budget,'candidate':new,'previous_paces':old,'fixed_refined':fixed})
        candidates[name]={'declaration':item,'quality_gates':quality,'cost_gates':cost,'latency_gates':latency,
            'development_gates_passed':bool(all((quality|cost|latency).values())),'groups':detail}
    from experiments.cpu_latency.engineering.report import write_compressed
    result={'schema':1,'role':'explicit_candidate_closed_loop_development','registration_sha256':digest(out/'registration.json'),
       'summary_source_sha256':digest(__file__),'common_gates':common,'worker_checks':worker_checks,'audit_worker_checks':audit_workers,
       'native_option_checks':option_checks,
       'episodes':len(episodes),'expected_episodes':len(tasks),'candidates':candidates,
       'development_passed':[name for name,row in candidates.items() if row['development_gates_passed']],
       'selected_candidate_id':None,'selection_performed':False,'formal_admission_performed':False,
       'error':done.get('error'),'audit_diagnostics':write_compressed(out/'audit_diagnostics.json.gz',details),
       'scope':'Original eight starts only. A registry is declared before measurement; all outcomes retained. No automatic winner or formal admission, even if development gates pass.'}
    write(out/'summary.json',result);return result


def run(args):
    from experiments.shared_face import design
    if args.out.exists() or args.generated.exists():raise FileExistsError('Use fresh development output/generated trees')
    if len(os.sched_getaffinity(0))!=1 or not gc.isenabled():raise ValueError('Require one pinned CPU and normal GC')
    items=validate_registry(read(args.candidates));ms=read(args.mechanism/'summary.json');mc=read(args.mechanism/'completion.json')
    if not mc['run_completed'] or ms['registration_sha256']!=digest(args.mechanism/'registration.json') or mc['registration_sha256']!=ms['registration_sha256']:
        raise ValueError('Bind a completed mechanism campaign, not a partial or unrelated result')
    for name,expected in mc['files'].items():
        if digest(args.mechanism/name)!=expected:raise ValueError('Mechanism evidence changed')
    if not all(ms['common_checks'][key] for key in ('sources_unchanged','runtime_and_inputs_unchanged','registered_workers','registered_cpu')):
        raise ValueError('Mechanism runtime/source provenance failed')
    samples,fixture_evidence=fixtures(args.mechanism)
    numeric=mechanism.probe.snapshot_sources(args.mechanism/'registration.json');extra=sources(items)
    runtime=runtime_workers.runtime_provenance(args.runtimes);spec=runtime['specification']['current']
    inputs=read(ROOT/'experiments/shared_face/inputs.json');design.validate_frozen(inputs)
    names=tuple(sorted(items))+(PREVIOUS,FIXED);tasks=frozen.schedule(inputs,names)
    args.out.mkdir(parents=True);args.generated.mkdir(parents=True)
    shutil.copytree(args.mechanism,args.out/'mechanism',copy_function=shutil.copyfile)
    (args.out/'candidate_registry.json').write_bytes(args.candidates.read_bytes())
    mechanism_files={str(p.relative_to(args.out/'mechanism')):digest(p) for p in (args.out/'mechanism').rglob('*') if p.is_file()}
    reg={'schema':1,'role':'explicit_candidate_closed_loop_development','candidates':items,'sources':numeric,'engineering_sources':extra,
        'mechanism_files':mechanism_files,'fixture_evidence':fixture_evidence,
        'inputs_sha256':digest(ROOT/'experiments/shared_face/inputs.json'),'schedule':tasks,
        'expected_episodes':len(tasks),'runtime':runtime,'affinity':sorted(os.sched_getaffinity(0)),
        'criteria_sha256':digest(HERE/'costate_development_protocol.md'),'created_unix_ns':time.time_ns(),
        'selected_candidate_id':None,'selection_performed':False}
    write(args.out/'registration.json',reg)
    active={};setup={};closed={};audit_setup={};audit_closed={};archives=[];stream=None;error=None;close_errors={};completed=False
    for file,value in (('setup.json',setup),('audit_setup.json',audit_setup),('close_metadata.json',closed),('audit_close.json',audit_closed)):write(args.out/file,value)
    mechanism.probe.write_gzip(args.out/'input_audit.jsonl.gz',[])
    try:
        samples,_=fixtures(args.out/'mechanism')
        with gzip.open(args.out/'input_audit.jsonl.gz','wt',compresslevel=6) as audit_stream:
            for name,item in items.items():
                pair={}
                for mode in ('full','paces'):
                    label='audit/'+mode+'/'+name
                    active[label]=Worker(spec,args.generated/label,item['factory'],item['config'],mode,args.hop,observe=True)
                    pair[mode]=active[label];audit_setup[mode+'/'+name]=active[label].metadata
                    write(args.out/'audit_setup.json',audit_setup)
                for i,sample in enumerate(samples):
                    replies={mode:pair[mode].request(sample['source_plan']) for mode in ('full','paces')}
                    audit_stream.write(mechanism.canonical({'candidate':name,'fixture':i,'input_sha256':sample['restored_input_sha256'],**replies})+'\n');audit_stream.flush()
                for mode in ('full','paces'):
                    label='audit/'+mode+'/'+name;audit_closed[mode+'/'+name]=active[label].close();del active[label]
                write(args.out/'audit_close.json',audit_closed)
        # Build every physical arm before any episode; no within-episode IPC.
        for name in names:
            item=items[name] if name in items else next(iter(items.values()))
            mode='paces' if name in items else name
            active[name]=Worker(spec,args.generated/'physical'/name,item['factory'],item['config'],mode,args.hop)
            setup[name]=active[name].metadata;write(args.out/'setup.json',setup)
        for i,task in enumerate(tasks):
            if i%8==0:
                if stream is not None:stream.close();archives[-1]['sha256']=digest(args.out/archives[-1]['file'])
                file=f'episodes-{i//8:03d}.jsonl.gz';archives.append({'file':file,'episodes':0});stream=gzip.open(args.out/file,'wt',compresslevel=6)
            episode=active[task['candidate']].episode(task['x0'],task['condition'],task['budget_ms'],task['kind']=='immediate')
            episode.update(task);stream.write(mechanism.canonical(episode)+'\n');stream.flush();archives[-1]['episodes']+=1
            if (i+1)%16==0:print(f'explicit candidate development: {i+1}/{len(tasks)} episodes',flush=True)
        completed=True
    except Exception as exc:error={'error':str(exc),'traceback':traceback.format_exc()};write(args.out/'execution_failure.json',error)
    finally:
        for name,client in active.items():
            try:
                result=client.close()
                if name.startswith('audit/'):audit_closed[name[6:]]=result
                else:closed[name]=result
            except Exception as exc:close_errors[name]={'error':str(exc),'traceback':traceback.format_exc()}
        write(args.out/'audit_close.json',audit_closed);write(args.out/'close_metadata.json',closed)
        if stream is not None:stream.close();archives[-1]['sha256']=digest(args.out/archives[-1]['file'])
        try:runtime_same=runtime_workers.runtime_provenance(args.runtimes)==runtime
        except Exception as exc:runtime_same=False;close_errors['runtime']={'error':str(exc)}
        source_same=all((ROOT/n).is_file() and digest(ROOT/n)==h for n,h in (numeric|extra).items())
        manifest={'schema':1,'archives':archives,'episodes':sum(r['episodes'] for r in archives),'expected_episodes':len(tasks),
            'registration_sha256':digest(args.out/'registration.json'),'run_completed':completed,'sources_unchanged':source_same,'runtime_unchanged':runtime_same}
        write(args.out/'manifest.json',manifest)
    try:verify(args.hop,args.out)
    except Exception as exc:write(args.out/'verification.json',{'verified':False,'episodes':None,'error':str(exc),
        'traceback':traceback.format_exc(),'manifest_sha256':digest(args.out/'manifest.json')})
    logs={}
    for path in args.generated.rglob('*.log'):
        target=args.out/'worker_logs'/path.relative_to(args.generated);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        logs[str(target.relative_to(args.out))]=digest(target)
    write(args.out/'worker_logs.json',{'files':logs})
    files=['manifest.json','setup.json','close_metadata.json','audit_setup.json','audit_close.json','input_audit.jsonl.gz',
           'verification.json','worker_logs.json','candidate_registry.json']+[r['file'] for r in archives]+list(logs)
    if (args.out/'execution_failure.json').exists():files.append('execution_failure.json')
    write(args.out/'completion.json',{'registration_sha256':digest(args.out/'registration.json'),'run_completed':completed,'error':error,
        'close_errors':close_errors,'sources_unchanged':source_same,'runtime_unchanged':runtime_same,'files':{n:digest(args.out/n) for n in files}})
    result=summarize(args.out)
    print(json.dumps({'common_gates':result['common_gates'],'development_passed':result['development_passed'],'selected_candidate_id':None},indent=2))
    if not all(result['common_gates'].values()):raise SystemExit(2)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true');parser.add_argument('--summarize',type=Path)
    for key in ('candidates','mechanism','runtimes','hop','out','generated'):parser.add_argument('--'+key,type=Path)
    args=parser.parse_args()
    if args.worker:worker()
    elif args.summarize:summarize(args.summarize)
    else:
        if any(getattr(args,k) is None for k in ('candidates','mechanism','runtimes','hop','out','generated')):
            parser.error('Supply explicit --candidates --mechanism --runtimes --hop --out --generated')
        run(args)


if __name__=='__main__':main()
