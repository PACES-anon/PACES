"""Seven-arm development mechanism diagnosis; no candidate admission or selection."""
import argparse
from collections import Counter,defaultdict
import gc
import gzip
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

from . import probe

ROOT=probe.ROOT
HERE=Path(__file__).resolve().parent
COUNT=96
PASSES=2
BASELINE='historical_shared_face'
LEGACY='legacy_qp_all'
PREPARED='prepared_qp_all'
ARMS=(BASELINE,LEGACY,PREPARED,'prepared_qp_skip_minimum_cold','prepared_qp_long',
      'nonlinear_zero','nonlinear_feedback')
PREFLIGHT=('nonlinear_zero','nonlinear_feedback')
canonical,value_hash,digest,read,write=probe.canonical,probe.value_hash,probe.digest,probe.read,probe.write


def catalog():
    from experiments.algorithm_latency import controller
    from . import costate_variants
    base=controller.candidates()['free3_face3_pi1_zero']
    result={BASELINE:{'factory':'historical','config':controller.PREVIOUS_CONFIG},
            LEGACY:{'factory':'legacy','config':base}}
    for name,policy,tail in ((PREPARED,'qp_all','zero'),
            ('prepared_qp_skip_minimum_cold','qp_skip_minimum_cold','zero'),
            ('prepared_qp_long','qp_long','zero'),('nonlinear_zero','nonlinear','zero'),
            ('nonlinear_feedback','nonlinear','feedback')):
        result[name]={'factory':'variant','config':costate_variants.configuration(base|{'costate_policy':policy,'nominal_tail':tail})}
    return {name:result[name] for name in ARMS}


def schedule(count=COUNT):
    result=[]
    for phase in (1,2):
        for i in (range(count) if phase==1 else reversed(range(count))):
            shift=i%len(ARMS);order=ARMS[shift:]+ARMS[:shift]
            if phase==2:order=order[::-1]
            result.append({'pass':phase,'fixture':i,'arms':list(order)})
    return result


def sources():
    names=('costate_mechanism.py','costate_mechanism_protocol.md','costate_variants.py','nonlinear_costate.py')
    return probe.engineering_sources()|{str((HERE/name).relative_to(ROOT)):digest(HERE/name) for name in names}


def load_fixtures(path):
    path=Path(path);directory=path if path.is_dir() else path.parent
    archive=directory/'fixtures.jsonl.gz' if path.is_dir() else path
    registration=read(directory/'registration.json');completion=read(directory/'completion.json')
    if archive.name!='fixtures.jsonl.gz' or digest(archive)!=completion['files']['fixtures.jsonl.gz']:
        raise ValueError('Use the complete registered aligned-probe fixture archive')
    if completion['registration_sha256']!=digest(directory/'registration.json'):
        raise ValueError('Aligned-probe fixture registration changed')
    samples=probe.read_gzip(archive)
    starts={r['start_id'] for r in read(ROOT/'experiments/shared_face/inputs.json')['starts'] if r['cohort']=='development'}
    expected={(start,condition,cycle) for start in starts for condition in ('nominal','gust') for cycle in probe.CYCLES}
    identities=[(s['start_id'],s['condition'],s['cycle']) for s in samples]
    if len(samples)!=COUNT or len(set(identities))!=COUNT or set(identities)!=expected or any(s['cohort']!='development' for s in samples):
        raise ValueError('Exactly the original 96 complete development inputs are required')
    for i,sample in enumerate(samples):
        if value_hash(sample)!=registration['fixtures'][i]['complete_sample_sha256']:
            raise ValueError('Aligned fixture bytes or ordering changed')
        if value_hash({k:sample['source_plan'][k] for k in ('state','previous_controls','elapsed_stages')})!=sample['restored_input_sha256']:
            raise ValueError('Complete restored controller input changed')
    numeric=probe.snapshot_sources(directory/'registration.json')
    if len(numeric)!=160:raise ValueError('The existing 160 numerical sources must remain frozen')
    evidence={'directory':str(directory.resolve()),'archive_sha256':digest(archive),
        'registration_sha256':digest(directory/'registration.json'),'completion_sha256':digest(directory/'completion.json'),
        'labels':COUNT,'distinct_complete_inputs':len({s['restored_input_sha256'] for s in samples}),
        'starts':8,'conditions':2,'cycles':list(probe.CYCLES),'scope':'Original development only; no retained fixture can enter'}
    return samples,numeric,evidence,directory


def construct(arm,mode,generated):
    item=catalog()[arm]
    if mode not in ('paces','full'):raise ValueError('Mechanism workers use PACES or independent Full only')
    if item['factory']=='historical':
        from experiments.shared_face.controller import make_controller
    elif item['factory']=='legacy':
        from experiments.algorithm_latency.controller import make_controller
    else:
        from .costate_variants import make_controller
    return make_controller(mode,item['config'],generated)


class Client(probe.Client):
    def __init__(self,spec,generated,arm,mode,preflight=False):
        environment=os.environ.copy()|spec['env']
        environment['PYTHONPATH']=str(ROOT)+os.pathsep+environment.get('PYTHONPATH','')
        for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):environment[key]='1'
        generated.mkdir(parents=True,exist_ok=True)
        self.log=(generated/'worker.log').open('w')
        self.process=subprocess.Popen([spec['python'],'-u','-m',__package__+'.costate_mechanism','--worker'],
            cwd=ROOT,env=environment,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        self.metadata=self.call({'action':'initialize','arm':arm,'mode':mode,'preflight':preflight,'generated':str(generated)})


class ObservedKernel:
    """Only preflight workers wrap the actual seed initializer; never timed arms."""
    def __init__(self,original,horizon):self.original=original;self.horizon=horizon;self.rows=[]
    def __getattr__(self,name):return getattr(self.original,name)
    def evaluate(self,states,controls):
        import numpy as np
        value=self.original.evaluate(states,controls)
        self.rows.append({'N':self.horizon,'states':np.array(states,copy=True),
                          'controls':np.array(controls,copy=True),'costates':np.array(value,copy=True)})
        return value


def nonlinear_preflight(active,record,observed):
    """Independent full Jacobians after the observed request; no timing claim."""
    import numpy as np
    from experiments.fixed_nmpc import backend
    details=[]
    for observer in observed:
        for row in observer.rows:
            X,U,pi=row['states'],row['controls'],row['costates'];N=row['N']
            A,_,_=active.native.linearize(X,U)
            residual=np.empty((N,12),dtype=float)
            for k in range(1,N):residual[k-1]=active.native.case.q*(X[k]-backend.GOAL)+A[k].T@pi[k]-pi[k-1]
            residual[-1]=active.native.case.qf*(X[N]-backend.GOAL)-pi[N-1]
            actual=record.get('initial_refinement_costates')
            same=actual is not None and np.asarray(actual,dtype=np.float64).shape==pi.shape and np.asarray(actual,dtype=np.float64).tobytes()==pi.tobytes()
            finite=bool(np.isfinite(residual).all())
            details.append(row|{'state_stationarity_residual':residual,
                'maximum_absolute_residual':float(np.max(np.abs(residual))) if finite else None,
                'actual_costates_bitwise':same,'actual_selected_horizon':record.get('T'),
                'passed':bool(finite and np.max(np.abs(residual))<=backend.TOL and same and record.get('T')==N)})
    return {'observed_initializations':details,'passed':bool(len(details)==1 and details[0]['passed']),
        'scope':'Captured actual nonlinear initial X/U/pi; independent native.linearize full Jacobians outside request timing. State stationarity only, not input stationarity or a nonlinear optimum.',
        'absolute_tolerance':backend.TOL}


def worker():
    output=os.fdopen(os.dup(sys.stdout.fileno()),'w',buffering=1)
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    import numpy as np
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc.run import safe_json
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot,solver_stats
    active=None;observed=[];preflight=False
    for line in sys.stdin:
        stop=False
        try:
            message=json.loads(line)
            if message['action']=='initialize':
                if active is not None:raise ValueError('Worker already initialized')
                if not gc.isenabled() or len(os.sched_getaffinity(0))!=1:raise ValueError('Require normal GC and one pinned CPU')
                verify_runtime('AVX',require_loaded=False)
                arm=message['arm'];preflight=message['preflight']
                active=construct(arm,message['mode'],Path(message['generated']))
                if preflight:
                    if arm not in PREFLIGHT or message['mode']!='full':raise ValueError('Only independent nonlinear Full preflight may install an observer')
                    for N,refiner in active.refiners.items():
                        original=refiner.io.kernel
                        if original is None:raise ValueError('Nonlinear preflight lacks the actual adjoint initializer')
                        observer=ObservedKernel(original,N);refiner.io.kernel=observer;observed.append(observer)
                result={'metadata':active.metadata,'options':options_snapshot(active),
                    'runtime':verify_runtime('AVX',require_loaded=True),'config_sha256':value_hash(catalog()[arm]['config']),
                    'factory':catalog()[arm]['factory'],'arm':arm,'mode':message['mode'],'preflight':preflight,
                    'observer_installed':bool(observed),'affinity':sorted(os.sched_getaffinity(0)),
                    'gc_enabled':gc.isenabled(),'gc_threshold':gc.get_threshold(),
                    'threads':{k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}}
            elif message['action']=='request':
                source=message['source'];active.reset()
                active.previous=None if source['previous_controls'] is None else np.array(source['previous_controls'],dtype=float)
                for observer in observed:observer.rows=[]
                record=timer.timed_request(active,source['state'],source['elapsed_stages'])
                try:stats=solver_stats(active,record,safe_json)
                except Exception as exc:stats={'complete_inner_work':False,'error':str(exc),'traceback':traceback.format_exc()}
                result={'record':record,'stats':stats}
                if preflight:
                    try:result['nonlinear_preflight']=nonlinear_preflight(active,record,observed)
                    except Exception as exc:result['nonlinear_preflight']={'passed':False,'error':str(exc),'traceback':traceback.format_exc()}
            elif message['action']=='close':
                result={'runtime':verify_runtime('AVX',require_loaded=True),'options':options_snapshot(active),
                    'gc_enabled':gc.isenabled(),'gc_threshold':gc.get_threshold(),'affinity':sorted(os.sched_getaffinity(0))};stop=True
            else:raise ValueError('Unknown mechanism action')
            reply={'ok':True,'result':safe_json(result)}
        except Exception as exc:reply={'ok':False,'error':str(exc),'traceback':traceback.format_exc()}
        output.write(canonical(reply)+'\n')
        if 'result' in locals():del result
        del reply,message
        if stop:break


def record(reply):return reply.get('result',{}).get('record',{'error':reply.get('error','missing worker response')})


def complete_comparison(left,right,*,full_reference=False):
    from experiments.execution_tail import audit
    try:
        compared=audit.compare(left,right,full_reference=full_reference)
        extra={name:audit.numeric_difference(left.get(name),right.get(name)) for name in ('residuals','initial_controls')}
        pi='initial_refinement_costates'
        if pi in left or pi in right:
            extra[pi]=audit.numeric_difference(left.get(pi),right.get(pi))
        else:extra[pi]={'bitwise':True,'finite':True,'absent_in_both':True}
        available={name:audit.numeric_difference(left[name],right[name])
                   for name in audit.FIELDS+('residuals','initial_controls',pi)
                   if name in left and name in right}
        return {'complete':compared,'additional_arrays':extra,
            'available_numerical_arrays':available,
            'available_arrays_bitwise':bool(available) and all(v['bitwise'] and v['finite'] for v in available.values()),
            'available_scope':'All jointly returned arrays, also on failure; not a successful complete-output identity assertion',
            'bitwise':bool(compared.get('bitwise') and all(v['bitwise'] and v['finite'] for v in extra.values()))}
    except Exception as exc:return {'bitwise':False,'error':str(exc),'traceback':traceback.format_exc()}


def groups(rows):
    from experiments.cpu_latency.engineering.report import stats
    result=[]
    for phase in (1,2):
        for population in ('all','cold','warm'):
            values=[r for r in rows if r['pass']==phase and (population=='all' or (r['cycle']==0)==(population=='cold'))]
            fields={key:stats(r.get(key) for r in values) for key in ('wall_ms','cpu_ms','refine_ms','search_ms','initialize_ms','solve_ms',
                                                                   'costate_prepare_ms','costate_initialize_ms','hpipm_iterations','refinement_qps')}
            result.append({'pass':phase,'population':population,'requests':len(values),**fields,
                'above_5_ms':sum(r['wall_ms'] is not None and r['wall_ms']>5 for r in values),
                'complete_timing':bool(values) and all(r['timing_valid'] for r in values),
                'inner_work_known':sum(r['inner_work_complete'] for r in values),
                'complete_bound_work':sum(r['bound_work'].get('all_work_known',False) for r in values),
                'scope':'Every submitted request retained; unknown fields retain coverage, no filtered timing population'})
    return result


def summarize(out):
    from experiments.execution_tail import audit
    from experiments.dispatch_latency.audit_policy import acceptance,verify_nonlinear_queue
    from experiments.first_tick.run import timing_valid
    from experiments.shared_face.engineering.probe import bound_work
    from experiments.cpu_latency.engineering.report import write_compressed
    out=Path(out);registration,done=read(out/'registration.json'),read(out/'completion.json')
    if done['registration_sha256']!=digest(out/'registration.json'):raise ValueError('Mechanism registration changed')
    required={'fixtures.jsonl.gz','fixture_registration.json','fixture_completion.json','metadata.json',
              'preflight.jsonl.gz','observations.jsonl.gz','full_audit.jsonl.gz',
              'runtime_specification.json','runtime_manifest.json','dependency_manifest.json','worker_logs.json'}
    if not required.issubset(done['files']):raise ValueError('Incomplete mechanism evidence binding')
    for name,expected in done['files'].items():
        if digest(out/name)!=expected:raise ValueError('Mechanism artifact changed: '+name)
    logs=read(out/'worker_logs.json')
    for name,expected in logs['files'].items():
        if digest(out/name)!=expected:raise ValueError('Mechanism worker log changed: '+name)
    for key,value in registration['runtime_inputs'].items():
        if digest(out/value['archived_file'])!=value['sha256']:raise ValueError('Archived runtime differs from registration: '+key)
    source=registration['source']
    for name,key in (('fixtures.jsonl.gz','archive_sha256'),('fixture_registration.json','registration_sha256'),('fixture_completion.json','completion_sha256')):
        if digest(out/name)!=source[key]:raise ValueError('Archived fixture source binding changed')
    samples=probe.read_gzip(out/'fixtures.jsonl.gz');entries=registration['fixtures']
    if len(samples)!=COUNT or len(entries)!=COUNT:raise ValueError('Missing fixture registration')
    for i,s in enumerate(samples):
        if value_hash(s)!=entries[i]['complete_sample_sha256'] or value_hash({k:s['source_plan'][k] for k in ('state','previous_controls','elapsed_stages')})!=s['restored_input_sha256']:
            raise ValueError('Complete mechanism fixture changed')
    full={};preflight=probe.read_gzip(out/'preflight.jsonl.gz')
    for row in probe.read_gzip(out/'full_audit.jsonl.gz'):
        key=(row['arm'],row['fixture'])
        if key in full or row['arm'] not in ARMS or row['input_sha256']!=samples[row['fixture']]['restored_input_sha256']:
            raise ValueError('Full observation census/input changed')
        full[key]=row['output']
    values=defaultdict(list);diagnostics=defaultdict(list);hashes=defaultdict(dict);observed=[];prepared=[];seen=set()
    def quality(plan):
        try:return acceptance(plan)
        except Exception as exc:return {'contract_passed':False,'native_kkt_converged':False,'diagnostic_error':str(exc)}
    for row in probe.read_gzip(out/'observations.jsonl.gz'):
        key=(row['pass'],row['fixture'])
        if key in seen or set(row['outputs'])!=set(ARMS):raise ValueError('Duplicate or wrong timed arm census')
        seen.add(key);observed.append({k:row[k] for k in ('pass','fixture','arms')})
        sample=samples[row['fixture']];source=sample['source_plan']
        if row['input_sha256']!=sample['restored_input_sha256']:raise ValueError('Timed input changed')
        old=record(row['outputs'][BASELINE]);old_quality=quality(old)
        identity=complete_comparison(record(row['outputs'][LEGACY]),record(row['outputs'][PREPARED]))
        prepared.append({'pass':row['pass'],'fixture':row['fixture'],**identity})
        for arm,reply in row['outputs'].items():
            plan=record(reply);valid=quality(plan);replayed=True;replay_error=None
            try:verify_nonlinear_queue(source['state'],plan)
            except Exception as exc:replayed=False;replay_error=str(exc)
            complete=complete_comparison(record(full.get((arm,row['fixture']),{})),plan,full_reference=True)
            source_replay=complete_comparison(source,plan) if arm==BASELINE else None
            old_new=complete_comparison(old,plan)
            hashes[(arm,row['fixture'])][row['pass']]=audit.output_hash(plan)
            wall=plan.get('wall_ns');valid_time=bool(timing_valid(plan) and isinstance(wall,(int,float)) and wall>=0)
            stats=reply.get('result',{}).get('stats',{})
            item={'pass':row['pass'],'fixture':row['fixture'],'case_id':sample['case_id'],'cycle':sample['cycle'],
                'wall_ms':wall*1e-6 if valid_time else None,'cpu_ms':plan.get('thread_cpu_ns',0)*1e-6 if valid_time else None,
                'timing_valid':valid_time,'quality':valid,'independent_queue_replay':replayed,'queue_replay_error':replay_error,
                'full_bitwise':complete['bitwise'],'source_replay_bitwise':None if source_replay is None else source_replay['bitwise'],
                'old_new_bitwise':old_new['bitwise'],'old_horizon':old.get('T'),'new_horizon':plan.get('T'),
                'lost_convergence':old_quality['native_kkt_converged'] and not valid['native_kkt_converged'],
                'new_invalid':old_quality['contract_passed'] and not valid['contract_passed'],
                'bound_work':bound_work(plan),'refinement_attempts':plan.get('refinement_attempts'),
                'refinement_qps':plan.get('refinement_qps'),'inner_work_complete':stats.get('complete_inner_work',False),
                'hpipm_iterations':stats.get('hpipm_iterations'),'solver_stats':stats,
                'rpc_roundtrip_ns':reply.get('roundtrip_ns'),'error':plan.get('error')}
            for label,container,field in (('refine_ms','policy_component_ns','refine'),('search_ms','policy_component_ns','search'),
                                          ('initialize_ms','component_ns','initialize'),('solve_ms','component_ns','solve')):
                number=plan.get(container,{}).get(field);item[label]=None if number is None else number*1e-6
            for field in ('costate_prepare','costate_initialize'):
                number=plan.get(field+'_ns');item[field+'_ms']=None if number is None else number*1e-6
            values[arm].append(item)
            diagnostics[arm].append({'pass':row['pass'],'fixture':row['fixture'],'full':complete,'old_new':old_new,'source_replay':source_replay})
    metadata=read(out/'metadata.json');worker_checks=probe.metadata_checks(metadata,done['worker_closes'],registration['worker_configs'])
    expected_workers=set(registration['worker_configs'])
    expected_preflight={(arm,i) for arm in PREFLIGHT for i in range(COUNT)}
    pre_keys=[(r['arm'],r['fixture']) for r in preflight]
    pre_valid=all(r['input_sha256']==samples[r['fixture']]['restored_input_sha256'] and r['output'].get('ok') and
        r['output'].get('result',{}).get('nonlinear_preflight',{}).get('passed') for r in preflight)
    common={'registered_catalog':registration['arms']==catalog(),'complete_performance_census':len(seen)==192 and observed==registration['schedule']==schedule(),
        'complete_full_census':set(full)=={(arm,i) for arm in ARMS for i in range(COUNT)},
        'complete_nonlinear_preflight':len(pre_keys)==192 and set(pre_keys)==expected_preflight and pre_valid,
        'sources_unchanged':done['sources_unchanged'] and sources()==registration['engineering_sources'] and
            len(registration['sources'])==160 and all(digest(ROOT/n)==h for n,h in registration['sources'].items()),
        'runtime_and_inputs_unchanged':done['runtime_inputs_unchanged'],
        'registered_workers':set(metadata)==expected_workers==set(done['worker_closes']) and all(worker_checks.values()),
        'worker_gc_thresholds_unchanged':all(r.get('ok') and done['worker_closes'].get(name,{}).get('ok') and
            r['result']['gc_threshold']==done['worker_closes'][name]['result'].get('gc_threshold') for name,r in metadata.items()),
        'registered_cpu':all(r.get('ok') and r['result']['affinity']==registration['affinity'] for r in metadata.values()),
        'observers_only_in_preflight':all(r.get('ok') and r['result']['observer_installed']==name.startswith('preflight/') for name,r in metadata.items()),
        'run_completed':done['run_completed'],'prepared_all_matches_legacy_bitwise':len(prepared)==192 and all(r['bitwise'] for r in prepared)}
    arms={};repeats={}
    for arm in ARMS:
        rows=values[arm]
        repeats[arm]=[{'fixture':i,'hashes':hashes[(arm,i)],'matched':set(hashes[(arm,i)])=={1,2} and len(set(hashes[(arm,i)].values()))==1} for i in range(COUNT)]
        gates={'complete_arm_census':len(rows)==192,'original_contracts':all(r['quality']['contract_passed'] for r in rows),
            'full_paces_bitwise':all(r['full_bitwise'] for r in rows),'independent_queue_replay':all(r['independent_queue_replay'] for r in rows),
            'repeat_identity':all(r['matched'] for r in repeats[arm]),'timing_fields_complete':all(r['timing_valid'] for r in rows)}
        if arm==BASELINE:gates['historical_source_replay']=all(r['source_replay_bitwise'] for r in rows)
        arms[arm]={'declaration':registration['arms'][arm],'diagnostic_gates':gates,'groups':groups(rows),
            'old_new_bitwise_matches':sum(r['old_new_bitwise'] for r in rows),'horizon_changes':sum(r['old_horizon']!=r['new_horizon'] for r in rows),
            'lost_convergence':sum(r['lost_convergence'] for r in rows),'new_invalid':sum(r['new_invalid'] for r in rows)}
    details={'requests':dict(values),'comparisons':dict(diagnostics),'repeat_identity':repeats,'prepared_legacy':prepared,'preflight':preflight}
    result={'schema':1,'role':'costate_mechanism_diagnosis','registration_sha256':digest(out/'registration.json'),
        'summary_source_sha256':digest(__file__),'criteria_sha256':digest(HERE/'costate_mechanism_protocol.md'),
        'common_checks':common,'worker_checks':worker_checks,'arms':arms,'performance_requests':sum(len(v) for v in values.values()),
        'full_requests':len(full),'preflight_requests':len(preflight),'selected_candidate_id':None,'selection_performed':False,
        'admission_performed':False,'error':done.get('error'),'diagnostics':write_compressed(out/'diagnostics.json.gz',details),
        'scope':'Two-pass development mechanism evidence, not the six-pass formal study or a closed-loop admission. Old/new differences are outcomes; Full/current and prepared/legacy identity remain explicit.'}
    write(out/'summary.json',result);return result


def run(args):
    if args.out.exists() or args.generated.exists():raise FileExistsError('Use fresh mechanism output/generated trees')
    if platform.system()!='Linux' or len(os.sched_getaffinity(0))!=1:raise ValueError('Require pinned Linux CPU')
    samples,numeric,provenance,fixture_dir=load_fixtures(args.fixtures)
    arms=catalog();extra=sources();spec=read(args.runtimes)['current']
    runtime_paths={'runtime_specification':args.runtimes,'runtime_manifest':Path(spec['env']['DISPATCH_RUNTIME_MANIFEST']),
                   'dependency_manifest':Path(spec['dependency_manifest'])}
    runtime={key:{'path':str(path.resolve()),'sha256':digest(path),'archived_file':key+'.json'} for key,path in runtime_paths.items()}
    worker_configs={stage+'/'+arm:arms[arm]['config'] for stage,names in (('preflight',PREFLIGHT),('timed',ARMS),('full',ARMS)) for arm in names}
    args.out.mkdir(parents=True);args.generated.mkdir(parents=True)
    for stage in ('registration','completion'):(args.out/('fixture_'+stage+'.json')).write_bytes((fixture_dir/(stage+'.json')).read_bytes())
    (args.out/'fixtures.jsonl.gz').write_bytes((fixture_dir/'fixtures.jsonl.gz').read_bytes())
    for value in runtime.values():(args.out/value['archived_file']).write_bytes(Path(value['path']).read_bytes())
    registration={'schema':1,'role':'costate_mechanism_diagnosis','sources':numeric,'engineering_sources':extra,
        'arms':arms,'worker_configs':worker_configs,'schedule':schedule(),'source':provenance,'runtime_inputs':runtime,
        'fixtures':[{'fixture':i,'complete_sample_sha256':value_hash(s),'input_sha256':s['restored_input_sha256']} for i,s in enumerate(samples)],
        'expected':{'performance_requests':1344,'full_requests':672,'preflight_requests':192},
        'criteria_sha256':digest(HERE/'costate_mechanism_protocol.md'),'host':platform.node(),'platform':platform.platform(),
        'affinity':sorted(os.sched_getaffinity(0)),'normal_gc':gc.isenabled(),'created_unix_ns':time.time_ns(),
        'selection_performed':False,'admission_performed':False,'physical_episodes':0}
    write(args.out/'registration.json',registration)
    for name in ('preflight.jsonl.gz','observations.jsonl.gz','full_audit.jsonl.gz'):probe.write_gzip(args.out/name,[])
    active={};metadata={};closed={};completed=False;error=None;write(args.out/'metadata.json',metadata)
    def open_worker(stage,arm,mode,preflight=False):
        label=stage+'/'+arm;client=Client(spec,args.generated/label,arm,mode,preflight)
        active[label]=client;metadata[label]=client.metadata;write(args.out/'metadata.json',metadata)
        return client
    def close_worker(label):
        closed[label]=active[label].close();del active[label]
    try:
        # Every instrumented worker is closed before performance workers exist.
        with gzip.open(args.out/'preflight.jsonl.gz','wt',compresslevel=6) as stream:
            passed=True
            for arm in PREFLIGHT:
                client=open_worker('preflight',arm,'full',True)
                for i,sample in enumerate(samples):
                    reply=client.request(sample['source_plan'])
                    stream.write(canonical({'arm':arm,'fixture':i,'input_sha256':sample['restored_input_sha256'],'output':reply})+'\n');stream.flush()
                    passed=bool(passed and reply.get('ok') and reply.get('result',{}).get('nonlinear_preflight',{}).get('passed'))
                close_worker('preflight/'+arm)
            if not passed:print('Nonlinear preflight has failed diagnostics; retain all seven arms without admission',flush=True)
        for arm in ARMS:open_worker('timed',arm,'paces')
        with gzip.open(args.out/'observations.jsonl.gz','wt',compresslevel=6) as stream:
            for index,task in enumerate(registration['schedule']):
                sample=samples[task['fixture']]
                replies={arm:active['timed/'+arm].request(sample['source_plan']) for arm in task['arms']}
                stream.write(canonical(task|{'input_sha256':sample['restored_input_sha256'],'outputs':replies})+'\n');stream.flush()
                if (index+1)%16==0:print(f'costate mechanism: {(index+1)*7}/1344 performance requests',flush=True)
        for arm in ARMS:close_worker('timed/'+arm)
        with gzip.open(args.out/'full_audit.jsonl.gz','wt',compresslevel=6) as stream:
            for arm in ARMS:
                client=open_worker('full',arm,'full')
                for i,sample in enumerate(samples):
                    reply=client.request(sample['source_plan'])
                    stream.write(canonical({'arm':arm,'fixture':i,'input_sha256':sample['restored_input_sha256'],'output':reply})+'\n');stream.flush()
                close_worker('full/'+arm)
        completed=True
    except Exception as exc:
        error={'error':str(exc),'traceback':traceback.format_exc()};write(args.out/'execution_failure.json',error)
    finally:
        for label,client in list(active.items()):
            try:closed[label]=client.close()
            except Exception as exc:closed[label]={'ok':False,'error':str(exc),'traceback':traceback.format_exc()}
        write(args.out/'metadata.json',metadata)
        verification_errors=[]
        def unchanged(check):
            try:return bool(check())
            except Exception as exc:verification_errors.append(str(exc));return False
        sources_same=unchanged(lambda:all((ROOT/n).is_file() and digest(ROOT/n)==h for n,h in (numeric|extra).items()))
        runtime_same=unchanged(lambda:all(Path(v['path']).is_file() and digest(v['path'])==v['sha256'] for v in runtime.values()))
        source_same=unchanged(lambda:all(digest(fixture_dir/name)==provenance[key] for name,key in
            (('fixtures.jsonl.gz','archive_sha256'),('registration.json','registration_sha256'),('completion.json','completion_sha256'))))
        logs={}
        for path in args.generated.rglob('*.log'):
            target=args.out/'worker_logs'/path.relative_to(args.generated)
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
            logs[str(target.relative_to(args.out))]=digest(target)
        write(args.out/'worker_logs.json',{'files':logs,'scope':'Copied after shutdown; complete worker/compilation logs retained'})
        names=('fixtures.jsonl.gz','fixture_registration.json','fixture_completion.json','preflight.jsonl.gz',
               'observations.jsonl.gz','full_audit.jsonl.gz','metadata.json','worker_logs.json',*(v['archived_file'] for v in runtime.values()))
        files={name:digest(args.out/name) for name in names}
        if (args.out/'execution_failure.json').exists():files['execution_failure.json']=digest(args.out/'execution_failure.json')
        write(args.out/'completion.json',{'run_completed':completed,'error':error,'registration_sha256':digest(args.out/'registration.json'),
            'sources_unchanged':sources_same,'runtime_inputs_unchanged':runtime_same and source_same,'files':files,'worker_closes':closed,
            'verification_errors':verification_errors})
    result=summarize(args.out)
    print(json.dumps({'common_checks':result['common_checks'],'selection_performed':False,'admission_performed':False},indent=2),flush=True)
    if not completed:raise SystemExit(2)
    if not all(result['common_checks'][key] for key in ('sources_unchanged','runtime_and_inputs_unchanged',
            'registered_workers','registered_cpu','worker_gc_thresholds_unchanged','observers_only_in_preflight')):
        raise SystemExit(3)
    # Solver/mathematical/identity failures are complete diagnostic outcomes,
    # never a signal to delete an arm or silently admit a configuration.


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true');parser.add_argument('--summarize',type=Path)
    for name in ('fixtures','runtimes','out','generated'):parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    if args.worker:worker()
    elif args.summarize:
        value=summarize(args.summarize);print(json.dumps({'common_checks':value['common_checks'],'selection_performed':False},indent=2))
    else:
        if any(getattr(args,key) is None for key in ('fixtures','runtimes','out','generated')):
            parser.error('Supply --fixtures (aligned probe directory), --runtimes, --out and --generated')
        run(args)


if __name__=='__main__':main()
