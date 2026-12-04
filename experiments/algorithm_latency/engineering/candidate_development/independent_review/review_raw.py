"""Independent read-only counter checks, separate from the frozen summarizer."""
from collections import Counter,defaultdict
import gzip,json,math
from pathlib import Path
import numpy as np
from experiments.algorithm_latency.engineering import costate_development as d
from experiments.fixed_nmpc import run as physical

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'build/algorithm_latency/causal_development'
OUT=Path(__file__).resolve().parent
reg=d.read(DATA/'registration.json');summary=d.read(DATA/'summary.json')
configs={name:item['config'] for name,item in reg['candidates'].items()}
checks={};failures=[]

def check(label,condition,detail=None):
    checks[label]=checks.get(label,True) and bool(condition)
    if not condition:failures.append({'check':label,'detail':detail})

def bits(a,b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    return a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and a.tobytes()==b.tobytes()

def seed_policy(config,source,plan,pi=None,observed=False):
    policy=config['costate_policy'];N=plan.get('T');cold=source['previous_controls'] is None
    want=bool(policy=='qp_all' or policy=='qp_skip_minimum_cold' and not(cold and N==config['n_min'])
              or policy=='qp_long' and N>config['n_min'])
    if want:
        actual=np.asarray(plan.get('initial_refinement_costates'),float)
        valid=(actual.shape==(N,12) and np.isfinite(actual).all()
               and plan.get('refinement_seed_policy')=='selected_qp_costates_prepared')
        if observed:valid=valid and bits(actual,pi)
    else:valid='initial_refinement_costates' not in plan and 'refinement_seed_policy' not in plan
    return want,bool(valid)

audit_counts=defaultdict(Counter);seed_counts=defaultdict(Counter);audit_seen=set();exclusions=0
samples=d.mechanism.probe.read_gzip(DATA/'mechanism/fixtures.jsonl.gz')
fields=('J','common_rollout_J','solver_nominal_J','local_QP_J','queue','raw_queue','raw_controls',
        'states','nominal_states','residuals','initial_controls')
with gzip.open(DATA/'input_audit.jsonl.gz','rt') as stream:
    for line in stream:
        row=json.loads(line);name,i=row['candidate'],row['fixture'];key=(name,i)
        check('audit_no_duplicate',key not in audit_seen,key);audit_seen.add(key)
        source=samples[i]['source_plan'];f,p=(row[mode]['result']['record'] for mode in ('full','paces'))
        check('audit_input_hash',row['input_sha256']==samples[i]['restored_input_sha256'],key)
        check('full_paces_all_output_fields',all(bits(f[field],p[field]) for field in fields),key)
        check('full_paces_decisions',all(f.get(k)==p.get(k) for k in ('T','status','iterations','converged','iteration_limit')),key)
        check('one_outer_model',len(f['search_trace'])==len(p['search_trace'])==1,key)
        ft,pt=f['search_trace'][0],p['search_trace'][0]
        fs={item['N']:item for item in ft['solved']};ps={item['N']:item for item in pt['solved']}
        rejected={int(n):v for n,v in pt['excluded'].items()}
        check('full_exact_seven_candidates',set(fs)==set(range(30,61,5)) and len(ft['solved'])==7,key)
        check('paces_complete_partition',set(ps).isdisjoint(rejected) and set(ps)|set(rejected)==set(fs)
              and len(ps)==len(pt['solved'])==pt['candidate_solves'],key)
        check('full_minimum_objective_selected',min(fs,key=lambda n:(fs[n]['J'],n))==f['T']==p['T'],key)
        check('every_visited_canonical_control',all(bits(fs[n][k],v[k]) for n,v in ps.items() for k in ('J','raw_controls','controls')),key)
        for n,proof in rejected.items():
            lower,upper,guard=(proof[k] for k in ('lower','upper','guard'))
            check('original_exact_exclusion_guard',guard==1e-7*max(1.,abs(upper)),(key,n));exclusions+=1
            check('every_exclusion_valid',math.isfinite(lower) and lower>upper+guard
                  and lower<=fs[n]['J']+1e-9*max(1.,abs(fs[n]['J'])),(key,n))
        for mode,plan in (('full',f),('paces',p)):
            check('audit_all_native_kkt',plan['status']==0 and max(plan['residuals'])<=1e-6 and plan['converged'] is True,(key,mode))
            want,valid=seed_policy(configs[name],source,plan,row[mode]['result']['selected_qp_costates'],True)
            check('audit_owned_pi_or_skip',valid,(key,mode));audit_counts[name][mode]+=1
            seed_counts[name][mode+('_seeded' if want else '_skipped')]+=1
        check('full_paces_actual_pi_identity',('initial_refinement_costates' in f)==('initial_refinement_costates' in p)
              and ('initial_refinement_costates' not in f or bits(f['initial_refinement_costates'],p['initial_refinement_costates'])),key)
check('audit_480_exact_pairs',audit_seen=={(n,i) for n in configs for i in range(96)})

groups=defaultdict(lambda:{'episodes':0,'plans':[],'cost_values':[],'first_ticks':[],'seeds':Counter(),'successes':0})
seen=set();cost_errors=[];cost_stage_errors=[];episode_count=request_count=0;all_ticks=0;native_unconverged=defaultdict(Counter)
for episode in d.frozen.archive_rows(DATA):
    name=episode['candidate'];key=(name,episode['kind'],episode['phase'],episode['budget_ms'])
    identity=key+(episode['start_id'],episode['condition'])
    check('physical_unique_tasks',identity not in seen,identity);seen.add(identity)
    check('physical_development_only',episode['cohort']=='development',identity)
    group=groups[key];group['episodes']+=1;episode_count+=1;group['successes']+=episode['success']
    group['first_ticks'].append([e['tick'] for e in episode['installed'] if e['cycle']==0])
    group['cost_values'].append(episode['observed_cost'])
    check('complete_physical_episode',episode['completed'] and episode['cost_is_full_duration'] and episode['exit'] is None,identity)
    check('zero_episode_violations',episode['invalid_requests']==episode['applied_violating_motor_samples']==0,identity)
    motors=np.asarray(episode['motors'],float);states=np.asarray(episode['states'],float)
    check('full_states_motor_trace',motors.shape==(800,4) and states.shape==(801,12),identity)
    check('actual_motor_box',np.isfinite(motors).all() and np.min(motors)>=0 and np.max(motors)<=physical.backend.MAX_MOTOR,identity)
    all_ticks+=len(motors);running=0.
    for x,motor in zip(states[:-1],motors,strict=True):
        running+=(physical.design.TICK_NS/1e9/physical.backend.DT)*physical.stage_cost(x,motor)
    total=running+physical.terminal_cost(states[-1])+physical.design.PRICE*len(motors)*physical.design.TICK_NS/1e9/physical.backend.DT
    cost_errors.append(abs(total-episode['observed_cost']));cost_stage_errors.append(abs(running-episode['observed_stage_cost']))
    check('actual_trace_cost_recomputed',abs(total-episode['observed_cost'])<=2e-8+2e-13*abs(total),identity)
    for p in episode['plans']:
        check('no_missing_or_busy_release',p['delivery_status']!='busy',identity)
        if p['delivery_status']=='busy':continue
        request_count+=1;group['plans'].append(p)
        converged=p['status']==0 and max(p['residuals'])<=1e-6
        check('native_convergence_flag_consistent',p['converged']==converged,identity)
        if not converged:native_unconverged[name][str((episode['kind'],episode['phase'],episode['budget_ms']))]+=1
        if name!='fixed_refined':check('every_candidate_and_previous_native_converged',converged,identity)
        else:check('fixed_original_status_contract',p['status'] in (0,2) and p['iteration_limit']==(p['status']==2),identity)
        check('all_valid_ontime_motor_returns','error' not in p and p['delivery_status']=='on_time'
              and p['raw_violating_motor_samples']==0,identity)
        check('raw_motor_counts_correct',int(np.count_nonzero((np.asarray(p['raw_queue'])<0)|(np.asarray(p['raw_queue'])>physical.backend.MAX_MOTOR)))==p['raw_violating_motor_samples'],identity)
        if name in configs:
            want,valid=seed_policy(configs[name],p,p)
            group['seeds']['seeded' if want else 'skipped']+=1
            check('physical_request_seed_or_skip',valid,identity+(p['cycle'],))

def q95(values):
    a=sorted(values);x=(len(a)-1)*.95;lo,hi=math.floor(x),math.ceil(x)
    return a[lo]+(a[hi]-a[lo])*(x-lo)

names=set(configs)|{'previous_paces','fixed_refined'}
original_starts={s['start_id'] for s in d.read(d.ROOT/'experiments/shared_face/inputs.json')['starts'] if s['cohort']=='development'}
expected={(name,*group,start,c) for name in names for group in d.frozen.GROUPS for start in original_starts for c in ('nominal','gust')}
check('physical_560_exact_census',seen==expected and episode_count==560 and request_count==11200)
for value in groups.values():value['cost']=sum(value['cost_values'])
counter_results=[]
for key,group in groups.items():
    name,kind,phase,budget=key;plans=group['plans'];p95=q95([p['wall_ns']/1e6 for p in plans])
    check('per_group_16_320_census',group['episodes']==16 and len(plans)==320,key)
    check('actual_first_install_complete',all(ticks==[0 if kind=='immediate' else 1] for ticks in group['first_ticks']),key)
    if name not in configs:continue
    advertised=next(v for v in summary['candidates'][name]['groups'] if (v['kind'],v['phase'],v['budget_ms'])==(kind,phase,budget))
    metric=advertised['candidate'];old=groups[('previous_paces',kind,phase,budget)];fixed=groups[('fixed_refined',kind,phase,budget)]
    old95=q95([p['wall_ns']/1e6 for p in old['plans']]);fixed95=q95([p['wall_ns']/1e6 for p in fixed['plans']])
    check('summary_p95_independent',abs(p95-metric['p95_ms'])<=1e-14,key)
    check('summary_cost_independent',group['cost']==metric['total_cost'],key)
    if kind=='measured':
        label=f'{kind}_{phase}_{budget}'
        check('p95_gate_matches_raw',(p95<=old95)==summary['candidates'][name]['latency_gates'][label+'_p95_nonincreasing'],key)
        cost_gate=group['cost']<=old['cost']+1e-10*max(1.,abs(old['cost']))
        check('cost_gate_matches_raw',cost_gate==summary['candidates'][name]['cost_gates'][label+'_cost_nonincreasing'],key)
        counter_results.append({'candidate':name,'phase':phase,'budget_ms':budget,'p95_ms':p95,'previous_p95_ms':old95,
            'p95_change_percent':100*(p95/old95-1),'fixed_p95_ms':fixed95,'cost':group['cost'],
            'previous_cost':old['cost'],'fixed_cost':fixed['cost'],'fixed_cost_gap_percent':100*(group['cost']/fixed['cost']-1),
            'actual_first_tick_count':sum(t==[1] for t in group['first_ticks']),'seed_counts':dict(group['seeds'])})

result={'verified':bool(all(checks.values())),'checks':checks,'failures':failures,
    'episodes':episode_count,'requests':request_count,'actual_motor_ticks':all_ticks,'audit_pairs':len(audit_seen),
    'audited_exclusions':exclusions,'native_unconverged_preserved':dict(native_unconverged),'input_audit_counts':dict(audit_counts),'input_seed_counts':dict(seed_counts),
    'maximum_actual_cost_difference':max(cost_errors),'maximum_stage_cost_difference':max(cost_stage_errors),
    'groups':counter_results,'summary_sha256':d.digest(DATA/'summary.json'),'review_script_sha256':d.digest(__file__),
    'scope':'Raw counters, full vectors, original exclusion guards, seeded/skipped pi, actual installation ticks and executed costs independently recomputed; no new solver or timing run'}
d.write(OUT/'raw_counter_review.json',result)
print(json.dumps({k:result[k] for k in ('verified','episodes','requests','actual_motor_ticks','audit_pairs','audited_exclusions','maximum_actual_cost_difference','native_unconverged_preserved')},indent=2))
