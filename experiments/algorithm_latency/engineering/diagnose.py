"""Read-only formal algorithm diagnosis; no solver, plant, or new timing.

Current Full/PACES must agree. Previous/current algorithms may legitimately
change horizons and complete controls, even at identical installation times.
Those changes remain observations, never an implicit identity requirement.
"""
import argparse
from array import array
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path

from experiments.first_tick.engineering import formal_diagnose as archived

base=archived.previous
HERE=Path(__file__).resolve().parent
ARMS=archived.ARMS
MODES=archived.MODES
PASSES=archived.PASSES
OUTPUT_FIELDS=('T','J','local_QP_J','raw_controls','raw_queue','queue','states','nominal_states','residuals','status','iterations')


def known_count(value):return type(value) is int and value>=0


def stats(values):
    values=list(values);result=base.statistics(values)
    return result|{'population':len(values),'missing':len(values)-result['count'],
                  'complete':len(values)==result['count']}


def work(record,mode):
    """Candidate IPM and all exact/GN attempt iterations have separate units."""
    traces=record.get('search_trace',[])
    candidates=[t.get('candidate_solves') for t in traces]
    solved=[s for t in traces for s in t.get('solved',[])]
    candidate_known=(mode=='fixed_refined' or bool(traces) and all(known_count(n) for n in candidates))
    candidate_qps=sum(n for n in candidates if known_count(n))
    candidate_iterations=[s.get('iterations') for s in solved]
    candidate_iterations_known=(mode=='fixed_refined' or candidate_known and len(solved)==candidate_qps
                               and all(known_count(n) for n in candidate_iterations))
    attempts=record.get('refinement_attempts',[])
    if attempts:
        iters=[a.get('iterations') for a in attempts]
        qps=[a.get('qps') for a in attempts]
        refinement_known=(record.get('refinement_work_complete') is True
            and all(a.get('work_recorded') is True for a in attempts)
            and all(known_count(n) for n in iters+qps))
    else:
        iters=[record.get('iterations')]
        qps=[record.get('qps') if mode=='fixed_refined' else record.get('refinement_qps')]
        refinement_known=('error' not in record and all(known_count(n) for n in iters+qps)
                          and record.get('refinement_work_complete',True) is True)
    total_iterations=sum(n for n in iters if known_count(n))
    total_qps=sum(n for n in qps if known_count(n))
    consistency=(not refinement_known or
        (record.get('iterations') in (None,total_iterations)
         and record.get('refinement_qps' if mode!='fixed_refined' else 'qps') in (None,total_qps)))
    return {'candidate_qps':candidate_qps,'candidate_qps_known':bool(candidate_known),
        'candidate_ipm_iterations':sum(n for n in candidate_iterations if known_count(n)),
        'candidate_iterations_known':bool(candidate_iterations_known),
        'refinement_qps':total_qps,'refinement_iterations':total_iterations,
        'refinement_attempts':len(attempts),'refinement_fallback':record.get('refinement_fallback') is True,
        'refinement_work_known':bool(refinement_known and consistency),
        'attempt_total_consistent':consistency,
        'certificate_ns':record.get('certificate_ns'),
        'certificate_calls':sum(len(t.get('bound_evaluations',[])) for t in traces),
        'free_attempts':sum(t.get('free_attempts',0) for t in traces),
        'face_attempts':sum(t.get('face_attempts',0) for t in traces),
        'excluded_candidates':sum(len(t.get('excluded',{})) for t in traces),
        'certificate_failures':[e for t in traces for e in t.get('certificate_failures',[])],
        'costate_prepare_ns':record.get('costate_prepare_ns'),
        'error':record.get('error')}


def work_summary(records):
    known_fields={'candidate_qps':'candidate_qps_known','candidate_ipm_iterations':'candidate_iterations_known',
                  'refinement_qps':'refinement_work_known','refinement_iterations':'refinement_work_known'}
    result={'requests':len(records),'fields':{}}
    for field,known in known_fields.items():
        result['fields'][field]={'logged_total':sum(r[field] for r in records),
            'complete_request_total':sum(r[field] for r in records if r[known]),
            'known_requests':sum(r[known] for r in records),'unknown_requests':sum(not r[known] for r in records)}
    result.update(refinement_attempts=sum(r['refinement_attempts'] for r in records),
        fallback_requests=sum(r['refinement_fallback'] for r in records),
        certificate_ms=stats(base.scaled(r['certificate_ns']) for r in records),
        costate_prepare_ms=stats(base.scaled(r['costate_prepare_ns']) for r in records),
        certificate_calls=sum(r['certificate_calls'] for r in records),
        free_attempts=sum(r['free_attempts'] for r in records),face_attempts=sum(r['face_attempts'] for r in records),
        excluded_candidates=sum(r['excluded_candidates'] for r in records),
        certificate_failure_requests=sum(bool(r['certificate_failures']) for r in records))
    return result


def point(record,context,request_input=None):
    result=archived.compact(record,context)
    result['first_request']=record.get('cycle',context.get('cycle'))==0
    request_input=({k:record.get(k) for k in ('state','previous_controls','elapsed_stages')}
                   if request_input is None else request_input)
    result['request_input_sha256']=base.value_hash(request_input)
    result['state_sha256']=base.value_hash(request_input['state'])
    result['previous_controls_sha256']=base.value_hash(request_input['previous_controls'])
    result['algorithm_work']=work(record,context['mode'])
    result['complete_control_sha256']=base.value_hash({k:record.get(k) for k in ('T','queue','raw_controls')})
    return result


def shape_and_numbers(value):
    if isinstance(value,list):
        parts=[shape_and_numbers(x) for x in value]
        shapes=[p[0] for p in parts]
        if shapes and any(s!=shapes[0] for s in shapes):return ('ragged',),None
        return (len(value),)+(shapes[0] if shapes else ()),[n for p in parts for n in p[1]] if all(p[1] is not None for p in parts) else None
    return (),[float(value)] if type(value) in (float,int) and math.isfinite(value) else None


def numeric_difference(left,right):
    a,x=shape_and_numbers(left);b,y=shape_and_numbers(right)
    compatible=a==b and x is not None and y is not None
    return {'left_shape':list(a),'right_shape':list(b),'finite_compatible_shape':compatible,
        'bitwise':bool(compatible and array('d',x).tobytes()==array('d',y).tobytes()),
        'max_abs':max((abs(u-v) for u,v in zip(x,y)),default=0.) if compatible else None}


def full_difference(left,right):
    fields={k:numeric_difference(left.get(k),right.get(k)) for k in OUTPUT_FIELDS}
    return {'fields':fields,'complete_bitwise':all(r['bitwise'] for r in fields.values()),
            'horizon_equal':left.get('T')==right.get('T'),
            'old_horizon':left.get('T'),'new_horizon':right.get('T')}


def summarize_points(points,label):
    result=base.group_summary(points,label)
    complete=all(base.finite(p['wall_ms']) for p in points)
    result['wall_population_complete']=complete
    result['wall_unknown_requests']=sum(not base.finite(p['wall_ms']) for p in points)
    if not complete:
        result['wall_p95_support']=[]
        result['all_request_p95_ms']=None
        for key in ('p50','p95','p99','max','mean'):result['wall_ms'][key]=None
    else:result['all_request_p95_ms']=result['wall_ms']['p95']
    result['algorithm_work']=work_summary([p['algorithm_work'] for p in points])
    result['first_algorithm_work']=work_summary([p['algorithm_work'] for p in points if p['first_request']])
    result['warm_algorithm_work']=work_summary([p['algorithm_work'] for p in points if not p['first_request']])
    result['first_horizons']=dict(Counter(str(p['work']['T']) for p in points if p['first_request']))
    result['warm_horizons']=dict(Counter(str(p['work']['T']) for p in points if not p['first_request']))
    return result


def measured(source):
    snapshot=base.verify_archives(source)
    manifest=archived.read(source/'manifest.json');groups=defaultdict(list);index={};costs=[];identities=set()
    for shard in manifest['archives']:
        for episode in archived.stream(source/shard['file']):
            identity=tuple(episode[k] for k in ('phase','budget_ms','mode','case_id'))
            if identity in identities:raise ValueError('Duplicate closed-loop episode')
            identities.add(identity);costs.append(archived.cost_record(episode))
            installed={e['cycle']:e['tick'] for e in episode['installed']}
            if len(installed)!=len(episode['installed']):raise ValueError('Queue installed multiple times')
            for record in episode['plans']:
                if record['delivery_status']=='busy':continue
                cycle,release=record['cycle'],record['release_tick']
                context={k:episode[k] for k in ('mode','case_id','start_id','condition','budget_ms')}
                context.update(order=episode['phase'],cycle=cycle,delivery_status=record['delivery_status'],
                    actual_install_delay_ticks=installed[cycle]-release if cycle in installed else None,
                    scheduled_install_delay_ticks=record['scheduled_install_tick']-release if record.get('scheduled_install_tick') is not None else None)
                item=point(record,context);key=(episode['phase'],episode['budget_ms'],episode['case_id'],cycle,episode['mode'])
                if key in index:raise ValueError('Duplicate closed-loop request')
                index[key]=item;groups[(episode['phase'],episode['budget_ms'],episode['mode'])].append(item)
    starts=[s['start_id'] for s in manifest['frozen_inputs']['starts'] if s['cohort']=='retained']
    expected={(p,b,m,s+'_'+c) for p in ('primary','reverse') for b in (50,100)
              for m in ARMS for s in starts for c in ('nominal','gust')}
    if len(starts)!=24 or identities!=expected or len(costs)!=manifest['expected_episodes']:
        raise ValueError('Formal closed-loop cohort/order/arm census differs')
    summaries=[]
    for (order,budget,mode),rows in sorted(groups.items()):
        summary=summarize_points(rows,{'order':order,'budget_ms':budget,'mode':mode})
        for support in summary['wall_p95_support']:
            r=support['request'];prefix=(order,budget,r['case_id'],r['cycle'])
            support['same_release_peers']={m:index.get((*prefix,m)) for m in ARMS}
            support['same_request_input_as_current']={m:(index[(*prefix,m)]['request_input_sha256']==index[(*prefix,'paces')]['request_input_sha256'])
                if (*prefix,m) in index and (*prefix,'paces') in index else None for m in ARMS}
            support['comparison_scope']='Same case and release; later closed-loop states/history may differ.'
        summaries.append(summary)
    return {'source_snapshot':snapshot,'manifest_sha256':base.digest(source/'manifest.json'),
        'raw_sha256':{s['file']:s['sha256'] for s in manifest['archives']},'episodes':len(costs),
        'submitted_requests':len(index),'groups':summaries,'group_contrasts':base.group_contrasts(summaries),
        'checked_motor_ticks':sum(c['motor_ticks'] for c in costs),
        'maximum_cost_recomputation_error':max(abs(c['cost_recomputation_error']) for c in costs)},costs


def paired_cost(costs):
    """Keep different policies even with equal actual installation schedules."""
    index={(c['phase'],c['budget_ms'],c['case_id'],c['mode']):c for c in costs};rows=[]
    for new in costs:
        if new['mode']!='paces':continue
        for mode in ('previous_paces','fixed_refined','full'):
            old=index.get((new['phase'],new['budget_ms'],new['case_id'],mode))
            if old is None:raise ValueError('Missing paired closed-loop arm')
            if old['initial_state_sha256']!=new['initial_state_sha256']:raise ValueError('Paired starts changed')
            complete=new['completed'] and old['completed']
            n=max(len(new['delay_ticks']),len(old['delay_ticks']))
            a=new['delay_ticks']+[None]*(n-len(new['delay_ticks']));b=old['delay_ticks']+[None]*(n-len(old['delay_ticks']))
            changed=[i for i in range(n) if a[i]!=b[i]]
            row={k:new[k] for k in ('phase','budget_ms','case_id','start_id','condition')}
            row.update(comparator=mode,complete_cost_pair=complete,
                new_completed=new['completed'],old_completed=old['completed'],
                new_cost=new['observed_cost'],old_cost=old['observed_cost'],
                full_duration_cost_delta=new['observed_cost']-old['observed_cost'] if complete else None,
                changed_actual_install_cycles=changed,new_delay_ticks=a,old_delay_ticks=b,
                schedule_class='same_schedule' if not changed else 'only_first_different' if changed==[0] else 'later_difference',
                complete_controls_equal=new['applied_motors_sha256']==old['applied_motors_sha256'],
                complete_states_equal=new['trajectory_sha256']==old['trajectory_sha256'],
                window_cost_delta=[u-v for u,v in zip(new['window_cost'],old['window_cost'])] if complete else None,
                terminal_cost_delta=new['terminal_cost']-old['terminal_cost'] if complete else None)
            rows.append(row)
    groups=[]
    for key in sorted({(r['phase'],r['budget_ms'],r['comparator']) for r in rows}):
        selected=[r for r in rows if (r['phase'],r['budget_ms'],r['comparator'])==key]
        complete=[r for r in selected if r['complete_cost_pair']]
        new=sum(r['new_cost'] for r in complete);old=sum(r['old_cost'] for r in complete)
        groups.append({'phase':key[0],'budget_ms':key[1],'comparator':key[2],'pairs':len(selected),
            'complete_pairs':len(complete),'censored_pairs':len(selected)-len(complete),
            'new_cost_sum':new,'old_cost_sum':old,'cost_change_percent':100*(new/old-1) if old else None,
            'schedule_classes':dict(Counter(r['schedule_class'] for r in selected)),
            'same_schedule_different_controls':sum(r['schedule_class']=='same_schedule' and not r['complete_controls_equal'] for r in selected),
            'first_delay_pairs':dict(Counter(str(r['new_delay_ticks'][0])+':'+str(r['old_delay_ticks'][0]) for r in selected))})
    return {'scope':'Observed closed-loop differences, not identical-input pairs or causal delay-only effects.',
            'pairs':rows,'groups':groups}


def same_input(source):
    snapshot=base.verify_archives(source,same_input=True)
    manifest=archived.read(source/'manifest.json');audit=archived.read(source/'summary.json')
    if (not audit['verified'] or not audit.get('current_implementation_identity_verified')
            or audit['comparison_policy'].get('old_new_bitwise_required') is not False):
        raise ValueError('Require the verified current-family audit with explicit old/new algorithm differences')
    groups=defaultdict(list);seen=set();cases=defaultdict(list);differences=[]
    for row in archived.stream(source/manifest['archive']):
        sample=row['sample'];order=row['timing_order'];identity=(order,sample['case_id'],sample['cycle'])
        if identity in seen or order not in PASSES:raise ValueError('Duplicate or unregistered same-input row')
        seen.add(identity)
        if base.value_hash({k:sample[k] for k in ('state','previous_controls','elapsed_stages')})!=sample['input_sha256']:
            raise ValueError('Complete request input hash differs')
        if (row['comparison'].get('bitwise') is not True or row['source_replay'].get('bitwise') is not True
                or row['comparison'].get('exclusion_audit',{}).get('failed')!=0
                or not all(row['current_initialization_identity'][route]['bitwise'] for route in ('full_paces','source_replay'))):
            raise ValueError('Archived current identity, exclusions or initialization audit failed')
        compared={key:full_difference(left,row['paces']) for key,left in
                  (('full_paces',row['full']),('source_replay',sample['source_plan']),('previous_current',row['previous_paces']))}
        if not compared['full_paces']['complete_bitwise'] or not compared['source_replay']['complete_bitwise']:
            raise ValueError('Current Full/PACES or source complete numeric vectors differ')
        differences.append({'pass':order,'case_id':sample['case_id'],'cycle':sample['cycle'],
            'input_sha256':sample['input_sha256'],**compared,
            'archived_comparison_bitwise':row['comparison'].get('bitwise'),
            'archived_previous_current_bitwise':row['old_backend_regression'].get('bitwise')})
        for mode in MODES:
            context={k:sample.get(k) for k in ('case_id','cycle','input_sha256','start_id','condition')}
            item=point(row[mode],context|{'order':order,'mode':mode},
                       {k:sample[k] for k in ('state','previous_controls','elapsed_stages')})
            groups[(order,mode)].append(item);cases[(sample['case_id'],sample['cycle'])].append(item)
    expected={(o,m) for o in PASSES for m in MODES}
    if (len(seen)!=864 or len(cases)!=144 or any(len(v)!=18 or {(r['order'],r['mode']) for r in v}!=expected for v in cases.values())):
        raise ValueError('Expected every registered 144-input, six-pass, three-arm observation')
    summaries=[summarize_points(rows,{'order':order,'mode':mode}) for (order,mode),rows in sorted(groups.items())]
    repeats=[]
    for identity,rows in sorted(cases.items()):
        for mode in MODES:
            selected=[r for r in rows if r['mode']==mode]
            repeats.append({'case_id':identity[0],'cycle':identity[1],'mode':mode,
                'numerical_output_repeat_equal':len({r['identity_sha256'] for r in selected})==1,
                'work_repeat_equal':len({base.value_hash({k:v for k,v in r['algorithm_work'].items() if not k.endswith('_ns')}) for r in selected})==1})
    return {'source_snapshot':snapshot,'manifest_sha256':base.digest(source/'manifest.json'),
        'archive_sha256':manifest['archive_sha256'],'formal_audit_sha256':base.digest(source/'summary.json'),
        'formal_identity_reference':{k:audit.get(k) for k in ('verified','matches','bitwise_matches','source_replay_bitwise_matches',
             'current_implementation_identity_verified','previous_current_bitwise_identity_verified','current_initialization_bitwise_matches',
             'verification_gates','comparison_policy')},
        'pairs':len(seen),'observations':len(cases),'requests':3*len(seen),'groups':summaries,
        'group_contrasts':base.group_contrasts(summaries),'complete_vector_differences':differences,
        'repeated_work_and_outputs':repeats,
        'scope':'Current Full/PACES/source identity is required; old/new horizon and entire-vector differences remain diagnostic.'}


def render(result):
    lines=['# Algorithm latency diagnosis','',
        'Read-only archived evidence. No solves, plant rollouts, new timings or removed tail samples. Candidate IPM iterations and nonlinear SQP iterations are separate work measures. Component quantiles do not add to P95. Same-case closed-loop requests can have different states and previous controls.','',
        '## Closed-loop tail supports','',
        '| Order | Budget | Arm | Requests | P95 (ms) | Support rank / cycle / first |','|---|---:|---|---:|---:|---|']
    for g in result['measured']['groups']:
        supports='; '.join(f"{s['ascending_index']+1} / {s['request']['cycle']} / {s['request']['first_request']}" for s in g['wall_p95_support'])
        value=g['all_request_p95_ms'];shown='unknown' if value is None else f'{value:.6f}'
        lines.append(f"| {g['order']} | {g['budget_ms']} | {g['mode']} | {g['requests']} | {shown} | {supports} |")
    lines+=['','Full support records retain interpolation weights, same-release peers, complete input hashes, CPU/search/refinement, iterations, GC and context switches. A different peer input is not a paired timing experiment.','',
        '## Executed cost and installation','',
        '| Order | Budget | Comparator | Complete / all pairs | Cost change (%) | Same schedule, changed motors |',
        '|---|---:|---|---:|---:|---:|']
    for g in result['execution_cost']['groups']:
        value=g['cost_change_percent'];shown='unknown' if value is None else f'{value:+.6f}'
        lines.append(f"| {g['phase']} | {g['budget_ms']} | {g['comparator']} | {g['complete_pairs']} / {g['pairs']} | {shown} | {g['same_schedule_different_controls']} |")
    lines+=['','Costs use the ratio of paired complete-episode sums; censored episodes remain counted. Equal installation schedules do not imply equal controls after an algorithm change. No cost difference is attributed solely to delay.','',
        '## Six-pass identical-input work','',
        '| Pass | Arm | Requests | Candidate QPs | Candidate IPM iterations | SQP iterations | Certificate total (ms) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for g in result['same_input']['groups']:
        w=g['algorithm_work'];f=w['fields']
        def field(name):
            r=f[name];return str(r['logged_total'])+(' (partial)' if r['unknown_requests'] else '')
        lines.append(f"| {g['order']} | {g['mode']} | {g['requests']} | {field('candidate_qps')} | {field('candidate_ipm_iterations')} | {field('refinement_iterations')} | {w['certificate_ms']['total']:.6f} |")
    lines+=['','The JSON retains all previous/current vector differences, including horizon/shape changes without prefix truncation. Current Full/PACES/source identity cites the formal audit hash and is independently checked over complete recorded vectors. First/warm work, horizon distributions, missing work and fallback attempts remain separate.','']
    return '\n'.join(lines)


def run(data,out):
    data,out=Path(data),Path(out)
    if data.resolve()==out.resolve() or data.resolve() in out.resolve().parents:
        raise ValueError('Write diagnosis outside the immutable raw-data tree')
    same=same_input(data/'same_input');actual,costs=measured(data/'measured')
    result={'schema':1,'scope':__doc__,'source_sha256':base.digest(__file__),
        'helper_sha256':{m.__name__:base.digest(m.__file__) for m in (archived,base)},
        'same_input':same,'measured':actual,'execution_cost':paired_cost(costs)}
    out.mkdir(parents=True,exist_ok=True)
    (out/'formal_diagnosis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (out/'formal_diagnosis.md').write_text(render(result))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=HERE.parent/'data')
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args();result=run(args.data,args.out)
    print(json.dumps({'same_input_pairs':result['same_input']['pairs'],'measured_episodes':result['measured']['episodes']}))
