"""Failure-inclusive reporting for the unchanged-QP Scout actuator study.

Actual planner/low-level service measurements and modeled delivery times are
separate statistics. No value is described as measured concurrent end-to-end
latency. Development is engineering admission, not a tuned baseline result.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


KEYS = ('phase','order','budget_ms','interface','method')
VIOLATIONS = ('side_speed','side_acceleration','motor_speed','motor_acceleration')
EXCESSES = ('applied_command_excess','max_wheel_speed_excess','max_wheel_acceleration_excess',
           'max_individual_wheel_speed_excess','max_individual_wheel_acceleration_excess')
TICK_NS = 2_000_000
COUNTS = ('on_time','late','busy','error','unfinished')
TIMING_NAMES = ('planner','planner_cpu','service','service_cpu','reference','modeled_delivery','control','control_cpu')
ATTRIBUTION_CATEGORIES = ('legacy_step','feedback_updated','feedback_held')
PHYSICAL_EXCESS_FIELDS = dict(side_speed='max_wheel_speed_excess',
    side_acceleration='max_wheel_acceleration_excess',
    motor_speed='max_individual_wheel_speed_excess',
    motor_acceleration='max_individual_wheel_acceleration_excess')


def _nonnegative(value, name, integer=False):
    if (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)
            or value < 0 or (integer and type(value) is not int)):
        raise ValueError(f'Invalid {name}')
    return value


def _mean(values):
    return math.fsum(values)/len(values) if values else None


def _quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered)-1)*fraction
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(index-lo)


def _timings(result, values, *, unfinished=0):
    for name, samples in values.items():
        for q in (50,95,99):
            quantile = _quantile(samples,q/100)
            result[f'{name}_p{q}_ms'] = None if quantile is None else quantile/1e6
        result[name+'_max_ms'] = max(samples)/1e6 if samples else None
        total_name=(name.removesuffix('_cpu')+'_total_cpu_s' if name.endswith('_cpu') else
                    'modeled_delivery_total_duration_s' if name=='modeled_delivery' else name+'_total_wall_s')
        result[total_name] = math.fsum(samples)/1e9
    result['modeled_delivery_censored_requests'] = unfinished
    result['total_measured_cpu_s'] = math.fsum((result['service_total_cpu_s'],result['control_total_cpu_s']))
    result['completed_modeled_delivery_p95_ms'] = result['modeled_delivery_p95_ms']
    if unfinished:
        # A completed-only tail is a diagnostic, never a silently truncated
        # all-request delivery tail. The original unfinished records remain.
        for q in (50,95,99):
            result[f'modeled_delivery_p{q}_ms'] = None
        result['modeled_delivery_max_ms'] = None


def episode_summary(row, case):
    if row['interface'] not in ('step','feedback') or row['method'] not in ('full','paces','fixed'):
        raise ValueError('Unknown controller or execution interface')
    if any(row[k] != case[k] for k in ('case_id','stratum','distance','side','speed_mps')):
        raise ValueError('Raw episode does not match its registered initial state')
    if type(row['completed']) is not bool or type(row['success']) is not bool:
        raise ValueError('Task status must be Boolean')
    if row['success'] and not row['completed']:
        raise ValueError('Incomplete physics cannot be successful')
    ticks = _nonnegative(row['physics_ticks'],'physics_ticks',True)
    scheduled = _nonnegative(row['scheduled_releases'],'scheduled_releases',True)
    if scheduled != 40 or (row['completed'] and ticks != 4000):
        raise ValueError('Changed episode duration or release denominator')
    plans = row['plans']
    if len(plans) > scheduled:
        raise ValueError('More releases than scheduled')
    status = {key:0 for key in COUNTS}
    samples = {name:[] for name in TIMING_NAMES}
    seen = set()
    returned_excess = 0.
    for plan in plans:
        cycle, state = plan['cycle'], plan['status']
        if type(cycle) is not int or not 0 <= cycle < scheduled or cycle in seen or state not in status:
            raise ValueError('Invalid or duplicate release')
        seen.add(cycle)
        status[state] += 1
        if state == 'busy':
            continue
        for field, name in (('wall_ns','planner'),('cpu_ns','planner_cpu'),
                            ('service_wall_ns','service'),('service_cpu_ns','service_cpu'),
                            ('reference_wall_ns','reference')):
            samples[name].append(_nonnegative(plan[field],field,True))
        if plan['service_wall_ns'] != plan['wall_ns']+plan['reference_wall_ns']:
            raise ValueError('Service must include all planner and reference work')
        if plan['service_cpu_ns'] < plan['cpu_ns']:
            raise ValueError('Complete service CPU time cannot exclude inner planner CPU work')
        if state != 'unfinished':
            samples['modeled_delivery'].append(_nonnegative(plan['modeled_duration_ns'],'modeled duration',True))
        if state == 'on_time':
            if not 0 <= plan['installed_tick'] < ticks:
                raise ValueError('A useful plan must install within the physical episode')
            if row['phase']=='measured' and plan['modeled_duration_ns']>row['budget_ms']*1_000_000:
                raise ValueError('Late completion reported as on time')
        returned_excess = max(returned_excess,_nonnegative(plan.get('raw_queue_excess',0.),'raw queue excess'))
    wall, cpu = row['control_wall_ns'],row['control_cpu_ns']
    if len(wall)!=ticks or len(cpu)!=ticks:
        raise ValueError('Every physical tick needs its low-level service record')
    skipped = _nonnegative(row['control_skipped'],'control_skipped',True)
    if sum(value==0 for value in wall)!=skipped:
        raise ValueError('Skipped control ticks must be separated from executed service times')
    for w,c in zip(wall,cpu,strict=True):
        _nonnegative(w,'control wall',True);_nonnegative(c,'control cpu',True)
        if w==0:
            if c!=0: raise ValueError('Skipped control tick has CPU service')
        else:
            samples['control'].append(w);samples['control_cpu'].append(c)
    over = sum(value>TICK_NS for value in wall)
    if row['phase']=='measured' and row['control_overruns']!=over:
        raise ValueError('Modeled low-level overrun count differs from measured service')
    restricted = _nonnegative(row['restricted_settle_s'],'restricted settling')
    if restricted>8 or (not row['success'] and restricted!=8):
        raise ValueError('Failed tasks must retain the 8 s settling cap')
    result = {key:row[key] for key in (*KEYS,'case_id','split','stratum','distance','side','horizon')}
    result.update(initial_speed_mps=case['speed_mps'], success=row['success'],completed=row['completed'],
        restricted_settle_s=restricted, execution_cost=_nonnegative(row['execution_cost'],'execution cost'),
        execution_cost_penalized=not row['completed'], scheduled_releases=scheduled,
        attempted_requests=scheduled-status['busy']-(scheduled-len(plans)),
        useful_deliveries=status['on_time'],effective_delivery_rate=status['on_time']/scheduled,
        unreleased=scheduled-len(plans),**status,
        scheduled_control_ticks=ticks,control_calls=ticks-skipped,control_skipped=skipped,
        control_calls_over_2ms=over,modeled_control_overruns=row['control_overruns'],
        returned_queue_excess=returned_excess,
        inverse_infeasible=_nonnegative(row['inverse_infeasible'],'inverse infeasible',True),
        inverse_unconverged=_nonnegative(row['inverse_unconverged'],'inverse unconverged',True),
        prediction_steps=_nonnegative(row['prediction_steps'],'prediction steps',True),
        maximum_one_step_prediction_error=_nonnegative(row['maximum_one_step_prediction_error'],'prediction error'))
    for key in EXCESSES:
        result[key]=_nonnegative(row[key],key)
    for key in VIOLATIONS:
        count=_nonnegative(row['violation_ticks'][key],key,True)
        first=row['first_violation_ticks'][key]
        if count>ticks or ((count==0 and first is not None) or
                           (count>0 and (type(first) is not int or not 1<=first<=ticks))):
            raise ValueError('Violation tick count or first occurrence is inconsistent')
        result[key+'_violation_ticks']=count
        result[key+'_violation_episode']=int(count>0)
    for key in ('position_m','heading_rad','speed_mps','yaw_rate_radps'):
        result['terminal_'+key]=_nonnegative(row['ending'][key],key)
    _timings(result,samples,unfinished=status['unfinished'])
    return result,samples


def group_summary(items):
    rows=[item[0] for item in items]
    timings={name:[value for _,times in items for value in times[name]] for name in TIMING_NAMES}
    result=dict(episodes=len(rows),successes=sum(r['success'] for r in rows),
        completed=sum(r['completed'] for r in rows),incomplete=sum(not r['completed'] for r in rows),
        mean_restricted_settle_s=_mean([r['restricted_settle_s'] for r in rows]),
        mean_execution_cost=_mean([r['execution_cost'] for r in rows]) if all(r['completed'] for r in rows) else None,
        mean_recorded_execution_cost=_mean([r['execution_cost'] for r in rows]),
        execution_cost_penalized=not all(r['completed'] for r in rows))
    for key in ('scheduled_releases','attempted_requests','useful_deliveries','unreleased',*COUNTS,
                'scheduled_control_ticks','control_calls','control_skipped','control_calls_over_2ms',
                'modeled_control_overruns','inverse_infeasible','inverse_unconverged','prediction_steps'):
        result[key]=sum(r[key] for r in rows)
    result['success_rate']=result['successes']/len(rows)
    result['effective_delivery_rate']=result['useful_deliveries']/result['scheduled_releases']
    result['control_service_overrun_rate']=result['control_calls_over_2ms']/result['control_calls'] if result['control_calls'] else None
    for key in (*EXCESSES,'returned_queue_excess','maximum_one_step_prediction_error'):
        result[key]=max(r[key] for r in rows)
    for key in VIOLATIONS:
        result[key+'_violation_ticks']=sum(r[key+'_violation_ticks'] for r in rows)
        result[key+'_violation_episodes']=sum(r[key+'_violation_episode'] for r in rows)
    for key in ('terminal_position_m','terminal_heading_rad','terminal_speed_mps','terminal_yaw_rate_radps'):
        result['mean_'+key]=_mean([r[key] for r in rows])
    _timings(result,timings,unfinished=result['unfinished'])
    return result


def summarize(rows, cases):
    grouped,stratified=defaultdict(list),defaultdict(list)
    per_episode=[];seen=set()
    for row in rows:
        identity=tuple(row[k] for k in (*KEYS,'case_id'))
        if identity in seen: raise ValueError('Duplicate episode')
        seen.add(identity)
        item=episode_summary(row,cases[row['case_id']]);per_episode.append(item[0])
        key=tuple(row[k] for k in KEYS);grouped[key].append(item)
        for factor,level in (('stratum',row['stratum']),('distance',row['distance']),
                             ('side',row['side']),('initial_speed_mps',cases[row['case_id']]['speed_mps'])):
            stratified[key+(factor,level)].append(item)
    groups=[dict(zip(KEYS,key))|group_summary(items) for key,items in sorted(grouped.items())]
    strata=[dict(zip(KEYS,key[:5]))|dict(factor=key[5],level=key[6])|group_summary(items)
            for key,items in sorted(stratified.items(),key=lambda x:str(x[0]))]
    zero_miss=[]
    for key,items in sorted(grouped.items()):
        chosen=[item for item in items if item[0]['control_calls_over_2ms']==0 and item[0]['control_skipped']==0]
        zero_miss.append(dict(zip(KEYS,key))|dict(total_episodes=len(items),diagnostic_only=True,
            subset='zero measured low-level service overruns and zero skipped control ticks',
            metrics=group_summary(chosen) if chosen else None))
    return dict(groups=groups,per_episode=per_episode,stratified=strata,zero_low_level_miss_diagnostic=zero_miss,
        timing_scope='Planner/reference and low-level services are measured separately; delivery is a sampled preemptive single-core scheduling model, not measured concurrent end-to-end latency. Total measured CPU is complete outer planner/reference CPU plus low-level CPU; simulation integration and offline setup are excluded.',
        cost_scope='Common physical task score; four-wheel command contribution uses half the sum of four squared targets, exactly retaining the two-side command semantics for repeated targets. Not electrical energy.',
        fixed_scope='N=12 is retained from the previous development selection to isolate execution-interface changes; it is not claimed optimal for the new interface.',
        violation_scope='Episode counts, 2 ms sampled violating ticks and maximum excesses are separate; zero sampled excess does not prove continuous-time safety.')


def _numeric_difference(first, second):
    """Maximum element difference; None denotes missing/incomparable shapes."""
    if first is None or second is None:
        return 0. if first is None and second is None else None
    if isinstance(first,dict) and isinstance(second,dict):
        if set(first)!=set(second): return None
        values=[_numeric_difference(first[key],second[key]) for key in first]
    elif isinstance(first,list) and isinstance(second,list):
        if len(first)!=len(second): return None
        values=[_numeric_difference(a,b) for a,b in zip(first,second,strict=True)]
    elif isinstance(first,(float,int)) and isinstance(second,(float,int)):
        if not math.isfinite(first) or not math.isfinite(second): return None
        return abs(float(first)-float(second))
    else:
        return None
    return max(values,default=0.) if all(value is not None for value in values) else None


def immediate_execution_identity(rows):
    """Compare complete 8 s Full/PACES executions only with immediate delivery.

    The applied trace hashes bind all four commanded wheels at every physical
    tick. Timers differ and are excluded because this phase imposes zero
    high-level delivery delay. This check never applies to modeled-delay runs.
    """
    if any(row['phase']!='immediate' for row in rows):
        raise ValueError('Complete execution identity applies only to immediate delivery')
    keyed={}
    for row in rows:
        if row['method']=='fixed': continue
        if row['method'] not in ('full','paces') or row['interface'] not in ('step','feedback'):
            raise ValueError('Unknown immediate identity arm')
        key=(row['interface'],row['case_id'])
        pair=keyed.setdefault(key,{})
        if row['method'] in pair:
            raise ValueError('Duplicate immediate Full/PACES execution')
        pair[row['method']]=row
    cohorts={interface:{case for mode,case in keyed if mode==interface} for interface in ('step','feedback')}
    if (len(keyed)!=96 or len(cohorts['step'])!=48 or cohorts['step']!=cohorts['feedback']
            or any(set(pair)!={'full','paces'} for pair in keyed.values())):
        raise ValueError('Execution identity requires all 96 interface/start pairs')
    pairs=[]
    for (interface,case),pair in sorted(keyed.items()):
        full,paces=pair['full'],pair['paces']
        checks={}
        for key in ('physics_trace_sha256','applied_trace_sha256'):
            checks[key]=(isinstance(full.get(key),str) and len(full[key])==64
                         and isinstance(paces.get(key),str) and full[key]==paces[key])
        checks['complete_8s_physics']=all(row.get('completed') is True and row.get('physics_ticks')==4000
                                         and row.get('scheduled_releases')==40 for row in (full,paces))
        differences={}
        for key in ('initial','final_qpos','final_qvel','execution_cost','settled_s','restricted_settle_s','success'):
            difference=_numeric_difference(full[key],paces[key]) if key in full and key in paces else None
            differences[key]=difference
            checks[key]=(difference==0. and full[key]==paces[key]) if difference is not None else False
        checks['complete_initial_state']=all(isinstance(row.get('initial'),dict)
            and all(isinstance(row['initial'].get(key),list) and bool(row['initial'][key])
                    for key in ('qpos','qvel','ctrl','observation')) for row in (full,paces))
        checks['complete_final_state']=all(isinstance(row.get(key),list) and bool(row[key])
            for row in (full,paces) for key in ('final_qpos','final_qvel'))
        fp,pp=full.get('plans'),paces.get('plans')
        checks['complete_release_census']=isinstance(fp,list) and isinstance(pp,list) and len(fp)==len(pp)==40
        plan_checks=[]
        queue_differences=[]
        objective_differences=[]
        if checks['complete_release_census']:
            for cycle,(a,b) in enumerate(zip(fp,pp,strict=True)):
                complete=all(all(key in plan for key in ('cycle','T','J','queue'))
                    and plan.get('status')=='on_time' and type(plan['T']) is int and plan['T']>0
                    and isinstance(plan['J'],(int,float)) and not isinstance(plan['J'],bool) and math.isfinite(plan['J'])
                    and isinstance(plan['queue'],list) and len(plan['queue'])==plan['T']
                    and all(isinstance(command,list) and len(command)==2
                            and all(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
                                    for value in command) for command in plan['queue']) for plan in (a,b))
                qdiff=_numeric_difference(a['queue'],b['queue']) if complete else None
                jdiff=_numeric_difference(a['J'],b['J']) if complete else None
                queue_differences.append(qdiff);objective_differences.append(jdiff)
                plan_checks.append(dict(cycle=cycle,complete_return=complete,
                    horizon_equal=complete and type(a['T']) is int and a['T']==b['T'],
                    objective_equal=complete and jdiff==0. and a['J']==b['J'],
                    complete_queue_equal=complete and qdiff==0. and a['queue']==b['queue'],
                    cycle_equal=complete and a['cycle']==b['cycle']==cycle,
                    queue_max_difference=qdiff,objective_difference=jdiff))
        checks['all_complete_high_level_returns']=(len(plan_checks)==40 and all(
            all(plan[key] for key in ('complete_return','horizon_equal','objective_equal','complete_queue_equal','cycle_equal'))
            for plan in plan_checks))
        numbers=[*differences.values(),*queue_differences,*objective_differences]
        maximum=max(numbers,default=0.) if all(value is not None for value in numbers) else None
        pairs.append(dict(interface=interface,case_id=case,passed=all(checks.values()),
            full_success=full.get('success'),paces_success=paces.get('success'),checks=checks,
            numerical_differences=differences,maximum_numerical_difference=maximum,release_checks=plan_checks))
    failures=[dict(interface=p['interface'],case_id=p['case_id'],failed_checks=[k for k,v in p['checks'].items() if not v])
              for p in pairs if not p['passed']]
    differences=[p['maximum_numerical_difference'] for p in pairs]
    return dict(schema=1,passed=not failures,expected_pairs=96,compared_pairs=len(pairs),
        matched_pairs=sum(p['passed'] for p in pairs),
        matched_successful_pairs=sum(p['passed'] and p['full_success'] is True for p in pairs),
        matched_failed_task_pairs=sum(p['passed'] and p['full_success'] is False for p in pairs),
        maximum_numerical_difference=max(differences) if all(v is not None for v in differences) else None,
        failures=failures,pairs=pairs,
        scope='Immediate-delivery Full/PACES only: complete 8 s physics, four-wheel applied-command hashes, initial/final state, task metrics and every high-level T/J/queue. Separate from the mandatory same-input audit; not applied to modeled-delay trajectories.')


def retain_immediate_execution_check(rows,path,archive_sha256):
    check=immediate_execution_identity(rows)
    check.update(archive_sha256=archive_sha256,
                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(path).write_text(json.dumps(check,indent=2,allow_nan=False)+'\n')
    if not check['passed']:
        raise ValueError(f"Immediate execution mismatch retained in {path}: {len(check['failures'])} pairs")
    return check


def validate_physics_proof(rows,replay,archive_sha256,*,require_cache=False):
    """Admit the final raw-bound execution proof, including grouped attribution.

    This rechecks published summaries against the original recorded population.
    Per-call state/cache equality remains established by the separately archived
    physical replay and its manifests; grouped statistics do not replace it.
    """
    if (replay.get('passed') is not True or type(replay.get('episodes')) is not int
            or replay['episodes']!=len(rows) or replay.get('failures')!=[]
            or replay.get('archive_sha256')!=archive_sha256):
        raise ValueError('Complete raw-bound physical replay is required')
    error=_nonnegative(replay.get('maximum_observation_error'),'physical replay observation error')
    if error>1e-8:
        raise ValueError('Physical replay observation error exceeds the frozen tolerance')
    groups=replay.get('attribution_groups')
    if not isinstance(groups,list) or not groups:
        raise ValueError('Final physical replay attribution groups are required')
    expected={}
    for row in rows:
        key=tuple(row[k] for k in KEYS)
        if row.get('completed') is not True:
            raise ValueError('Final physical proof requires complete original episodes')
        ticks=_nonnegative(row['physics_ticks'],'physical ticks',True)
        skipped=_nonnegative(row['control_skipped'],'skipped control ticks',True)
        overruns=_nonnegative(row['control_overruns'],'control overruns',True)
        if ticks!=4000 or skipped>ticks or overruns>ticks-skipped:
            raise ValueError('Physical replay control/tick census is invalid')
        if row['interface'] not in ('step','feedback') or (require_cache and row['interface']!='feedback'):
            raise ValueError('Physical proof interface differs from the study')
        if row['phase']!='measured' and (skipped or overruns):
            raise ValueError('Zero-delay physics cannot have modeled held-command events')
        held=skipped+overruns if row['phase']=='measured' else 0
        cells=(dict(legacy_step=ticks,feedback_updated=0,feedback_held=0)
               if row['interface']=='step' else
               dict(legacy_step=0,feedback_updated=ticks-held,feedback_held=held))
        group=expected.setdefault(key,dict(episodes=0,ticks=0,feedback_calls=0,
            category_ticks=dict.fromkeys(ATTRIBUTION_CATEGORIES,0),
            violations=dict.fromkeys(VIOLATIONS,0),peaks=dict.fromkeys(VIOLATIONS,0.),
            inverse_infeasible=0,inverse_unconverged=0))
        group['episodes']+=1;group['ticks']+=ticks
        group['feedback_calls']+=ticks-skipped if row['interface']=='feedback' else 0
        for category,count in cells.items():group['category_ticks'][category]+=count
        for kind in VIOLATIONS:
            count=_nonnegative(row['violation_ticks'][kind],kind+' raw violation count',True)
            peak=_nonnegative(row[PHYSICAL_EXCESS_FIELDS[kind]],kind+' raw maximum')
            if count>ticks or bool(count)!=(peak>0):
                raise ValueError('Original sampled violation count and peak disagree')
            group['violations'][kind]+=count;group['peaks'][kind]=max(group['peaks'][kind],peak)
        for status in ('inverse_infeasible','inverse_unconverged'):
            value=_nonnegative(row[status],status,True)
            if value>(ticks-skipped if row['interface']=='feedback' else 0):
                raise ValueError('Raw inverse status exceeds the executed feedback-call census')
            group[status]+=value
    if len(groups)!=len(expected):
        raise ValueError('Missing or extra physical attribution groups')
    seen=set()
    for actual in groups:
        if not isinstance(actual,dict) or any(k not in actual for k in KEYS):
            raise ValueError('Physical attribution group lacks its full identity')
        if any(type(actual[k]) is not (int if k=='budget_ms' else str) for k in KEYS):
            raise ValueError('Physical attribution group identity has invalid types')
        key=tuple(actual[k] for k in KEYS)
        if key not in expected or key in seen:
            raise ValueError('Unknown or duplicate physical attribution group')
        seen.add(key);wanted=expected[key]
        if actual.get('complete_attribution') is not True:
            raise ValueError('Incomplete physical attribution cannot be admitted')
        counters=dict(episodes=wanted['episodes'],verified_episodes=wanted['episodes'],
            failed_episodes=0,scheduled_physics_ticks=wanted['ticks'],verified_physics_ticks=wanted['ticks'],
            audited_feedback_calls=wanted['feedback_calls'])
        for field,value in counters.items():
            if _nonnegative(actual.get(field),field,True)!=value:
                raise ValueError('Physical attribution population or feedback-call census differs')
        if 'cache_identity_checks' not in actual:
            raise ValueError('Physical proof must declare its cache-audit scope')
        if require_cache:
            if _nonnegative(actual['cache_identity_checks'],'cache identity checks',True)!=wanted['feedback_calls']:
                raise ValueError('Incomplete full-history cache identity audit')
        elif actual['cache_identity_checks'] is not None:
            raise ValueError('The uncached study cannot claim a cross-tick cache audit')
        for field,values in (('raw_violation_ticks',wanted['violations']),('raw_maximum_excess',wanted['peaks'])):
            if not isinstance(actual.get(field),dict) or set(actual[field])!=set(VIOLATIONS):
                raise ValueError('Incomplete raw physical attribution metrics')
            for kind,value in values.items():
                if _nonnegative(actual[field][kind],field,field=='raw_violation_ticks')!=value:
                    raise ValueError('Physical proof raw counts or peaks differ from the archive')
        attribution=actual.get('attribution')
        if not isinstance(attribution,dict) or set(attribution)!=set(ATTRIBUTION_CATEGORIES):
            raise ValueError('Missing or extra physical execution categories')
        totals=dict.fromkeys(VIOLATIONS,0);peaks=dict.fromkeys(VIOLATIONS,0.)
        for category,cell in attribution.items():
            if not isinstance(cell,dict):raise ValueError('Malformed physical attribution cell')
            ticks=_nonnegative(cell.get('physics_ticks'),'category physical ticks',True)
            if ticks!=wanted['category_ticks'][category]:
                raise ValueError('Updated/held/legacy tick attribution differs from raw scheduling')
            for field in ('violation_ticks','maximum_excess'):
                if not isinstance(cell.get(field),dict) or set(cell[field])!=set(VIOLATIONS):
                    raise ValueError('Incomplete category physical metrics')
            for kind in VIOLATIONS:
                count=_nonnegative(cell['violation_ticks'][kind],'category violation count',True)
                peak=_nonnegative(cell['maximum_excess'][kind],'category raw maximum')
                if count>ticks or bool(count)!=(peak>0):
                    raise ValueError('Category physical count or maximum is inconsistent')
                totals[kind]+=count;peaks[kind]=max(peaks[kind],peak)
            for field,status in (('applied_infeasible_calls','inverse_infeasible'),
                                 ('applied_unconverged_calls','inverse_unconverged')):
                value=_nonnegative(cell.get(field),field,True)
                if value>min(ticks,wanted[status]) or (category!='feedback_updated' and value):
                    raise ValueError('Applied inverse status exceeds recorded fresh-result census')
        if totals!=wanted['violations'] or peaks!=wanted['peaks']:
            raise ValueError('Category physical totals or maxima differ from the original archive')
    return True


def load_admitted(data, registration=None):
    from . import run
    path=Path(data);registry=Path(registration) if registration else run.HERE/'registration.json'
    frozen,meta,rows=run.load_archive(path,registry)
    if any(row['phase']!=meta['phase'] for row in rows):
        raise ValueError('Episode phases differ from the archived campaign')
    replay=run.read(path/'verification.json')
    if (replay.get('passed') is not True or replay.get('episodes')!=len(rows)
            or replay.get('failures')!=[] or replay.get('archive_sha256')!=meta['archive_sha256']):
        raise ValueError('Complete raw-bound physical replay is required')
    identity=None
    if meta['phase']!='development':
        identity=run.read(path/'same_input_check.json')
        attempts=sum('requested_x0' in p for r in rows for p in r['plans'])
        if (identity.get('passed') is not True or identity.get('failures')!=[]
                or identity.get('archive_sha256')!=meta['archive_sha256']
                or identity.get('audited_requests')!=attempts
                or identity.get('audit_sha256')!=run.digest(path/'same_input.jsonl.gz')):
            raise ValueError('Complete raw-bound same-input audit is required')
    validate_physics_proof(rows,replay,meta['archive_sha256'],require_cache=False)
    execution_identity=None
    if meta['phase']=='immediate':
        check_path=path/'immediate_execution_check.json'
        checked=retain_immediate_execution_check(rows,check_path,meta['archive_sha256'])
        execution_identity={key:value for key,value in checked.items() if key not in ('pairs','failures')}
        execution_identity['check_sha256']=run.digest(check_path)
    report=summarize(rows,{case['case_id']:case for case in frozen['cases']})
    report['provenance']=dict(phase=meta['phase'],raw_sha256=meta['archive_sha256'],
        registration_sha256=run.digest(registry),script_sha256=run.digest(__file__),
        physics=replay,identity=identity,immediate_execution_identity=execution_identity,
        runtime_before=meta['runtime_before'],runtime_after=meta['runtime_after'],
        shared_host=meta['shared_host'],exclusive_timing=meta['exclusive_timing'],scheduling=meta['scheduling'],
        admission_scope='Engineering development admission only' if meta['phase']=='development' else 'Complete registered census, physical replay and same-input audit')
    return report


def write_report(report,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for filename,key in (('summary.csv','groups'),('per_episode.csv','per_episode'),('stratified.csv','stratified')):
        with (out/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(report[key][0]),lineterminator='\n')
            writer.writeheader();writer.writerows(report[key])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--registration',type=Path)
    args=parser.parse_args()
    report=load_admitted(args.data,args.registration)
    write_report(report,args.out)
    print(json.dumps(dict(groups=len(report['groups']),episodes=len(report['per_episode']),scope=report['provenance']['admission_scope'])))
