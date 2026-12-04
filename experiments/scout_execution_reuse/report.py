"""Admitted reporting for the frozen execution-reuse campaign.

Statistics retain the prior study's physical and timing definitions. Admission
uses this campaign's registry and raw/replay/same-input audit; no earlier
campaign timings are pooled into the current controller comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from experiments.scout_actuation import report as previous

COUNTS = previous.COUNTS
VIOLATIONS = previous.VIOLATIONS
EXCESSES = previous.EXCESSES
summarize = previous.summarize
write_report = previous.write_report
_numeric_difference = previous._numeric_difference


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
        if row['method'] not in ('full','paces') or row['interface'] not in ('feedback',):
            raise ValueError('Unknown immediate identity arm')
        key=(row['interface'],row['case_id'])
        pair=keyed.setdefault(key,{})
        if row['method'] in pair:
            raise ValueError('Duplicate immediate Full/PACES execution')
        pair[row['method']]=row
    cohorts={interface:{case for mode,case in keyed if mode==interface} for interface in ('feedback',)}
    if (len(keyed)!=48 or len(cohorts['feedback'])!=48
            or any(set(pair)!={'full','paces'} for pair in keyed.values())):
        raise ValueError('Execution identity requires all 48 feedback/start pairs')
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
    return dict(schema=1,passed=not failures,expected_pairs=48,compared_pairs=len(pairs),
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


def load_admitted(data, registration=None):
    from . import run
    path=Path(data)
    registry=Path(registration) if registration else run.HERE/'registration.json'
    frozen,meta,rows=run.load_archive(path,registry)
    expected={'development':24,'immediate':144,'measured':576}
    phase=meta['phase']
    if phase not in expected or len(rows)!=expected[phase]:
        raise ValueError('Incomplete execution-reuse campaign census')
    if any(row['phase']!=phase or row['interface']!='feedback' for row in rows):
        raise ValueError('Execution reuse requires only the registered feedback interface')
    replay=run.read(path/'verification.json')
    if (replay.get('passed') is not True or replay.get('episodes')!=len(rows)
            or replay.get('failures')!=[] or replay.get('archive_sha256')!=meta['archive_sha256']):
        raise ValueError('Complete raw-bound physical replay is required')
    identity=None
    if phase!='development':
        identity=run.read(path/'same_input_check.json')
        attempts=sum('requested_x0' in p for r in rows for p in r['plans'])
        if (identity.get('passed') is not True or identity.get('failures')!=[]
                or identity.get('archive_sha256')!=meta['archive_sha256']
                or identity.get('audited_requests')!=attempts
                or identity.get('audit_sha256')!=run.digest(path/'same_input.jsonl.gz')):
            raise ValueError('Complete raw-bound same-input audit is required')
    previous.validate_physics_proof(rows,replay,meta['archive_sha256'],require_cache=True)
    execution_identity=None
    if phase=='immediate':
        check_path=path/'immediate_execution_check.json'
        checked=retain_immediate_execution_check(rows,check_path,meta['archive_sha256'])
        execution_identity={key:value for key,value in checked.items() if key not in ('pairs','failures')}
        execution_identity['check_sha256']=run.digest(check_path)
    report=summarize(rows,{case['case_id']:case for case in frozen['cases']})
    report['controller_scope']=('Feedback execution with warm initialization and safeguarded secant '
        'Jacobian reuse. The previous QP, certificate policy, constraints, inverse tolerance, task '
        'thresholds and Fixed N=12 are retained. Physical safety changes belong to the shared '
        'execution interface, not PACES. Earlier campaigns are not contemporaneous timing controls.')
    report['held_command_scope']=('In measured runs, each control overrun holds the previously applied '
        'four-wheel command; control_skipped records releases skipped while its service debt clears. '
        'Both kinds of held-command events stay in all full-population statistics.')
    report['provenance']=dict(phase=phase,raw_sha256=meta['archive_sha256'],
        registration_sha256=run.digest(registry),script_sha256=run.digest(__file__),
        statistics_script_sha256=run.digest(previous.__file__),
        physics=replay,identity=identity,immediate_execution_identity=execution_identity,
        runtime_before=meta['runtime_before'],runtime_after=meta['runtime_after'],
        shared_host=meta['shared_host'],exclusive_timing=meta['exclusive_timing'],scheduling=meta['scheduling'],
        admission_scope='Engineering development admission only' if phase=='development' else
            'Complete registered census, physical replay, same-input audit and immediate execution identity where applicable')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--registration',type=Path)
    args=parser.parse_args()
    result=load_admitted(args.data,args.registration)
    write_report(result,args.out)
    print(json.dumps(dict(groups=len(result['groups']),episodes=len(result['per_episode']),
                         scope=result['provenance']['admission_scope'])))
