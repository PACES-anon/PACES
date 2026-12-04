"""Read-only raw diagnostics for the declared causal/costate development cohort.

P95 uses the registered NumPy linear quantile: sorted position (n-1)*0.95,
with both adjacent support requests and interpolation weights archived.
Percent changes are 100*(candidate/comparator-1); zero denominators are unknown.
Executed cost is the sum of complete original four-second physical costs,
not the planning arrival-price objective. The first-command metric uses the
actual cycle-0 installation event (tick 1 for measured runs), not its schedule.

All failed requests and SQP/GN attempts remain in the population. Any missing
timing/work value prevents that aggregate from being claimed complete; no
surviving subset or zero imputation replaces it. Proposal IPM iterations and
refinement SQP iterations are separate counters. Nested policy/refiner/attempt
timers and observed GC must not be added or subtracted to invent a latency.

The historical group helper applies a PACES-only planning-price contract to
fixed SQP. Preserve its original field under registered_summary_metrics and
independently validate every fixed queue with the unchanged fixed branch;
arm_contracts_passed is the applicable contract. Native KKT remains its fresh
original 1e-6 convergence test, including usable but unconverged status 2.

Reconstruct summaries in copied scratch evidence, never an original archive.
This module is outside the measured numerical closure and selects no winner.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from . import costate_development as campaign
from experiments.dispatch_latency.audit_policy import acceptance
from experiments.first_tick.run import timing_valid
from experiments.shared_face.engineering.probe import bound_work

read,write,digest=campaign.read,campaign.write,campaign.digest


def finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and np.isfinite(value)


def aggregate(values,scale=1.):
    """Missing observations remain unknown; do not summarize a surviving subset."""
    values=list(values);known=[float(v)/scale for v in values if finite(v)]
    result={'observations':len(values),'known':len(known),'unknown':len(values)-len(known)}
    complete=bool(values) and len(known)==len(values)
    result.update({key:(float(fun(known)) if complete else None) for key,fun in (
        ('sum',np.sum),('min',np.min),('p50',np.median),('p95',lambda a:np.quantile(a,.95)),('max',np.max))})
    return result


def all_count(values):
    values=list(values)
    return sum(values) if all(type(v) is int and v>=0 for v in values) else None


def work(record,mode):
    """All recorded attempts, including failed exact and GN fallback attempts."""
    attempts=record.get('refinement_attempts')
    valid_attempts=isinstance(attempts,list) and bool(attempts) and all(isinstance(a,dict) for a in attempts)
    attempts=attempts if valid_attempts else []
    known=bool(valid_attempts and record.get('refinement_work_complete') is True and
               all(a.get('work_recorded') is True for a in attempts))
    sqp=all_count(a.get('iterations') for a in attempts) if known else None
    qps=all_count(a.get('qps') for a in attempts) if known else None
    traces=record.get('search_trace')
    if mode==campaign.FIXED:
        candidate_solves=0;candidate_ipm=0;certificate=None
        declared_refinement=record.get('qps');proposal_consistent='proposal_qps' not in record
    else:
        valid=isinstance(traces,list) and bool(traces) and all(isinstance(t,dict) for t in traces)
        candidate_solves=all_count(t.get('candidate_solves') for t in traces) if valid else None
        solves=[s for t in traces for s in t.get('solved',[])] if valid else []
        candidate_ipm=all_count(s.get('iterations') for s in solves) if valid and len(solves)==candidate_solves else None
        try:certificate=bound_work(record)
        except Exception as exc:certificate={'all_work_known':False,'matrix_stages':None,'diagnostic_error':str(exc)}
        declared_refinement=record.get('refinement_qps')
        proposal_consistent=candidate_solves is not None and record.get('proposal_qps')==candidate_solves
    accounting=bool(known and candidate_solves is not None and proposal_consistent and
                    qps==declared_refinement and record.get('qps')==candidate_solves+qps)
    return {'candidate_qp_solves':candidate_solves,'candidate_ipm_iterations':candidate_ipm,
        'all_refinement_qps':qps,'all_refinement_sqp_iterations':sqp,
        'refinement_attempt_count':len(attempts) if valid_attempts else None,
        'exact_attempts':sum(a.get('backend')=='EXACT' for a in attempts) if valid_attempts else None,
        'gn_attempts':sum(a.get('backend')=='GAUSS_NEWTON' for a in attempts) if valid_attempts else None,
        'failed_attempts':sum(a.get('error') is not None or a.get('status') not in (0,2) for a in attempts) if valid_attempts else None,
        'iteration_limit_attempts':sum(a.get('iteration_limit') is True for a in attempts) if valid_attempts else None,
        'all_attempt_solver_ms':aggregate((a.get('solver_time_s') for a in attempts),scale=.001),
        'all_attempt_wall_ms':aggregate((a.get('wall_ns') for a in attempts),scale=1e6),
        'all_attempts_recorded':known,'proposal_refinement_qp_accounting_matches':accounting,
        'final_attempt_iterations':record.get('iterations'),'fallback_invoked':record.get('refinement_fallback'),
        'attempts':deepcopy(attempts),'certificate':certificate,
        'scope':'Reported SQP iterations and proposal IPM iterations are distinct counters; they are not interchangeable work units. Attempt totals include failed exact/GN work once.'}


def request_record(ep,plan,episode_index,plan_index):
    identity={k:ep[k] for k in ('candidate','kind','phase','budget_ms','case_id','start_id','condition')}
    valid=timing_valid(plan)
    components={label:deepcopy(plan.get(label)) for label in ('policy_component_ns','policy_component_cpu_ns','component_ns')}
    try:quality=acceptance(plan)
    except Exception as exc:quality={'contract_passed':False,'native_kkt_converged':False,'diagnostic_error':str(exc)}
    # The original PACES acceptance helper has an arrival-price requirement,
    # which is not a fixed-horizon requirement. Do not label the fixed arm failed.
    price_scope='PACES arrival-price contract' if ep['candidate']!=campaign.FIXED else 'Fixed N=30: no PACES arrival-price contract'
    quality['contract_scope']=price_scope
    quality['arm_contract_passed']=quality['contract_passed']
    if ep['candidate']==campaign.FIXED:
        quality['paces_price_contract_applicable']=False
        try:
            if 'error' in plan:raise ValueError('Fixed request returned an error')
            campaign.check_queue(plan['state'],plan,campaign.FIXED)
            quality['arm_contract_passed']=True
        except Exception as exc:quality.update(arm_contract_passed=False,arm_contract_diagnostic_error=str(exc))
    else:quality['paces_price_contract_applicable']=True
    cold=(not plan['warm_started'] if type(plan.get('warm_started')) is bool else None) if ep['candidate']==campaign.FIXED else plan.get('previous_controls') is None
    return identity|{'episode_index':episode_index,'plan_index':plan_index,'cycle':plan.get('cycle'),
        'first_request':plan.get('cycle')==0,'cold':cold,
        'delivery_status':plan.get('delivery_status'),'release_tick':plan.get('release_tick'),
        'scheduled_install_tick':plan.get('scheduled_install_tick'),
        'actual_install_ticks':[event['tick'] for event in ep['installed'] if event['cycle']==plan.get('cycle')],
        'horizon':plan.get('T'),'status':plan.get('status'),'error':plan.get('error'),
        'wall_ms':plan.get('wall_ns')/1e6 if finite(plan.get('wall_ns')) else None,
        'thread_cpu_ms':plan.get('thread_cpu_ns')/1e6 if finite(plan.get('thread_cpu_ns')) else None,
        'wall_minus_thread_cpu_ms':plan.get('wall_minus_thread_cpu_ns')/1e6 if finite(plan.get('wall_minus_thread_cpu_ns')) else None,
        'timing_valid':valid,'gc_collection_ns':plan.get('gc_collection_ns'),
        'gc_collections':plan.get('gc_collections'),'gc_generation_ns':plan.get('gc_generation_ns'),
        'voluntary_context_switches':plan.get('voluntary_context_switches'),
        'involuntary_context_switches':plan.get('involuntary_context_switches'),
        'costate_prepare_ns':plan.get('costate_prepare_ns'),
        'certificate_ns':plan.get('certificate_ns'),'backend_wall_ns':plan.get('backend_wall_ns'),
        'components':components,'quality':quality,'work':work(plan,ep['candidate'])}


def quantile_support(records,population='all'):
    if population not in ('all','first','later','warm'):raise ValueError('Unknown percentile population')
    chosen=[r for r in records if population=='all' or population=='first' and r['first_request'] or
            population=='later' and not r['first_request'] or population=='warm' and r.get('cold') is False]
    valid=bool(chosen) and all(r['timing_valid'] and finite(r['wall_ms']) for r in chosen)
    result={'population':population,'count':len(chosen),'all_timing_known':valid,'p95_ms':None,'support':[]}
    if not valid:return result
    ordered=sorted(chosen,key=lambda r:(r['wall_ms'],r['episode_index'],r['plan_index']))
    position=(len(ordered)-1)*.95;lo,hi=math.floor(position),math.ceil(position);fraction=position-lo
    result['p95_ms']=float(np.quantile([r['wall_ms'] for r in ordered],.95))
    for index,weight in ((lo,1.-fraction),(hi,fraction)):
        if weight==0.:continue
        result['support'].append({'sorted_index_zero_based':index,'rank_one_based':index+1,'interpolation_weight':weight,'request':ordered[index]})
    return result


def group(episodes,records,kind):
    metrics=campaign.frozen.group_metrics(episodes,kind)
    registered_metrics=deepcopy(metrics)
    fixed=bool(episodes) and episodes[0]['candidate']==campaign.FIXED
    if fixed:metrics['contracts_passed']=None
    populations={name:quantile_support(records,name) for name in ('all','first','later','warm')}
    if metrics['p95_ms']!=populations['all']['p95_ms'] or metrics['first_p95_ms']!=populations['first']['p95_ms']:
        raise ValueError('Raw percentile support does not reproduce the registered statistic')
    fields=('candidate_qp_solves','candidate_ipm_iterations','all_refinement_qps','all_refinement_sqp_iterations',
            'refinement_attempt_count','exact_attempts','gn_attempts','failed_attempts','iteration_limit_attempts')
    work_totals={name:aggregate(r['work'][name] for r in records) for name in fields}
    work_totals['unknown_attempt_requests']=sum(not r['work']['all_attempts_recorded'] for r in records)
    work_totals['qp_accounting_mismatches']=sum(not r['work']['proposal_refinement_qp_accounting_matches'] for r in records)
    for name in ('all_attempt_solver_ms','all_attempt_wall_ms'):
        work_totals[name]=aggregate(r['work'][name]['sum'] if r['work']['all_attempts_recorded'] else None for r in records)
    work_totals['certificate_unknown_requests']=sum(r['work']['certificate'] is not None and not r['work']['certificate']['all_work_known'] for r in records)
    work_totals['certificate_matrix_stages']=aggregate(
        None if r['work']['certificate'] is None else r['work']['certificate']['matrix_stages'] if r['work']['certificate']['all_work_known'] else None for r in records)
    durations={name:aggregate(r.get(name) for r in records) for name in ('wall_ms','thread_cpu_ms','wall_minus_thread_cpu_ms')}
    durations['gc_ms']=aggregate((r.get('gc_collection_ns') for r in records),1e6)
    durations['first_wall_ms']=aggregate(r['wall_ms'] for r in records if r['first_request'])
    for scope in ('policy_component_ns','policy_component_cpu_ns','component_ns'):
        keys=sorted({k for r in records for k in (r['components'].get(scope) or {})})
        durations[scope+'_in_ms']={k:aggregate(((r['components'].get(scope) or {}).get(k) for r in records),1e6) for k in keys}
    first=[r for r in records if r['first_request']]
    ticks=Counter(str(r['actual_install_ticks']) for r in first)
    return {'metrics':metrics,'registered_summary_metrics':registered_metrics,
        'arm_contracts_passed':sum(r['quality']['arm_contract_passed'] is True for r in records),
        'duration_statistics':durations,'work_statistics':work_totals,'p95_support':populations,
        'first_request_count':len(first),'first_above_5_ms':sum(r['wall_ms']>5 for r in first if finite(r['wall_ms'])),
        'first_latency_unknown':sum(not finite(r['wall_ms']) for r in first),'actual_first_install_ticks':dict(ticks),
        'effective_delivery_fraction':metrics['on_time']/metrics['requests'] if metrics['requests'] else None,
        'success_fraction':metrics['successes']/metrics['episodes'] if metrics['episodes'] else None,
        'kkt_fraction':metrics['native_converged']/metrics['requests'] if metrics['requests'] else None,
        'common_four_second_cost_sum':metrics['total_cost'],
        'common_four_second_cost_mean':metrics['total_cost']/metrics['episodes'] if metrics['total_cost'] is not None and metrics['episodes'] else None,
        'cost_population':'Original four-second physical stage/terminal cost; incomplete episodes remain unknown',
        'contract_scope':'Fixed price contract is inapplicable; native KKT and full physical replay remain checked' if fixed else 'Original PACES return contract'}


def difference(new,old):
    valid=finite(new) and finite(old)
    return {'candidate':new,'comparator':old,'delta':new-old if valid else None,
            'relative_percent':100*(new/old-1) if valid and old!=0 else None}


def reconstruct(data):
    """Copy bound evidence, rebuild only in scratch, never hardlink writable outputs."""
    data=Path(data);registration=read(data/'registration.json');completion=read(data/'completion.json')
    names={'registration.json','completion.json',*completion['files']}
    names|={'mechanism/'+name for name in registration['mechanism_files']}
    before={name:digest(data/name) for name in names}
    with TemporaryDirectory(prefix='costate-report-') as temporary:
        scratch=Path(temporary)
        for name in sorted(names):
            target=scratch/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(data/name,target)
        rebuilt=campaign.summarize(scratch)
        equality=(scratch/'summary.json').read_bytes()==(data/'summary.json').read_bytes()
        saved_diagnostics=data/'audit_diagnostics.json.gz'
        diagnostic_equal=saved_diagnostics.is_file() and (scratch/'audit_diagnostics.json.gz').read_bytes()==saved_diagnostics.read_bytes()
    unchanged=all(digest(data/name)==expected for name,expected in before.items())
    if not equality or not diagnostic_equal or not unchanged:raise ValueError('Independent summary reconstruction or immutable archive check failed')
    return rebuilt,{'summary_byte_equal':equality,'audit_diagnostics_byte_equal':diagnostic_equal,
                    'bound_original_files_unchanged':unchanged,'bound_files_checked':len(before)}


def csv_file(path,rows):
    rows=list(rows);keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,separators=(',',':'),sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def collect(data):
    data=Path(data);summary,reproduction=reconstruct(data);registration=read(data/'registration.json');manifest=read(data/'manifest.json')
    episodes=list(campaign.frozen.archive_rows(data));groups=defaultdict(list);requests=defaultdict(list);all_records=[];episode_rows=[]
    for i,ep in enumerate(episodes):
        key=(ep['candidate'],ep['kind'],ep['phase'],ep['budget_ms']);groups[key].append(ep)
        for j,plan in enumerate(ep['plans']):
            if plan['delivery_status']=='busy':continue
            record=request_record(ep,plan,i,j);requests[key].append(record);all_records.append(record)
        episode_rows.append({k:ep.get(k) for k in ('candidate','kind','phase','budget_ms','case_id','start_id','condition','success','completed',
            'exit','elapsed_ticks','endpoint_errors','invalid_requests','applied_violating_motor_samples','cost_is_full_duration','observed_cost','observed_stage_cost','selection_cost')}|
            {'episode_index':i,'scheduled_requests':len(ep['plans']),'busy_requests':sum(p['delivery_status']=='busy' for p in ep['plans']),
             'first_actual_install_ticks':[e['tick'] for e in ep['installed'] if e['cycle']==0]})
    names=tuple(sorted(registration['candidates']))+(campaign.PREVIOUS,campaign.FIXED)
    rows=[];lookup={}
    for name in names:
        for kind,phase,budget in campaign.frozen.GROUPS:
            key=(name,kind,phase,budget);value=group(groups[key],requests[key],kind)
            row={'candidate':name,'kind':kind,'phase':phase,'budget_ms':budget,**value};rows.append(row);lookup[key]=row
    # Each archived summary is independently reconstructed above. Recheck the
    # raw census and original per-group metrics instead of trusting plot tables.
    for name,candidate in summary['candidates'].items():
        for saved in candidate['groups']:
            kind,phase,budget=(saved[k] for k in ('kind','phase','budget_ms'))
            for label,mode in (('candidate',name),('previous_paces',campaign.PREVIOUS),('fixed_refined',campaign.FIXED)):
                raw=lookup[(mode,kind,phase,budget)]['registered_summary_metrics']
                if raw!=saved[label]:raise ValueError('Raw metrics differ from independently rebuilt summary')
    comparisons=[]
    for name in names:
        for comparator in (campaign.PREVIOUS,campaign.FIXED):
            if comparator==name:continue
            for kind,phase,budget in campaign.frozen.GROUPS:
                new,old=lookup[(name,kind,phase,budget)],lookup[(comparator,kind,phase,budget)]
                values={field:difference(new['metrics'][field],old['metrics'][field]) for field in
                    ('p95_ms','first_p95_ms','first_tick','on_time','successes','native_converged','raw_violations','applied_violations','total_cost')}
                comparisons.append({'candidate':name,'comparator':comparator,'kind':kind,'phase':phase,'budget_ms':budget,'metrics':values,
                    'pairing_scope':'Matched start/condition labels; feedback states can differ after actual delivery. This is not a same-input timing comparison.'})
    count={'episodes':len(episodes),'manifest_episodes':manifest['episodes'],'expected_episodes':len(registration['schedule']),
        'scheduled_requests':sum(len(ep['plans']) for ep in episodes),'executed_requests':len(all_records),
        'busy_requests':sum(p['delivery_status']=='busy' for ep in episodes for p in ep['plans']),
        'expected_scheduled_requests':20*len(registration['schedule'])}
    if count['episodes']!=count['manifest_episodes'] or count['scheduled_requests']!=count['executed_requests']+count['busy_requests']:
        raise ValueError('Raw episode/request census is inconsistent')
    result={'schema':1,'role':'read_only_development_diagnostics','registration_sha256':digest(data/'registration.json'),
        'manifest_sha256':digest(data/'manifest.json'),'summary_sha256':digest(data/'summary.json'),
        'report_source_sha256':digest(__file__),'independent_reproduction':reproduction,'census':count,
        'common_gates':summary['common_gates'],'candidates':{name:{k:row[k] for k in ('declaration','quality_gates','cost_gates','latency_gates','development_gates_passed')} for name,row in summary['candidates'].items()},
        'development_passed':summary['development_passed'],'groups':rows,'comparisons':comparisons,
        'selected_candidate_id':None,'selection_performed':False,'formal_admission_performed':False,
        'scope':'Original eight development starts only. All candidates, groups, failed gates and partial outcomes are retained. No formal winner is selected.',
        'timing_accounting':'Policy, refiner and attempt timers are nested scopes and must not be added together. GC is observed inside wall time, not subtracted. No worker IPC is inside an episode; no claim of whole-host exclusivity.',
        'work_accounting_source_sha256':digest(Path(bound_work.__code__.co_filename))}
    return result,all_records,episode_rows


def markdown(result):
    lines=['# Causal/costate development diagnostics','',result['scope'],'',
        'Independent reconstruction reproduced the registered summary and audit diagnostics byte for byte. Raw census: '+json.dumps(result['census'],sort_keys=True)+'.','',
        '| Method | Order | Budget (ms) | P95 (ms) | First P95 (ms) | First tick | Delivery | Success | Native KKT | Raw / applied violations | Four-second cost sum |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v):return 'unknown' if v is None else f'{v:.6g}' if isinstance(v,float) else str(v)
    for row in result['groups']:
        m=row['metrics']
        lines.append('| '+' | '.join(map(fmt,(row['candidate'],row['kind']+'/'+row['phase'],row['budget_ms'],m['p95_ms'],m['first_p95_ms'],
            f"{m['first_tick']}/{m['episodes']}",f"{m['on_time']}/{m['requests']}",f"{m['successes']}/{m['episodes']}",f"{m['native_converged']}/{m['requests']}",
            f"{fmt(m['raw_violations'])} / {m['applied_violations']}",m['total_cost'])))+' |')
    lines.extend(['','## Registered gates',''])
    for name,row in result['candidates'].items():
        failed={section:[key for key,passed in row[section].items() if not passed] for section in ('quality_gates','cost_gates','latency_gates')}
        lines.append('- '+name+': '+('all development gates passed' if row['development_gates_passed'] else 'failed')+'; '+json.dumps(failed,sort_keys=True)+'.')
    lines.extend(['',result['timing_accounting'],'',
        'The report includes every exact-SQP and GN attempt recorded by the controller. Missing counts remain unknown; equal iteration counts do not establish equal instruction work. P95 support rows include CPU, GC, context switches and nested component timers. Fixed SQP does not carry the PACES planning-price contract.',
        '','The six-pass same-input diagnostic is a separate campaign. These closed-loop observations pair initial conditions and disturbances, not necessarily the later feedback states.'])
    return '\n'.join(lines)+'\n'


def run(data,out):
    data,out=Path(data),Path(out)
    if out.exists():raise FileExistsError('Use a fresh report-only output directory')
    result,records,episodes=collect(data);out.mkdir(parents=True)
    write(out/'report.json',result);(out/'diagnosis.md').write_text(markdown(result))
    group_rows=[];support=[]
    for g in result['groups']:
        identity={k:g[k] for k in ('candidate','kind','phase','budget_ms')}
        group_rows.append(identity|g['metrics']|{k:g[k] for k in ('arm_contracts_passed','first_above_5_ms','first_latency_unknown','common_four_second_cost_mean','effective_delivery_fraction','success_fraction','kkt_fraction')}|
                          {'registered_paces_contracts_passed':g['registered_summary_metrics']['contracts_passed'],'work_statistics':g['work_statistics']})
        for population,value in g['p95_support'].items():
            for item in value['support']:support.append(identity|{'population':population,'p95_ms':value['p95_ms'],**item})
    csv_file(out/'groups.csv',group_rows);csv_file(out/'comparisons.csv',result['comparisons']);csv_file(out/'episodes.csv',episodes)
    csv_file(out/'p95_support.csv',support)
    from experiments.cpu_latency.engineering.report import write_compressed
    compressed=write_compressed(out/'requests.json.gz',records)
    plot={'schema':1,'registration_sha256':result['registration_sha256'],'groups':group_rows,
          'comparisons':result['comparisons'],'gates':result['candidates'],'selection_performed':False}
    write(out/'plot_data.json',plot)
    artifacts={p.name:digest(p) for p in out.iterdir() if p.is_file()}
    write(out/'completion.json',{'schema':1,'report_source_sha256':digest(__file__),'data_registration_sha256':result['registration_sha256'],
        'files':artifacts,'request_archive':compressed,'rendered_figures':False,'selected_candidate_id':None})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();result=run(args.data,args.out)
    print(json.dumps({'census':result['census'],'development_passed':result['development_passed'],'selection_performed':False},indent=2))


if __name__=='__main__':main()
