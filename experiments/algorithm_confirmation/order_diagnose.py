"""Report-only order diagnosis from every archived formal request.

Quantile support uses the original linear P95, not a selected worst request.
Cross-order comparisons pair case/condition/budget/cycle labels and explicitly
check complete restored inputs and complete output arrays before describing
any observations as identical. Recorded counters are not an instruction trace:
unchanged SQP iteration counts alone do not establish unchanged native work.
CPU/component/GC/context-switch observations characterize a regression but do
not identify a hardware cause without an independent intervention or PMU data.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

from . import run,report
from experiments.algorithm_latency.engineering.costate_development_report import aggregate,quantile_support,csv_file
from experiments.shared_face.engineering.probe import bound_work
from experiments.execution_tail.audit import value_hash
from experiments.first_tick.run import timing_valid

read,write,digest=report.read,report.write,report.digest
ARRAYS=('raw_queue','queue','raw_controls','states','nominal_states','initial_controls','initial_refinement_costates','residuals')


def array_identity(value,present=True):
    if not present:return {'present':False}
    if value is None:return {'present':True,'none':True}
    a=np.asarray(value,dtype=np.float64)
    return {'present':True,'shape':list(a.shape),'finite':bool(np.isfinite(a).all()),
            'sha256':hashlib.sha256(str(a.shape).encode()+b'\0'+a.tobytes(order='C')).hexdigest()}


def without_times(value):
    if isinstance(value,dict):return {k:without_times(v) for k,v in value.items() if not(k.endswith('_ns') or k=='solver_time_s')}
    if isinstance(value,list):return [without_times(v) for v in value]
    return value


def work_signature(plan,mode):
    traces=plan.get('search_trace',[])
    try:bound=bound_work(plan)
    except Exception as exc:bound={'all_work_known':False,'error':str(exc)}
    fields=('proposal_qps','refinement_qps','qps','iterations','outer_iterations','refinement_fallback','refinement_work_complete',
            'refinement_seed_policy','line_search_rollouts','initial_horizon','status')
    counters={key:plan.get(key) for key in fields}
    counters['attempts']=[{k:a.get(k) for k in ('backend','iterations','qps','status','error','converged','iteration_limit','work_recorded')}
                          for a in plan.get('refinement_attempts',[])]
    counters['search']=[{key:t.get(key) for key in ('candidate_solves','order','selected_horizon','face_attempts','free_attempts','adjoint_attempts',
                        'tight_attempts','certificate_schedule','frontloaded_free_pass')}|
                       {'solved':[{k:s.get(k) for k in ('N','iterations','status','error')} for s in t.get('solved',[])]} for t in traces]
    counters['bound_work']=without_times(bound)
    known=plan.get('refinement_work_complete') is True and bool(counters['attempts']) and all(a['work_recorded'] is True for a in counters['attempts'])
    if mode!='fixed_refined':known=known and bool(traces) and bound.get('all_work_known') is True
    return counters,bool(known)


def request(ep,plan,i,j):
    mode=ep['mode'];n=plan.get('T')
    restored={key:array_identity(plan.get(key),key in plan) if key!='elapsed_stages' else plan.get(key)
              for key in ('state','previous_controls','elapsed_stages')}
    input_known=all(k in plan for k in ('state','previous_controls','elapsed_stages'))
    arrays={key:array_identity(plan.get(key),key in plan) for key in ARRAYS}
    complete=('error' not in plan and type(n) is int and plan.get('status') in (0,2) and
        all(arrays[k].get('shape')==[n,4] and arrays[k].get('finite') for k in ('raw_queue','queue','raw_controls')) and
        arrays['states'].get('shape')==[n+1,12] and arrays['states'].get('finite') and arrays['residuals'].get('shape')==[4] and arrays['residuals'].get('finite'))
    output={key:plan.get(key) for key in ('T','J','common_rollout_J','status','converged','refinement_seed_policy')}|{'arrays':arrays}
    counters,work_known=work_signature(plan,mode)
    components={key:plan.get(key) for key in ('policy_component_ns','policy_component_cpu_ns','component_ns')}
    installs=[e['tick'] for e in ep['installed'] if e['cycle']==plan['cycle']]
    return {k:ep[k] for k in ('mode','kind','phase','budget_ms','case_id','start_id','condition')}|{
        'episode_index':i,'plan_index':j,'cycle':plan['cycle'],'first_request':plan['cycle']==0,
        'cold':plan.get('previous_controls') is None if mode!='fixed_refined' else not plan.get('warm_started',False),
        'horizon':n,'status':plan.get('status'),'error':plan.get('error'),
        'state':plan.get('state'),'restored_input':restored,'complete_input_known':input_known,
        'input_sha256':value_hash(restored) if input_known else None,
        'output_complete':bool(complete),'output_sha256':value_hash(output) if complete else None,'output_arrays':arrays,
        'objective':plan.get('J'),'common_rollout_J':plan.get('common_rollout_J'),
        'recorded_work_known':work_known,'recorded_work_sha256':value_hash(counters) if work_known else None,'recorded_work':counters,
        'native_inner_work_scope':'Only logged proposal IPM and refinement SQP/attempt counters; no complete native instruction or per-refinement-IPM trace is recorded.',
        'timing_valid':timing_valid(plan),'wall_ms':plan['wall_ns']*1e-6,'thread_cpu_ms':plan['thread_cpu_ns']*1e-6,
        'wall_minus_thread_cpu_ms':plan['wall_minus_thread_cpu_ns']*1e-6,'components':components,
        'backend_wall_ms':plan['backend_wall_ns']*1e-6 if isinstance(plan.get('backend_wall_ns'),(int,float)) else None,
        'outside_backend_ms':(plan['wall_ns']-plan['backend_wall_ns'])*1e-6 if isinstance(plan.get('backend_wall_ns'),(int,float)) else None,
        'costate_prepare_ns':plan.get('costate_prepare_ns'),'certificate_ns':plan.get('certificate_ns'),
        'gc_collection_ns':plan.get('gc_collection_ns'),'gc_collections':plan.get('gc_collections'),
        'voluntary_context_switches':plan.get('voluntary_context_switches'),'involuntary_context_switches':plan.get('involuntary_context_switches'),
        'actual_install_ticks':installs,'scheduled_install_tick':plan.get('scheduled_install_tick'),
        'delivery_status':plan['delivery_status'],'release_tick':plan.get('release_tick')}


def pair(left,right):
    input_known=left['complete_input_known'] and right['complete_input_known']
    output_known=left['output_complete'] and right['output_complete']
    work_known=left['recorded_work_known'] and right['recorded_work_known']
    components={}
    for scope in ('policy_component_ns','policy_component_cpu_ns','component_ns'):
        a,b=left['components'].get(scope) or {},right['components'].get(scope) or {}
        components[scope]={key:(b[key]-a[key])*1e-6 if key in a and key in b else None for key in a.keys()|b.keys()}
    return {'left':{k:left[k] for k in ('mode','kind','phase','budget_ms','case_id','cycle','episode_index','plan_index')},
        'right':{k:right[k] for k in ('mode','kind','phase','budget_ms','case_id','cycle','episode_index','plan_index')},
        'complete_input_identity_known':input_known,'complete_input_bitwise_equal':left['input_sha256']==right['input_sha256'] if input_known else None,
        'complete_output_identity_known':output_known,'complete_output_bitwise_equal':left['output_sha256']==right['output_sha256'] if output_known else None,
        'recorded_work_identity_known':work_known,'recorded_work_equal':left['recorded_work_sha256']==right['recorded_work_sha256'] if work_known else None,
        'horizon_equal':left['horizon']==right['horizon'],'left_horizon':left['horizon'],'right_horizon':right['horizon'],
        'output_array_identity':{key:left['output_arrays'][key]==right['output_arrays'][key] for key in ARRAYS},
        'actual_install_events_equal':left['actual_install_ticks']==right['actual_install_ticks'],
        'left_actual_install_ticks':left['actual_install_ticks'],'right_actual_install_ticks':right['actual_install_ticks'],
        'delivery_equal':left['delivery_status']==right['delivery_status'],
        'wall_delta_ms':right['wall_ms']-left['wall_ms'],'cpu_delta_ms':right['thread_cpu_ms']-left['thread_cpu_ms'],
        'wall_minus_cpu_delta_ms':right['wall_minus_thread_cpu_ms']-left['wall_minus_thread_cpu_ms'],
        'component_delta_ms':components,'left_wall_ms':left['wall_ms'],'right_wall_ms':right['wall_ms'],
        'left_cpu_ms':left['thread_cpu_ms'],'right_cpu_ms':right['thread_cpu_ms'],
        'left_gc_ns':left['gc_collection_ns'],'right_gc_ns':right['gc_collection_ns'],
        'left_involuntary_switches':left['involuntary_context_switches'],'right_involuntary_switches':right['involuntary_context_switches']}


def pair_summary(rows):
    same=[r for r in rows if r['complete_input_bitwise_equal'] is True and r['complete_output_bitwise_equal'] is True and r['recorded_work_equal'] is True]
    result={'pairs':len(rows),'complete_input_equal':sum(r['complete_input_bitwise_equal'] is True for r in rows),
        'complete_input_unknown':sum(r['complete_input_bitwise_equal'] is None for r in rows),
        'complete_output_equal':sum(r['complete_output_bitwise_equal'] is True for r in rows),
        'recorded_work_equal':sum(r['recorded_work_equal'] is True for r in rows),
        'recorded_work_unknown':sum(r['recorded_work_equal'] is None for r in rows),
        'horizon_changes':sum(not r['horizon_equal'] for r in rows),
        'actual_install_changes':sum(not r['actual_install_events_equal'] for r in rows),
        'delivery_changes':sum(not r['delivery_equal'] for r in rows),'identical_input_output_recorded_work_pairs':len(same)}
    for label,population in (('all',rows),('identical_input_output_recorded_work',same)):
        result[label]={key:aggregate(r[key] for r in population) for key in ('wall_delta_ms','cpu_delta_ms','wall_minus_cpu_delta_ms')}
        result[label]['component_delta_ms']={scope:{key:aggregate(r['component_delta_ms'][scope].get(key) for r in population)
            for key in sorted({key for r in population for key in r['component_delta_ms'][scope]})}
            for scope in ('policy_component_ns','policy_component_cpu_ns','component_ns')}
    return result


def tail_structure(records):
    first=[r for r in records if r['first_request']];later=[r for r in records if not r['first_request']]
    threshold=min((r['wall_ms'] for r in first),default=None)
    crossings=[] if threshold is None else sorted((r for r in later if r['wall_ms']>=threshold),key=lambda r:r['wall_ms'],reverse=True)
    return {'requests':len(records),'first_requests':len(first),'later_requests':len(later),
        'minimum_first_request_ms':threshold,'later_requests_entering_first_request_band':len(crossings),
        'crossing_requests':crossings,'scope':'Descriptive rank composition of the complete original population; no request is removed and no alternative performance P95 is substituted.'}


def diagnose(data,physical_report,out):
    data,physical_report,out=Path(data),Path(physical_report),Path(out)
    if out.exists():raise FileExistsError('Use a fresh diagnostic output directory')
    result=read(physical_report/'all.json');seal=read(physical_report/'completion.json')
    if result['registration_sha256']!=digest(data/'registration.json'):raise ValueError('Physical report concerns another campaign')
    for name,expected in seal['files'].items():
        if digest(physical_report/name)!=expected:raise ValueError('Physical reporting artifact changed')
    all_records=[];episode_events=[];groups=defaultdict(list);lookup={}
    for kind in run.KINDS:
        for i,ep in enumerate(run.development.frozen.archive_rows(data/kind)):
            episode_events.append({k:ep[k] for k in ('mode','kind','phase','budget_ms','case_id','start_id','condition','installed','success','observed_cost')}|
                                  {'plans':len(ep['plans']),'input_and_control_scope':'Raw physical archive; complete per-request hashes provided separately'})
            for j,p in enumerate(ep['plans']):
                if p['delivery_status']=='busy':continue
                r=request(ep,p,i,j);key=(kind,ep['mode'],ep['phase'],ep['budget_ms'],ep['case_id'],p['cycle'])
                if key in lookup:raise ValueError('Duplicate physical request identity')
                lookup[key]=r;all_records.append(r);groups[key[:4]].append(r)
    tails=[];support_details=[]
    for key,records in groups.items():
        kind,mode,phase,budget=key
        saved=report.one(result['cohorts'][kind]['all_conditions'],mode=mode,phase=phase,budget_ms=budget)
        for population,field in (('all','requests_p95_ms'),('first','first_request_p95_ms'),('warm',None)):
            support=quantile_support(records,population)
            if field and not np.isclose(support['p95_ms'],saved[field],rtol=2e-15,atol=2e-15):raise ValueError('P95 support differs from original statistic')
            row={'kind':kind,'mode':mode,'phase':phase,'budget_ms':budget,'population':population,
                'registered_p95_ms':saved[field] if field else None,**support}
            tails.append(row)
            for entry in support['support']:
                r=entry['request'];other_order='reverse' if phase=='primary' else 'primary'
                other=lookup.get((kind,mode,other_order,budget,r['case_id'],r['cycle']))
                matched_other=pair(other,r) if other and phase=='reverse' else pair(r,other) if other else None
                comparator=lookup.get((kind,'previous_paces',phase,budget,r['case_id'],r['cycle'])) if mode=='paces' else None
                support_details.append({k:row[k] for k in ('kind','mode','phase','budget_ms','population','registered_p95_ms')}|
                    {'support':entry,'primary_to_reverse_same_label':matched_other,
                     'previous_to_current_same_label':pair(comparator,r) if comparator else None})
    pairs=[];paired=defaultdict(list)
    for key,left in lookup.items():
        kind,mode,phase,budget,case,cycle=key
        if phase!='primary' or kind=='immediate':continue
        right=lookup.get((kind,mode,'reverse',budget,case,cycle))
        if right is None:raise ValueError('Missing paired reverse request; diagnosis cannot silently discard it')
        value=pair(left,right);pairs.append(value);paired[(kind,mode,budget)].append(value)
    summaries=[{'kind':k,'mode':m,'budget_ms':b,**pair_summary(rows)} for (k,m,b),rows in paired.items()]
    structures=[]
    for key,records in groups.items():
        kind,mode,phase,budget=key
        if kind!='measured':continue
        structure=tail_structure(records)
        for crossing in structure['crossing_requests']:
            other=lookup.get((kind,mode,'primary' if phase=='reverse' else 'reverse',budget,crossing['case_id'],crossing['cycle']))
            crossing['opposite_order_comparison']=pair(other,crossing) if other and phase=='reverse' else pair(crossing,other) if other else None
        structures.append({'kind':kind,'mode':mode,'phase':phase,'budget_ms':budget,**structure})
    report_value={'schema':1,'role':'formal_order_diagnosis','registration_sha256':result['registration_sha256'],
        'physical_report_sha256':digest(physical_report/'all.json'),'source_sha256':digest(__file__),
        'requests':len(all_records),'episodes':len(episode_events),'tails':tails,'p95_support_details':support_details,
        'primary_to_reverse':summaries,'tail_rank_structure':structures,'selection_changed':False,
        'scope':'All physical requests retained. Identical-input/output/recorded-work subset is a diagnostic with its coverage shown; original full-population P95s and failures are never replaced.',
        'inference_limit':'Recorded work identity is not a full instruction trace. Wall-minus-CPU is not exclusively scheduler delay. Timing-only evidence does not identify a microarchitectural cause.'}
    out.mkdir(parents=True)
    write(out/'diagnosis.json',report_value)
    csv_file(out/'paired_order_summary.csv',summaries);csv_file(out/'p95_support.csv',support_details)
    csv_file(out/'tail_rank_structure.csv',structures)
    csv_file(out/'episode_installation.csv',episode_events)
    from experiments.cpu_latency.engineering.report import write_compressed
    archives={'requests':write_compressed(out/'requests.json.gz',all_records),'paired_orders':write_compressed(out/'paired_orders.json.gz',pairs)}
    (out/'diagnosis.md').write_text(markdown(report_value))
    write(out/'completion.json',{'schema':1,'report_source_sha256':digest(__file__),'registration_sha256':result['registration_sha256'],
        'files':{p.name:digest(p) for p in out.iterdir() if p.is_file()},'compressed_archives':archives,'selection_changed':False})
    return report_value


def markdown(value):
    lines=['# Formal order diagnosis','',value['scope'],'',
        '| Method | Budget | Pairs | Exact input | Exact output | Recorded work equal | Horizon changes | Installation changes |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in value['primary_to_reverse']:
        if r['kind']!='measured':continue
        lines.append('| '+' | '.join(str(r[k]) for k in ('mode','budget_ms','pairs','complete_input_equal','complete_output_equal','recorded_work_equal','horizon_changes','actual_install_changes'))+' |')
    lines.extend(['','## PACES P95 support',''])
    for r in value['p95_support_details']:
        if r['kind']!='measured' or r['mode']!='paces' or r['population']!='all':continue
        s=r['support'];q=s['request'];match=r['primary_to_reverse_same_label']
        lines.append(f"- {r['phase']} {r['budget_ms']} ms: rank {s['rank_one_based']}, weight {s['interpolation_weight']:.6g}; {q['case_id']}, cycle {q['cycle']}, N={q['horizon']}; wall {q['wall_ms']:.6f} ms / CPU {q['thread_cpu_ms']:.6f} ms; GC {q['gc_collection_ns']} ns; involuntary switches {q['involuntary_context_switches']}; same-label opposite order: "+json.dumps(match,sort_keys=True)+'.')
    lines.extend(['','## Later requests entering the first-request tail',''])
    for r in value['tail_rank_structure']:
        if r['mode']!='paces':continue
        lines.append(f"- {r['phase']} {r['budget_ms']} ms: {r['later_requests_entering_first_request_band']} later requests at or above the minimum first-request latency ({r['minimum_first_request_ms']:.6f} ms).")
        for q in r['crossing_requests']:
            match=q['opposite_order_comparison']
            lines.append(f"  - {q['case_id']} cycle {q['cycle']}: wall {q['wall_ms']:.6f} ms, CPU {q['thread_cpu_ms']:.6f} ms, backend {q['backend_wall_ms']:.6f} ms, outside backend {q['outside_backend_ms']:.6f} ms; recorded GC {q['gc_collection_ns']} ns; opposite-order complete input/output/recorded-work equal: "+str([match[k] for k in ('complete_input_bitwise_equal','complete_output_bitwise_equal','recorded_work_equal')] if match else None)+'.')
    lines.extend(['',value['inference_limit'],'',
        'The frozen first_tick timer begins before installing its GC callback, and removes the callback before sampling the ending clocks. A zero recorded GC duration therefore leaves an observation blind spot inside the complete timer; an outside-backend CPU tail requires an independent full-window GC probe before attributing it to collection.',
        '','Complete support records, every per-request signature, same-label previous/current comparisons and all actual installation events are archived in JSON/CSV/gzip.'])
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','report','out'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();value=diagnose(args.data,args.report,args.out)
    print(json.dumps({'episodes':value['episodes'],'requests':value['requests'],'selection_changed':False},indent=2))


if __name__=='__main__':main()
