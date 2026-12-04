"""Independent sidecar replay/diagnosis; preserve the measured failed summary.

The measured verifier applied PACES's planner-price check to the fixed SQP arm.
This sidecar uses the pre-existing formal verifier's separate fixed-arm branch.
It cannot select a candidate or replace any measured source, record or gate.
"""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from . import development,diagnose


def evidence(data):
    manifest=development.read(data/'manifest.json');completion=development.read(data/'completion.json')
    registration=development.read(data/'registration.json')
    if completion['registration_sha256']!=development.digest(data/'registration.json'):
        raise ValueError('Measured registration changed')
    for name,sha in completion['files'].items():
        if development.digest(data/name)!=sha:raise ValueError('Measured evidence changed: '+name)
    for name,sha in (registration['numerical_sources']|registration['sources']).items():
        if development.digest(development.ROOT/name)!=sha:raise ValueError('Measured source changed: '+name)
    if manifest['episodes']!=manifest['expected_episodes'] or not manifest['run_completed']:
        raise ValueError('Expected completed measured development episodes')
    return registration,manifest,{
        'registration_sha256':development.digest(data/'registration.json'),
        'manifest_sha256':development.digest(data/'manifest.json'),
        'completion_sha256':development.digest(data/'completion.json'),
        'original_summary_sha256':development.digest(data/'summary.json'),
        'original_verification_sha256':development.digest(data/'verification.json'),
        'original_verification':development.read(data/'verification.json')}


def check_queue(state,record,mode):
    """Exact branch distinction already in first_tick.run.verify, unchanged tolerances."""
    from experiments.fixed_nmpc import run as physical
    from experiments.first_tick import run as timer
    if not timer.timing_valid(record):raise ValueError('Incomplete measured timing diagnostics')
    if record['wall_minus_thread_cpu_ns']!=record['wall_ns']-record['thread_cpu_ns']:
        raise ValueError('Recorded CPU/wall residual differs')
    if 'error' in record:return
    checked=physical.validate_queue(state,record)
    for name in ('queue','raw_queue','states','common_rollout_J','correction','raw_box_violation',
                 'raw_violating_motor_samples','material_raw_violating_motor_samples'):
        np.testing.assert_allclose(checked[name],record[name],rtol=2e-11,atol=5e-10)
    for name in ('nominal_domain_error','predicted_ground','trajectory_defect'):
        if checked[name] is None or isinstance(checked[name],bool):
            if record[name]!=checked[name]:raise ValueError('Queue domain diagnostic differs: '+name)
        else:np.testing.assert_allclose(record[name],checked[name],rtol=2e-11,atol=5e-10)
    if mode=='fixed_refined':
        if 'planner_time_price' in record or record['T']!=30:
            raise ValueError('Fixed SQP objective or horizon was relabelled')
    else:
        if record.get('planner_time_price')!=1. or record['T'] not in range(30,61,5) or not record['search_trace']:
            raise ValueError('Declared PACES proposal objective or horizon differs')
        np.testing.assert_allclose(record['J'],checked['common_rollout_J']+
                                  (record['planner_time_price']-physical.design.PRICE)*record['T'],
                                  rtol=2e-11,atol=5e-10)
    residual=np.asarray(record['residuals'],dtype=float)
    converged=bool(record['status']==0 and np.isfinite(residual).all() and np.max(residual)<=physical.backend.TOL)
    if (record['status'] not in (0,2) or record['iteration_limit']!=(record['status']==2)
            or record['converged']!=converged):
        raise ValueError('Original convergence/status diagnostic differs')


def replay(data,hop):
    from experiments.fixed_nmpc import run as physical
    registration,manifest,source=evidence(data)
    plant=physical.physical.plant(hop);episodes=requests=0;peak=0.;arms=Counter()
    for episode in development.archive_rows(data):
        plans=[p for p in episode['plans'] if p['delivery_status']!='busy'];cursor=0
        mode=episode['candidate']
        def request(state,elapsed):
            nonlocal cursor,requests
            original=plans[cursor];cursor+=1;requests+=1
            np.testing.assert_allclose(state,original['state'],rtol=0,atol=2e-10)
            if elapsed!=original['elapsed_stages']:raise ValueError('Elapsed stages changed')
            check_queue(state,original,mode)
            return deepcopy(original)
        repeated=physical.simulate(plant,request,np.asarray(episode['x0']),episode['condition'],
                                   episode['budget_ms'],episode['kind']=='immediate')
        if cursor!=len(plans):raise ValueError('Incomplete archived planning requests')
        for key in ('states','motors','last_valid_state','endpoint_errors'):
            a,b=np.asarray(repeated[key],dtype=float),np.asarray(episode[key],dtype=float)
            np.testing.assert_allclose(a,b,rtol=0,atol=2e-10,equal_nan=True)
            if a.size and np.isfinite(a).any():peak=max(peak,float(np.nanmax(np.abs(a-b))))
        for key in ('installed','exit','elapsed_ticks','completed','endpoint_capture','success',
                    'applied_violating_motor_samples','invalid_requests','cost_is_full_duration'):
            if repeated[key]!=episode[key]:raise ValueError('Physical episode differs: '+key)
        for key in ('observed_cost','observed_stage_cost','selection_cost'):
            if episode[key] is None:
                if repeated[key] is not None:raise ValueError('Censored cost differs')
            else:np.testing.assert_allclose(repeated[key],episode[key],rtol=2e-13,atol=2e-8)
        if [p['delivery_status'] for p in repeated['plans']]!=[p['delivery_status'] for p in episode['plans']]:
            raise ValueError('Delivery history differs')
        episodes+=1;arms[mode]+=1
    if episodes!=manifest['episodes']:raise ValueError('Missing measured episode')
    return {'verified':True,'episodes':episodes,'requests':requests,'arms':dict(arms),
        'maximum_state_difference':peak,'sources':source,
        'original_summary_replaced':False,'selection_changed':False,
        'scope':'Independent sidecar replay only; original failed verification and every latency/cost gate remain unchanged.',
        'script_sha256':development.digest(__file__),
        'hop_commit':physical.physical.HOP_COMMIT,'hop_systems_sha256':physical.physical.SYSTEMS_SHA256,
        'original_formal_verifier_sha256':development.digest(development.ROOT/'experiments/first_tick/run.py')}


def diagnosis(data):
    registration,manifest,source=evidence(data)
    names=set(registration['candidates']);index={};groups=defaultdict(list);costs=[]
    for episode in development.archive_rows(data):
        mode='paces' if episode['candidate'] in names else episode['candidate']
        item=diagnose.archived.cost_record(episode|{'mode':mode})
        item['kind']=episode['kind'];costs.append(item)
        installs={e['cycle']:e['tick'] for e in episode['installed']}
        for plan in episode['plans']:
            if plan['delivery_status']=='busy':continue
            context={k:episode[k] for k in ('case_id','start_id','condition','budget_ms')}
            context.update(mode=mode,order=episode['phase'],kind=episode['kind'],cycle=plan['cycle'],
                delivery_status=plan['delivery_status'],
                actual_install_delay_ticks=installs[plan['cycle']]-plan['release_tick'] if plan['cycle'] in installs else None,
                scheduled_install_delay_ticks=plan['scheduled_install_tick']-plan['release_tick'] if plan.get('scheduled_install_tick') is not None else None)
            compact=diagnose.point(plan,context)
            key=(episode['kind'],episode['phase'],episode['budget_ms'],episode['case_id'],plan['cycle'],mode)
            if key in index:raise ValueError('Duplicate development request')
            index[key]=compact;groups[key[:3]+(mode,)].append(compact)
    summaries=[]
    for (kind,phase,budget,mode),points in sorted(groups.items()):
        summary=diagnose.summarize_points(points,{'kind':kind,'order':phase,'budget_ms':budget,'mode':mode})
        for support in summary['wall_p95_support']:
            p=support['request'];prefix=(kind,phase,budget,p['case_id'],p['cycle'])
            peers={m:index.get(prefix+(m,)) for m in ('paces','previous_paces','fixed_refined')}
            support['same_release_peers']=peers
            support['peers_share_current_input']={m:(r['request_input_sha256']==peers['paces']['request_input_sha256'])
                if r is not None and peers['paces'] is not None else None for m,r in peers.items()}
        summaries.append(summary)
    lookup={(c['kind'],c['phase'],c['budget_ms'],c['mode'],c['case_id']):c for c in costs}
    costgroups=[]
    for kind,phase,budget in development.GROUPS:
        current=[c for c in costs if (c['kind'],c['phase'],c['budget_ms'],c['mode'])==(kind,phase,budget,'paces')]
        for mode in ('previous_paces','fixed_refined'):
            pairs=[(n,lookup[(kind,phase,budget,mode,n['case_id'])]) for n in current]
            if any(n['initial_state_sha256']!=o['initial_state_sha256'] for n,o in pairs):raise ValueError('Initial states differ')
            complete=[(n,o) for n,o in pairs if n['completed'] and o['completed']]
            new=sum(n['observed_cost'] for n,o in complete);old=sum(o['observed_cost'] for n,o in complete)
            costgroups.append({'kind':kind,'phase':phase,'budget_ms':budget,'comparator':mode,
                'pairs':len(pairs),'complete_pairs':len(complete),'new_total':new,'old_total':old,
                'change_percent':100*(new/old-1) if old else None,
                'equal_installation_schedule':sum(n['delay_ticks']==o['delay_ticks'] for n,o in pairs),
                'equal_applied_motor_sequence':sum(n['applied_motors_sha256']==o['applied_motors_sha256'] for n,o in pairs)})
    return {'source':source,'script_sha256':development.digest(__file__),'diagnostic_helper_sha256':development.digest(diagnose.__file__),
        'episodes':len(costs),'submitted_requests':len(index),'groups':summaries,'cost_groups':costgroups,
        'scope':'All measured development requests; no reselection, new solve or measured latency. Same-release peers may have different inputs.'}


def markdown(result):
    lines=['# Independent development tail diagnosis','',result['scope'],'',
        '| Kind | Pass | Budget | Arm | P95 ms | First P95 ms | Candidate QPs | SQP iterations | Certificate ms |',
        '|---|---|---:|---|---:|---:|---:|---:|---:|']
    for g in result['groups']:
        w=g['algorithm_work'];fields=w['fields']
        lines.append(f"| {g['kind']} | {g['order']} | {g['budget_ms']} | {g['mode']} | {g['all_request_p95_ms']:.6f} | {g['first_wall_ms']['p95']:.6f} | {fields['candidate_qps']['logged_total']} | {fields['refinement_iterations']['logged_total']} | {w['certificate_ms']['total']:.6f} |")
    lines+=['','## Current P95 support requests','',
        '| Pass | Budget | Rank | Case / cycle | First | Wall ms | CPU ms | Search CPU ms | Refine CPU ms | SQP iterations | Same-input prior |',
        '|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|']
    for g in result['groups']:
        if g['mode']!='paces' or g['kind']!='measured':continue
        for support in g['wall_p95_support']:
            p=support['request'];c=p['components_ms']
            lines.append(f"| {g['order']} | {g['budget_ms']} | {support['ascending_index']+1} | {p['case_id']} / {p['cycle']} | {p['first_request']} | {p['wall_ms']:.6f} | {p['thread_cpu_ms']:.6f} | {c.get('policy_component_cpu_ns.search',0):.6f} | {c.get('policy_component_cpu_ns.refine',0):.6f} | {p['algorithm_work']['refinement_iterations']} | {support['peers_share_current_input']['previous_paces']} |")
    lines+=['','Every supporting request includes complete same-release peers, work, CPU, GC and switches in JSON. Component quantiles are not additive; changed closed-loop input prevents a same-input causal timing claim. The original four failed P95 gates and original failed verification remain preserved.','']
    return '\n'.join(lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--hop',type=Path);parser.add_argument('--diagnosis-only',action='store_true')
    args=parser.parse_args()
    if args.out.resolve()==args.data.resolve() or args.data.resolve() in args.out.resolve().parents:
        raise ValueError('Write sidecar outside the measured immutable bundle')
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.diagnosis_only:
        if args.hop is None:parser.error('Supply --hop for independent physical replay')
        checked=replay(args.data,args.hop)
        (args.out/'physical_replay.json').write_text(json.dumps(checked,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'replay_verified':checked['verified'],'episodes':checked['episodes']}),flush=True)
    result=diagnosis(args.data)
    (args.out/'diagnosis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (args.out/'diagnosis.md').write_text(markdown(result))
    print(json.dumps({'diagnosed_episodes':result['episodes'],'requests':result['submitted_requests']}),flush=True)
