"""Scout guarded-execution figures from one complete admitted campaign only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from experiments.scout_execution_guard import report as reporting
from figure_source.publication import scout_fixed_mpc as style

GROUPS=(('primary',50),('primary',100),('reverse',50),('reverse',100))
METHODS=('full','paces','fixed')
INTERFACES=('feedback',)
LABELS=dict(full='Full scan',paces='PACES',fixed='Fixed MPC')
COLORS=dict(full='#8DA9CA',paces='#39376B',fixed='#A26345')
COMPACT_PANELS=(('successes','Successful starts / 48','(a) Docking success'),
                ('mean_restricted_settle_s','Mean restricted settling (s)','(b) Time to settle'),
                ('mean_execution_cost','Full-episode execution cost','(c) Executed cost'),
                ('service_p95_ms','Measured service P95 (ms)','(d) Planner + reference'))
PROOF_KEYS=('phase','order','budget_ms','interface','method')
EXCESS_FIELDS=dict(side_speed='max_wheel_speed_excess',
    side_acceleration='max_wheel_acceleration_excess',
    motor_speed='max_individual_wheel_speed_excess',
    motor_acceleration='max_individual_wheel_acceleration_excess')


def measured_rows(report):
    rows=report['groups']
    keyed={(r['order'],r['budget_ms'],r['interface'],r['method']):r for r in rows}
    expected={(order,budget,interface,method) for order,budget in GROUPS
              for interface in INTERFACES for method in METHODS}
    if len(rows)!=12 or set(keyed)!=expected or len(report['per_episode'])!=576:
        raise ValueError('Keep all three methods, both budgets and both orders in the current feedback campaign')
    for row in rows:
        if (row['phase']!='measured' or row['episodes']!=48 or row['scheduled_releases']!=1920
                or row['scheduled_control_ticks']!=192000):
            raise ValueError('Each measured group retains 48 starts and every scheduled release/tick')
        if sum(row[k] for k in (*reporting.COUNTS,'unreleased'))!=1920:
            raise ValueError('Delivery outcomes do not retain the full denominator')
    return [keyed[order,budget,interface,method] for order,budget in GROUPS
            for interface in INTERFACES for method in METHODS]


def _csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def paces_comparison_rows(report):
    """Descriptive paired-start task comparisons, without post-hoc inference."""
    groups=measured_rows(report)
    keyed={tuple(row[key] for key in PROOF_KEYS):row for row in groups}
    episodes=defaultdict(dict)
    for row in report['per_episode']:
        key=tuple(row[field] for field in PROOF_KEYS)
        if key not in keyed or row['case_id'] in episodes[key]:
            raise ValueError('Unknown or duplicate paired episode')
        if row.get('completed') is not True or row.get('execution_cost_penalized') is not False:
            raise ValueError('Paired cost comparisons require every complete 8 s episode')
        if type(row.get('success')) is not bool:
            raise ValueError('Paired success must retain its Boolean task outcome')
        for field in ('restricted_settle_s','execution_cost','service_p95_ms'):
            value=row[field]
            if type(value) not in (int,float) or not math.isfinite(value) or value<0:
                raise ValueError('Missing or nonfinite paired task/service value')
        model=row['modeled_delivery_p95_ms']
        if model is not None and (type(model) not in (int,float) or not math.isfinite(model) or model<0):
            raise ValueError('Invalid per-start model delivery P95')
        if not row['success'] and row['restricted_settle_s']!=8.:
            raise ValueError('Failed tasks must retain the restricted settling cap')
        episodes[key][row['case_id']]=row
    canonical=None
    for key,group in keyed.items():
        cohort=episodes[key]
        signatures={case:tuple(row[field] for field in ('stratum','distance','side','initial_speed_mps'))
                    for case,row in cohort.items()}
        if len(cohort)!=48 or len(Counter(row['stratum'] for row in cohort.values()))!=12:
            raise ValueError('Paired comparisons require 48 unique starts in 12 strata')
        if any(count!=4 for count in Counter(row['stratum'] for row in cohort.values()).values()):
            raise ValueError('Each paired stratum must retain four starts')
        if canonical is None: canonical=signatures
        elif signatures!=canonical:
            raise ValueError('Paired starts or registered task factors disagree')
        successes=sum(row['success'] for row in cohort.values())
        if group['successes']!=successes or group['success_rate']!=successes/48:
            raise ValueError('Paired success summary disagrees with complete episodes')
        for summary,field in (('mean_restricted_settle_s','restricted_settle_s'),('mean_execution_cost','execution_cost')):
            if group[summary]!=math.fsum(row[field] for row in cohort.values())/48:
                raise ValueError('Paired task means disagree with complete episodes')
    comparisons=[]
    metrics=('success_rate','mean_restricted_settle_s','mean_execution_cost','service_p95_ms','modeled_delivery_p95_ms')
    paired_metrics=('success','restricted_settle_s','execution_cost','service_p95_ms','modeled_delivery_p95_ms')
    for order,budget in GROUPS:
        pkey=('measured',order,budget,'feedback','paces');paces=keyed[pkey]
        for baseline in ('full','fixed'):
            bkey=('measured',order,budget,'feedback',baseline);other=keyed[bkey]
            fixed_horizon=None
            if baseline=='fixed':
                horizons={row['horizon'] for row in episodes[bkey].values()}
                if len(horizons)!=1 or any(type(value) is not int or value<=0 for value in horizons):
                    raise ValueError('A fixed baseline must retain one valid horizon')
                fixed_horizon=next(iter(horizons))
            item=dict(phase='measured',order=order,budget_ms=budget,interface='feedback',baseline=baseline,
                paired_starts=48,baseline_fixed_horizon=fixed_horizon,
                baseline_successes=other['successes'],paces_successes=paces['successes'],
                baseline_unfinished=other['unfinished'],paces_unfinished=paces['unfinished'])
            for metric in metrics:
                a,b=other[metric],paces[metric]
                if any(value is not None and (type(value) not in (int,float) or not math.isfinite(value) or value<0) for value in (a,b)):
                    raise ValueError('Nonfinite comparison metric')
                item['baseline_'+metric]=a;item['paces_'+metric]=b
                item[metric+'_difference']=None if a is None or b is None else b-a
                item[metric+'_percent_change']=None if a in (None,0) or b is None else 100*(b/a-1)
            item['success_rate_difference_percentage_points']=100*(paces['success_rate']-other['success_rate'])
            for metric in paired_metrics:
                counts=dict(improved=0,tied=0,worse=0,unavailable=0)
                for case in canonical:
                    a,b=episodes[bkey][case][metric],episodes[pkey][case][metric]
                    if a is None or b is None:
                        if metric!='modeled_delivery_p95_ms':
                            raise ValueError('Missing paired value cannot be dropped')
                        counts['unavailable']+=1
                    elif a==b: counts['tied']+=1
                    elif (b>a if metric=='success' else b<a): counts['improved']+=1
                    else: counts['worse']+=1
                item.update({metric+'_starts_'+status:count for status,count in counts.items()})
            comparisons.append(item)
    if len({row['baseline_fixed_horizon'] for row in comparisons if row['baseline']=='fixed'})!=1:
        raise ValueError('Fixed baseline differs across comparison groups')
    return comparisons


def write_paces_comparisons(comparisons,out):
    if (len(comparisons)!=8 or {(row['order'],row['budget_ms'],row['baseline']) for row in comparisons}
            !={(order,budget,baseline) for order,budget in GROUPS for baseline in ('full','fixed')}
            or any(row['paired_starts']!=48 for row in comparisons)):
        raise ValueError('All eight complete paired comparisons are required')
    horizons={row['baseline_fixed_horizon'] for row in comparisons if row['baseline']=='fixed'}
    if len(horizons)!=1: raise ValueError('Fixed baseline differs across comparison groups')
    fixed_horizon=next(iter(horizons))
    _csv(out/'paces_comparisons.csv',comparisons)
    def value(number,digits=3):
        return 'NA' if number is None else f'{number:.{digits}f}'
    def group(row):
        return ('P' if row['order']=='primary' else 'R')+str(row['budget_ms'])
    def counts(row,metric):
        return '/'.join(str(row[metric+'_starts_'+name]) for name in ('improved','tied','worse'))
    lines=['# Scout reproduction results','',
        'Generated only from complete admitted raw archives, physical/cache/event replay and numerical '
        'same-input audits. P/R denotes primary/reverse execution order; 50/100 denotes the budget in ms. '
        'Every comparison keeps the same 48 starts in 12 strata (four each), including all task failures.','',
        f'Fixed MPC retains the earlier development-selected N={fixed_horizon}; it was not retuned for '
        'this execution interface. These are repeatedly used regression starts. Shared-host, single-core '
        'affinity measurements do not imply an exclusive processor or hardware real-time guarantees.','',
        'Differences are PACES minus baseline; percentages divide by the baseline. Negative settling, '
        'cost or latency changes favor PACES. Settling is capped at 8 s for failed tasks; cost covers '
        'the complete 8 s and is a task score, not electrical energy. I/T/W counts improved/tied/worse '
        'starts using exact recorded values, without post-hoc tie tolerances. No significance tests '
        'or confidence intervals are added.','',
        '| Group | Baseline | Success baseline / PACES | Settle change % | Cost change % | Settle I/T/W | Cost I/T/W |',
        '|---|---|---|---:|---:|---|---|']
    for row in comparisons:
        lines.append('| '+' | '.join((group(row),LABELS[row['baseline']],
            f"{row['baseline_successes']}/48 / {row['paces_successes']}/48",
            value(row['mean_restricted_settle_s_percent_change']),value(row['mean_execution_cost_percent_change']),
            counts(row,'restricted_settle_s'),counts(row,'execution_cost')))+' |')
    lines+=['','Service P95 measures complete planner-plus-reference work. Latencies come from different '
        'delivery-dependent closed-loop inputs; these are not same-input latency comparisons. Model P95 '
        'is the sampled scheduling-model delivery time and is listed separately from measured service. '
        'An unfinished tail makes overall model P95 unavailable; it is not replaced by a completed-only '
        'tail. CSV fields retain absolute differences, relative changes, success rates and per-start '
        'service/model-P95 I/T/W/unavailable counts.','',
        '| Group | Baseline | Service P95 baseline / PACES [ms] | Service change % | Model P95 baseline / PACES [ms] | Model change % |',
        '|---|---|---:|---:|---:|---:|']
    for row in comparisons:
        lines.append('| '+' | '.join((group(row),LABELS[row['baseline']],
            value(row['baseline_service_p95_ms'])+' / '+value(row['paces_service_p95_ms']),
            value(row['service_p95_ms_percent_change']),
            value(row['baseline_modeled_delivery_p95_ms'])+' / '+value(row['paces_modeled_delivery_p95_ms']),
            value(row['modeled_delivery_p95_ms_percent_change'])))+' |')
    lines+=['','Task success does not imply zero physical excursions or converged inverse calls. '
        'See `execution_integrity.csv` and `execution_attribution.csv` for all delivery states, computed '
        'versus applied inverse failures, cache census, and updated/held physical violations. '
        'Physical improvements belong to the shared executor; PACES concerns horizon-search exclusion.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def execution_integrity_rows(report):
    """Join admitted physical proof to every measured group, without subsets."""
    rows=measured_rows(report)
    proof=report['provenance']['physics']
    groups=proof.get('attribution_groups')
    if proof.get('passed') is not True or not isinstance(groups,list):
        raise ValueError('Execution tables require complete admitted attribution proof')
    keyed={tuple(group[key] for key in PROOF_KEYS):group for group in groups}
    expected={tuple(row[key] for key in PROOF_KEYS) for row in rows}
    if len(groups)!=12 or len(keyed)!=12 or set(keyed)!=expected:
        raise ValueError('Execution proof must match every one of the 12 measured groups')
    integrity=[];attribution=[]
    for row in rows:
        group=keyed[tuple(row[key] for key in PROOF_KEYS)]
        ticks=row['scheduled_control_ticks']
        calls=row['control_calls'];skips=row['control_skipped'];overruns=row['modeled_control_overruns']
        if (group.get('complete_attribution') is not True or group.get('episodes')!=48
                or group.get('verified_episodes')!=48 or group.get('failed_episodes')!=0
                or group.get('scheduled_physics_ticks')!=ticks or group.get('verified_physics_ticks')!=ticks
                or calls!=ticks-skips or overruns!=row['control_calls_over_2ms']
                or group.get('audited_feedback_calls')!=calls or group.get('cache_identity_checks')!=calls):
            raise ValueError('Execution, eligible-call or cache-audit census differs')
        cells=group.get('attribution')
        if not isinstance(cells,dict) or set(cells)!={'legacy_step','feedback_updated','feedback_held'}:
            raise ValueError('Incomplete applied-mode attribution')
        for category,cell in cells.items():
            expected_ticks=(ticks-overruns-skips if category=='feedback_updated' else
                            overruns+skips if category=='feedback_held' else 0)
            if cell['physics_ticks']!=expected_ticks:
                raise ValueError('Updated/held tick census differs from scheduler events')
            if (set(cell['violation_ticks'])!=set(EXCESS_FIELDS)
                    or set(cell['maximum_excess'])!=set(EXCESS_FIELDS)):
                raise ValueError('Missing physical-constraint attribution fields')
            for metric in EXCESS_FIELDS:
                count=cell['violation_ticks'][metric];peak=cell['maximum_excess'][metric]
                if (type(count) is not int or not 0<=count<=expected_ticks
                        or type(peak) not in (int,float) or not math.isfinite(peak) or peak<0
                        or bool(count)!=(peak>0)):
                    raise ValueError('Invalid physical-violation count or peak')
            for field,raw_field in (('applied_infeasible_calls','inverse_infeasible'),
                                    ('applied_unconverged_calls','inverse_unconverged')):
                value=cell[field]
                if (type(value) is not int or not 0<=value<=min(expected_ticks,row[raw_field])
                        or (category!='feedback_updated' and value!=0)):
                    raise ValueError('Applied inverse status must describe fresh installed controls only')
        for metric,raw_field in EXCESS_FIELDS.items():
            count=row[metric+'_violation_ticks'];peak=row[raw_field]
            if (group['raw_violation_ticks'][metric]!=count or group['raw_maximum_excess'][metric]!=peak
                    or sum(cell['violation_ticks'][metric] for cell in cells.values())!=count
                    or max(cell['maximum_excess'][metric] for cell in cells.values())!=peak):
                raise ValueError('Attribution does not reproduce complete physical counts and peaks')
        if (row['useful_deliveries']!=row['on_time']
                or row['effective_delivery_rate']!=row['on_time']/row['scheduled_releases']):
            raise ValueError('Effective delivery must retain all scheduled releases')
        item={key:row[key] for key in (*PROOF_KEYS,'episodes','scheduled_releases','attempted_requests',
            'useful_deliveries','effective_delivery_rate',*reporting.COUNTS,'unreleased',
            'scheduled_control_ticks','control_calls','control_calls_over_2ms','modeled_control_overruns',
            'control_skipped','inverse_infeasible','inverse_unconverged','prediction_steps')}
        item.update(updated_ticks=cells['feedback_updated']['physics_ticks'],
            held_ticks=cells['feedback_held']['physics_ticks'],eligible_cache_calls=calls,
            audited_feedback_calls=group['audited_feedback_calls'],cache_identity_checks=group['cache_identity_checks'],
            applied_infeasible_calls=cells['feedback_updated']['applied_infeasible_calls'],
            applied_unconverged_calls=cells['feedback_updated']['applied_unconverged_calls'])
        integrity.append(item)
        for category in ('feedback_updated','feedback_held'):
            cell=cells[category]
            attribution.append({key:row[key] for key in PROOF_KEYS}|dict(
                category=category,physics_ticks=cell['physics_ticks'],
                **{metric+'_violation_ticks':cell['violation_ticks'][metric] for metric in EXCESS_FIELDS},
                **{metric+'_maximum_excess':cell['maximum_excess'][metric] for metric in EXCESS_FIELDS},
                applied_infeasible_calls=cell['applied_infeasible_calls'],
                applied_unconverged_calls=cell['applied_unconverged_calls']))
    return integrity,attribution


def write_execution_integrity(integrity,attribution,out):
    _csv(out/'execution_integrity.csv',integrity)
    _csv(out/'execution_attribution.csv',attribution)
    shared=(' Each row retains 48 runs. Fixed MPC keeps the previously selected $N=12$ without retuning. '
            'Shared-host measurements drive the declared scheduling model.')
    def table(stem,headers,values,caption):
        lines=[r'\begin{table*}[t]',r'\centering\footnotesize',
            r'\caption{'+caption+shared+'}',r'\label{tab:scout-guard-'+stem+'}',
            r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{'+'l'*len(headers)+'}',
            r'\toprule',' & '.join(headers)+r'\\',r'\midrule']
        for index,row in enumerate(values):
            if index and index%(6 if stem=='attribution' else 3)==0:
                lines.append(r'\addlinespace[2pt]')
            lines.append(' & '.join(map(str,row))+r'\\')
        lines.extend((r'\bottomrule',r'\end{tabular}',r'\end{table*}'))
        (out/('paper_'+stem+'_integrity_table.tex')).write_text('\n'.join(lines)+'\n')
    def label(row):
        return [('P' if row['order']=='primary' else 'R')+str(row['budget_ms']),LABELS[row['method']]]
    table('delivery',('Group','Method','On time /1920',r'Effective [\%]','Late','Busy','Error','Unfinished','Unreleased'),
        [label(row)+[row['useful_deliveries'],f"{100*row['effective_delivery_rate']:.2f}",
                     row['late'],row['busy'],row['error'],row['unfinished'],row['unreleased']] for row in integrity],
        'Complete plan-delivery census. Effective delivery counts useful installed plans among every '
        'scheduled release, including busy/error/unfinished releases. These are modeled dispatch outcomes, '
        'not observed concurrent hardware deadlines.')
    table('inverse',('Group','Method','Calls','Cache checks/eligible','Overrun','Skip',
                     'Infeasible all/applied','Unconverged all/applied'),
        [label(row)+[row['control_calls'],f"{row['cache_identity_checks']}/{row['eligible_cache_calls']}",
            row['modeled_control_overruns'],row['control_skipped'],
            f"{row['inverse_infeasible']}/{row['applied_infeasible_calls']}",
            f"{row['inverse_unconverged']}/{row['applied_unconverged_calls']}"] for row in integrity],
        'Complete inverse and cache audit. All counts include computed calls later discarded on a '
        '2-ms overrun; applied counts refer only to fresh commands installed at a physical tick. '
        'Cache eligibility excludes skipped calls but includes discarded overrun calls. Infeasible and '
        'unconverged statuses can overlap. Held commands have no fresh inverse status.')
    table('attribution',('Group','Method','Applied mode','Ticks','Side $v$','Side $a$','Wheel $v$','Wheel $a$',
                          'Wheel $a$ excess'),
        [label(row)+[row['category'].removeprefix('feedback_'),row['physics_ticks'],
            *[row[metric+'_violation_ticks'] for metric in EXCESS_FIELDS],
            f"{row['motor_acceleration_maximum_excess']:.3g}"] for row in attribution],
        'Physical violations by the command actually applied. Side/wheel columns count violating '
        r'2-ms ticks; acceleration excess is in $\mathrm{m/s^2}$. Updated and held ticks sum to the '
        'complete trajectory; held ticks equal overruns plus skips. This is execution-mode attribution, '
        'not a counterfactual causal comparison. The CSV retains all four peak-excess metrics.')


def render(rows,out,kind):
    style._style()
    import matplotlib.pyplot as plt
    import numpy as np

    if kind=='compact':
        panels=COMPACT_PANELS
        footer='P/R: primary/reverse order · 50/100: budget (ms) · 48 reused starts per group · Shared host'
    elif kind=='outcomes':
        panels=(('motor_acceleration_violation_episodes','Episodes / 48','(a) Acceleration violations'),
                ('max_individual_wheel_acceleration_excess','Maximum excess (m/s²)','(b) Wheel acceleration excess'),
                ('successes','Successful starts / 48','(c) Docking success'),
                ('mean_restricted_settle_s','Restricted settling (s)','(d) Time to settle'),
                ('mean_execution_cost','Physical execution cost','(e) Executed cost'),
                ('modeled_delivery_p95_ms','Modeled P95 (ms)','(f) Modeled plan delivery'))
        footer='Actual services drive a sampled single-core scheduling model; delivery is not a measured concurrent end-to-end time.'
    else:
        panels=(('planner_p95_ms','Actual P95 (ms)','(a) Planner service'),
                ('service_p95_ms','Actual P95 (ms)','(b) Planner + reference service'),
                ('modeled_delivery_p95_ms','Modeled P95 (ms)','(c) Scheduled plan delivery'),
                ('control_p95_ms','Actual P95 (ms, log)','(d) 500 Hz control service'),
                ('control_calls_over_2ms','Executed calls > 2 ms','(e) Low-level service overruns'),
                ('control_total_cpu_s','CPU sum, 48 runs (s)','(f) Low-level CPU cost'))
        footer='Control-service quantiles exclude skipped ticks; skips and overruns remain in the complete tables.'
    fig,axes=plt.subplots(1,4,figsize=(7.16,2.3)) if kind=='compact' else plt.subplots(2,3,figsize=(7.16,4.5))
    keyed={(r['order'],r['budget_ms'],r['interface'],r['method']):r for r in rows}
    handles=[]
    for ax,(metric,ylabel,title) in zip(axes.flat,panels,strict=True):
        missing=[]
        scale=1.
        for interface in INTERFACES:
            for m,method in enumerate(METHODS):
                offset=(m-1)*.055
                xs=np.arange(4)+offset
                vals=[keyed[order,budget,interface,method][metric] for order,budget in GROUPS]
                ys=[np.nan if value is None else value/scale for value in vals]
                line,=ax.plot(xs,ys,color=COLORS[method],lw=1.05,
                    linestyle='-',marker='o',ms=3.6,mfc=COLORS[method],mew=.75,
                    label=LABELS[method])
                if ax is axes.flat[0]: handles.append(line)
                missing.extend((x,method) for x,value in zip(xs,vals,strict=True) if value is None)
        ax.set(xticks=np.arange(4),xticklabels=('P50','P100','R50','R100'),
               xlim=(-.25,3.25),ylabel=ylabel)
        ax.set_title(title,loc='left',fontsize=7.3 if kind=='compact' else 7.8,pad=7)
        style._clean(ax)
        finite=[r[metric]/scale for r in rows if r[metric] is not None]
        if metric=='control_p95_ms' and finite and min(finite)>0:
            ax.set_yscale('log')
            ax.set_ylim(min(finite)*.6,max(2.,max(finite))*1.4)
            ax.axhline(2,color='#697585',lw=.7,linestyle='--')
        elif kind=='compact' and metric=='service_p95_ms' and finite and min(finite)>0:
            from matplotlib.ticker import ScalarFormatter
            ax.set_yscale('log')
            ax.set_ylim(min(finite)*.7,max(finite)*1.4)
            ax.set_yticks((1,10,100))
            ax.yaxis.set_major_formatter(ScalarFormatter())
        elif metric in ('successes','motor_acceleration_violation_episodes'):
            ax.set_ylim(0,51);ax.set_yticks((0,16,32,48))
        elif metric=='mean_restricted_settle_s':
            ax.set_ylim(0,8.5)
        else:
            ax.set_ylim(0,max(finite,default=1.)*1.18 or 1.)
        if missing:
            top=ax.get_ylim()[1]
            for x,method in missing: ax.plot(x,.91*top,'x',color=COLORS[method],ms=4.5)
            ax.text(.5,.98,'Censored / unavailable ×',ha='center',va='top',
                    transform=ax.transAxes,fontsize=6.1,color='#525D6C')
    fig.legend(handles=handles,loc='upper center',ncol=3,frameon=False,
               bbox_to_anchor=(.5,1.015),fontsize=7.2,columnspacing=1.6,handlelength=2.)
    if kind=='compact':
        fig.text(.5,.015,footer,ha='center',fontsize=6.4,color='#525D6C')
        fig.subplots_adjust(left=.065,right=.99,bottom=.235,top=.72,wspace=.66)
    else:
        fig.text(.5,.068,'P/R: primary/reverse order · 50/100: budget (ms) · 48 reused starts per group',
                 ha='center',fontsize=6.8,color='#525D6C')
        fig.text(.5,.034,footer,ha='center',fontsize=6.15,color='#525D6C')
        fig.text(.5,.003,'Shared host · Single CPU affinity · All outcomes and tails retained',
                 ha='center',fontsize=6.5,color='#525D6C')
        fig.subplots_adjust(left=.08,right=.99,bottom=.17,top=.85,wspace=.43,hspace=.63)
    stem='scout_execution_guard_'+kind
    for suffix in ('pdf','svg','png'):
        fig.savefig(out/(stem+'.'+suffix),dpi=300,bbox_inches='tight',pad_inches=.045)
    plt.close(fig)


def write_tables(rows,out):
    def number(value):
        if value is None: return '--'
        return f'{value:.2e}' if 0<abs(value)<.001 else f'{value:.3f}'
    specs=(('task',('Success','Settle [s]','Cost'),('successes','mean_restricted_settle_s','mean_execution_cost')),
           ('timing',('Service P95','Model P95','Control P95','Control misses','Control CPU sum [s]','Total CPU sum [s]'),
            ('service_p95_ms','modeled_delivery_p95_ms','control_p95_ms','control_calls_over_2ms','control_total_cpu_s','total_measured_cpu_s')),
           ('constraint',('Side v eps','Side a eps','Wheel v eps','Wheel a eps','Wheel a ticks','Wheel a excess'),
            ('side_speed_violation_episodes','side_acceleration_violation_episodes','motor_speed_violation_episodes',
             'motor_acceleration_violation_episodes','motor_acceleration_violation_ticks','max_individual_wheel_acceleration_excess')))
    for stem,headers,keys in specs:
        cpu_note=(' CPU columns sum measured CPU time over all 48 episodes in that row; '
                  'they are neither per-request nor per-episode times.' if stem=='timing' else '')
        lines=[r'\begin{table*}[t]',r'\centering\small',
            r'\caption{Scout guarded-execution campaign: '+stem+
            r'. All 48 reused starts remain in each group. Fixed MPC retains $N=12$ to isolate the interface; it is not retuned. '
            r'Services are measured; delivery is a sampled scheduling model. Shared host.'+cpu_note+'}',
            r'\label{tab:scout-guarded-execution-'+stem+'}',r'\setlength{\tabcolsep}{4pt}',
            r'\begin{tabular}{ll'+'r'*len(keys)+'}',r'\toprule',
            'Order/budget & Method & '+' & '.join(headers)+r'\\',r'\midrule']
        for i,row in enumerate(rows):
            if i and i%3==0: lines.append(r'\addlinespace[2pt]')
            values=[]
            for key in keys:
                value=row[key]
                values.append(str(value)+'/48' if key=='successes' else str(value) if type(value) is int else number(value))
            group=('P' if row['order']=='primary' else 'R')+f"/{row['budget_ms']}"
            lines.append(' & '.join((group,LABELS[row['method']],*values))+r'\\')
        lines.extend((r'\bottomrule',r'\end{tabular}',r'\end{table*}'))
        (out/('paper_'+stem+'_table.tex')).write_text('\n'.join(lines)+'\n')


def write_compact_figure(out,configuration):
    path=(out/'scout_execution_guard_compact.pdf').resolve()
    try: path=path.relative_to(ROOT)
    except ValueError: pass
    caption=('Scout Mini on 48 reused starts per group. All planners share one executor; '
        'Fixed MPC retains $N=12$ without retuning. Panels show docking success, mean restricted '
        'settling, full-episode execution cost, and (d) actual planner-plus-reference service P95 '
        'on a shared host. Both budgets and orders are retained. Modeled delivery and '
        'individual-wheel violations sampled every 2 ms remain in the supplement.')
    (out/'paper_compact_figure.tex').write_text('\n'.join((r'\begin{figure*}[t]',r'\centering',
        r'\includegraphics[width=.99\textwidth]{\detokenize{'+str(path)+'}}',
        r'\caption{'+caption+'}',r'\label{fig:scout}',r'\end{figure*}'))+'\n')


def physical_campaign_rows(current,prior):
    """Separately labelled physical outcomes only; never compare timing here."""
    old_rows=measured_rows(prior)
    new_rows=measured_rows(current)
    old_cases={r['case_id'] for r in prior['per_episode']}
    new_cases={r['case_id'] for r in current['per_episode']}
    if old_cases!=new_cases or len(new_cases)!=48:
        raise ValueError('Separate-campaign diagnostics must retain the same 48 registered starts')
    fields=('order','budget_ms','interface','method','episodes','scheduled_control_ticks',
        'motor_speed_violation_episodes','motor_speed_violation_ticks','max_individual_wheel_speed_excess',
        'motor_acceleration_violation_episodes','motor_acceleration_violation_ticks',
        'max_individual_wheel_acceleration_excess')
    return [dict(campaign=campaign,**{key:row[key] for key in fields})
        for campaign,rows in (('prior reuse campaign',old_rows),('current guard campaign',new_rows))
        for row in rows]


def write_physical_campaign_table(rows,out):
    _csv(out/'separate_campaign_physical_metrics.csv',rows)
    lines=[r'\begin{table*}[t]',r'\centering\small',
        r'\caption{Physical wheel diagnostics from separate registered campaigns on the same 48 starts. '
        r'This descriptive table is not a contemporaneous timing or causal comparison. '
        r'All individual-wheel violations, including held-command events, remain. '
        r'No timing measurements are pooled across campaigns.}',
        r'\label{tab:scout-separate-campaigns}',r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{llllrrrrrr}',r'\toprule',
        r'Campaign & Order/budget & Interface & Method & $v$ eps & $v$ ticks & $v$ excess & $a$ eps & $a$ ticks & $a$ excess\\',
        r'\midrule']
    for row in rows:
        values=[('P' if row['order']=='primary' else 'R')+f"/{row['budget_ms']}",
            row['interface'],LABELS[row['method']]]
        for key in ('motor_speed_violation_episodes','motor_speed_violation_ticks',
                    'max_individual_wheel_speed_excess','motor_acceleration_violation_episodes',
                    'motor_acceleration_violation_ticks','max_individual_wheel_acceleration_excess'):
            value=row[key]
            values.append(str(value) if type(value) is int else f'{value:.3g}')
        lines.append(' & '.join((row['campaign'],*values))+r'\\')
    lines.extend((r'\bottomrule',r'\end{tabular}',r'\end{table*}'))
    (out/'paper_separate_campaign_physical_table.tex').write_text('\n'.join(lines)+'\n')


def guard_integrity_rows(report):
    """Recheck the complete guard census against episodes and physical proof."""
    rows=measured_rows(report)
    # This also validates every updated/held count, physical peak and cache call.
    execution_integrity_rows(report)
    configuration=report.get('guard_configuration')
    if (not isinstance(configuration,dict) or configuration!=report['provenance'].get('guard_configuration')
            or type(configuration.get('hold_steps')) is not int or configuration['hold_steps'] not in (1,3)
            or type(configuration.get('restoration_iterations')) is not int
            or configuration['restoration_iterations']<=0
            or type(configuration.get('reference_speed_reserve_mps')) not in (int,float)
            or not 0<configuration['reference_speed_reserve_mps']<.75
            or not isinstance(configuration.get('reference_reserve_policy'),str)
            or not configuration['reference_reserve_policy']):
        raise ValueError('Publication needs the complete registered guard configuration')
    proof={tuple(group[key] for key in PROOF_KEYS):group
           for group in report['provenance']['physics']['attribution_groups']}
    grouped={tuple(row[key] for key in PROOF_KEYS):[] for row in rows}
    seen=set();episode_output=[]
    def counts(item):
        # Adapt published field names to the same pure raw-counter validator.
        candidate={key:item[key] for key in ('phase','interface','control_skipped',
                                           'inverse_infeasible','inverse_unconverged')}
        candidate.update(physics_ticks=item['scheduled_control_ticks'],
            control_overruns=item['modeled_control_overruns'],
            guard_counts={field:item.get('guard_'+field) for field in reporting.GUARD_FIELDS})
        return reporting._guard_counts(candidate)
    for episode in report['per_episode']:
        key=tuple(episode[field] for field in PROOF_KEYS)
        identity=key+(episode['case_id'],)
        if key not in grouped or identity in seen or episode['scheduled_control_ticks']!=4000:
            raise ValueError('Guard publication needs every unique complete episode')
        seen.add(identity)
        counters=counts(episode)
        grouped[key].append(counters)
        episode_output.append({field:episode[field] for field in (*PROOF_KEYS,'case_id')}|counters)
    output=[]
    for row in rows:
        key=tuple(row[field] for field in PROOF_KEYS);group=proof[key]
        counters=counts(row)
        if (len(grouped[key])!=48 or any(sum(item[field] for item in grouped[key])!=counters[field]
                for field in reporting.GUARD_FIELDS)
                or not isinstance(group.get('guard_counts'),dict)
                or any(type(value) is not int for value in group['guard_counts'].values())
                or group['guard_counts']!=counters
                or type(group.get('guard_identity_checks')) is not int
                or group['guard_identity_checks']!=counters['computed_calls']
                or group['audited_feedback_calls']!=counters['computed_calls']
                or group['cache_identity_checks']!=counters['computed_calls']
                or group['attribution']['feedback_updated']['physics_ticks']!=counters['applied_calls']
                or any(group['attribution']['feedback_updated'][field]!=counters[field]
                    for field in ('applied_infeasible_calls','applied_unconverged_calls'))):
            raise ValueError('Guard summary, episodes and independent proof disagree')
        output.append({field:row[field] for field in PROOF_KEYS}|dict(episodes=48,
            hold_steps=configuration['hold_steps'],restoration_iterations=configuration['restoration_iterations'],
            reference_reserve_policy=configuration['reference_reserve_policy'],
            reference_speed_reserve_mps=configuration['reference_speed_reserve_mps'],
            internal_reference_cap_mps=.75-configuration['reference_speed_reserve_mps'],
            guard_identity_checks=group['guard_identity_checks'],
            cache_identity_checks=group['cache_identity_checks'],
            scheduler_overruns=row['modeled_control_overruns'],scheduler_skipped=row['control_skipped'])|counters)
    return output,episode_output


def write_guard_integrity(rows,episodes,out):
    """Expose every computed/applied status without interpreting holds as safe."""
    if len(rows)!=12 or len(episodes)!=576:
        raise ValueError('Complete guard publication requires 12 groups and 576 episodes')
    _csv(out/'guard_integrity.csv',rows)
    _csv(out/'guard_episode_metrics.csv',episodes)
    scopes=(
        ('proposal',('Computed','Guard checked','One-step fail','L-step fail','Unconverged'),
         ('computed_calls','guard_identity_checks','proposal_infeasible_calls',
          'proposal_hold_infeasible_calls','proposal_unconverged_calls'),
         'Nominal proposal statuses. One-step raw feasibility, full L-step admission and inverse '
         'residual convergence are separate. Guard identity covers every eligible computed call, '
         'including results discarded on overrun.'),
        ('recovery',('Rejected','Attempted','Restored','Exhausted','Failed hold','Hold one-step fail'),
         ('rejected_calls','restoration_attempted_calls','restoration_succeeded_calls',
          'exhausted_calls','failed_hold_calls','held_fallback_infeasible_calls'),
         'Bounded restoration outcomes. A failed hold is explicitly unaccepted; a first-step-feasible '
         'hold is not an L-step or indefinite-hold certificate. All failed calls remain.'),
        ('application',('Applied','Final infeasible','Final unconverged','Applied failed hold',
                        'Applied infeasible','Applied unconverged'),
         ('applied_calls','final_infeasible_calls','final_unconverged_calls',
          'applied_failed_hold_calls','applied_infeasible_calls','applied_unconverged_calls'),
         'Final computed versus actually applied results. Final statuses include discarded '
         'overrun results; applied counts exclude scheduler-held ticks. An on-time guard fallback '
         'with a fresh prediction belongs to updated-mode physical attribution.'))
    for stem,headers,fields,caption in scopes:
        lines=[r'\begin{table*}[t]',r'\centering\small',
            r'\caption{'+caption+' Each row retains all 48 starts.}',
            r'\label{tab:scout-guard-'+stem+'}',r'\setlength{\tabcolsep}{4pt}',
            r'\begin{tabular}{ll'+'r'*len(fields)+'}',r'\toprule',
            'Group & Method & '+' & '.join(r'\shortstack{'+header.replace(' ',r'\\')+'}' for header in headers)+r'\\',r'\midrule']
        for row in rows:
            label=('P' if row['order']=='primary' else 'R')+str(row['budget_ms'])
            lines.append(' & '.join((label,LABELS[row['method']],*(str(row[field]) for field in fields)))+r'\\')
        lines.extend((r'\bottomrule',r'\end{tabular}',r'\end{table*}'))
        (out/('paper_guard_'+stem+'_table.tex')).write_text('\n'.join(lines)+'\n')
    cfg=rows[0]
    lines=['','## Shared execution guard','',
        f"The registered common controller uses L={cfg['hold_steps']}, at most "
        f"{cfg['restoration_iterations']} restoration iterations and reference policy "
        f"`{cfg['reference_reserve_policy']}`. Its internal speed reserve is "
        f"{cfg['reference_speed_reserve_mps']:.17g} m/s and reference cap is "
        f"{cfg['internal_reference_cap_mps']:.17g} m/s. The actual physical speed/acceleration "
        'limits remain 0.75 m/s and 1 m/s². This common execution change is distinct from PACES\' '
        'same-solution candidate exclusion.','',
        '| Group | Method | Computed / guard-audited | Rejected / restored | Uncertified guard fallbacks | Applied guard fallbacks | Applied infeasible / unconverged |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        label=('P' if row['order']=='primary' else 'R')+str(row['budget_ms'])
        lines.append('| '+' | '.join((label,LABELS[row['method']],
            f"{row['computed_calls']} / {row['guard_identity_checks']}",
            f"{row['rejected_calls']} / {row['restoration_succeeded_calls']}",
            str(row['failed_hold_calls']),str(row['applied_failed_hold_calls']),
            f"{row['applied_infeasible_calls']} / {row['applied_unconverged_calls']}"))+' |')
    lines+=['','`guard_integrity.csv` retains all 16 status counters, configuration, guard/cache '
        'checks and scheduler overruns/skips. `guard_episode_metrics.csv` retains every episode. '
        'Computed counters include results discarded on overrun. An uncertified guard hold can be '
        'one-step feasible; it must not be interpreted as successful full admission. Such a fresh '
        'fallback belongs to updated-command attribution. Scheduler-held commands carry no fresh '
        'prediction and remain separate. Actual physical violations are retained regardless of '
        'proposal status, task success or deadline compliance. Previous campaigns remain available '
        'as separately registered historical evidence; their timing is not pooled here.']
    with (out/'RESULTS.md').open('a') as stream:
        stream.write('\n'.join(lines)+'\n')


def candidate_savings(records,phase,expected_requests,scheduled_releases):
    """Count same-input audit work, retaining repeated source requests."""
    count=0;full_qps=0;paces_qps=0;fixed_qps=0;seen=set();histogram=Counter()
    for row in records:
        key=tuple(row[field] for field in (*PROOF_KEYS,'case_id','cycle'))
        if (key in seen or row.get('phase')!=phase or row.get('passed') is not True
                or row.get('status')!='matched_plans'
                or not row.get('checks') or not all(value is True for value in row['checks'].values())):
            raise ValueError('Candidate census requires every complete unique audited request')
        seen.add(key)
        a,b,c=row['full'],row['paces'],row['fixed']
        if (a['T']!=b['T'] or a['J']!=b['J'] or a['queue']!=b['queue']
                or any(type(plan['qps']) is not int or plan['qps']<=0 for plan in (a,b,c))
                or a['qps']!=len(row['full_candidate_costs'])
                or a['qps']!=58 or c['qps']!=1 or b['qps']>a['qps']
                or row['screen_audit']['evaluated_candidates']!=b['qps']
                or row['screen_audit']['skipped_candidates']!=a['qps']-b['qps']):
            raise ValueError('Candidate work or exact plan identity differs from audit')
        count+=1;full_qps+=a['qps'];paces_qps+=b['qps'];fixed_qps+=c['qps']
        histogram[b['qps']]+=1
    if count!=expected_requests or not 0<count<=scheduled_releases:
        raise ValueError('Same-input candidate census is incomplete')
    return dict(phase=phase,scheduled_releases=scheduled_releases,audited_requests=count,
        scheduled_releases_without_new_input=scheduled_releases-count,
        full_candidate_solves=full_qps,paces_candidate_solves=paces_qps,fixed_candidate_solves=fixed_qps,
        avoided_candidate_solves=full_qps-paces_qps,
        avoided_percent=100*(1-paces_qps/full_qps),
        paces_candidates_per_request=paces_qps/count,paces_candidates_min=min(histogram),
        paces_candidates_max=max(histogram),exact_horizon_objective_queue_matches=count,
        maximum_objective_difference=0.,maximum_complete_queue_difference=0.)


def same_input_savings(study,reports):
    import gzip
    output=[];proofs={}
    for phase in ('immediate','measured'):
        report=reports[phase];proof=report['provenance']['identity'];path=study/phase/'same_input.jsonl.gz'
        if proof.get('passed') is not True or proof.get('audit_sha256')!=style.digest(path):
            raise ValueError('Candidate census needs the admitted raw-bound numerical audit')
        expected=sum(row['attempted_requests'] for row in report['groups'])
        scheduled=sum(row['scheduled_releases'] for row in report['groups'])
        if proof['audited_requests']!=expected:
            raise ValueError('Audited request and original attempted-request census differs')
        with gzip.open(path,'rt') as stream:
            output.append(candidate_savings((json.loads(line) for line in stream),phase,expected,scheduled))
        proofs[phase]=dict(audit_sha256=style.digest(path),raw_sha256=report['provenance']['raw_sha256'])
    a,b=output
    summed=('scheduled_releases','audited_requests','scheduled_releases_without_new_input',
        'full_candidate_solves','paces_candidate_solves','fixed_candidate_solves',
        'avoided_candidate_solves','exact_horizon_objective_queue_matches')
    total=dict(phase='all_test_requests',**{key:a[key]+b[key] for key in summed})
    total.update(avoided_percent=100*(1-total['paces_candidate_solves']/total['full_candidate_solves']),
        paces_candidates_per_request=total['paces_candidate_solves']/total['audited_requests'],
        paces_candidates_min=min(a['paces_candidates_min'],b['paces_candidates_min']),
        paces_candidates_max=max(a['paces_candidates_max'],b['paces_candidates_max']),
        maximum_objective_difference=0.,maximum_complete_queue_difference=0.)
    output.append({key:total[key] for key in output[0]})
    return output,proofs


def write_same_input_savings(rows,proofs,out):
    _csv(out/'same_input_candidate_savings.csv',rows)
    scope=('Same-input audit candidate solves, counted once per attempted source request; '
        'requests can repeat identical inputs and include all three source-controller trajectories. '
        'These are offline audit work counts, not measurements of online latency or unique independent '
        'inputs. Identity uses the inherited numerical screening diagnostics, not a new interval certificate.')
    (out/'same_input_candidate_provenance.json').write_text(json.dumps(dict(scope=scope,phases=proofs),
        indent=2,allow_nan=False)+'\n')
    lines=['','## Same-input candidate work','',scope,'',
        '| Phase | Audited requests | Releases without new input | Full solves | PACES solves | Solves avoided | Reduction |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| '+' | '.join((row['phase'],str(row['audited_requests']),
            str(row['scheduled_releases_without_new_input']),str(row['full_candidate_solves']),
            str(row['paces_candidate_solves']),str(row['avoided_candidate_solves']),
            f"{row['avoided_percent']:.4f}%"))+' |')
    lines+=['','All audited Full/PACES horizons, objective values and entire recovered command queues '
        'match exactly; maximum objective and queue differences are zero. The fixed baseline is '
        'separately checked against its canonical N=12 candidate. Releases without an input remain '
        'in the closed-loop delivery denominator and are not described as audited planning requests.']
    with (out/'RESULTS.md').open('a') as stream:stream.write('\n'.join(lines)+'\n')


def publish(study,out,registration=None,prior_data=None,prior_registration=None):
    study,out=Path(study),Path(out)
    registry=Path(registration) if registration else (
        study/'registration.json' if (study/'registration.json').exists()
        else ROOT/'experiments/scout_execution_guard/registration.json')
    reports={phase:reporting.load_admitted(study/phase,registry) for phase in ('immediate','measured')}
    for phase,result in reports.items():
        stored=study/phase/'report/report.json'
        if stored.exists() and style.read(stored)!=result:
            raise ValueError('Stored report does not reproduce from complete admitted raw data')
        if result['provenance']['shared_host'] is not True or result['provenance']['exclusive_timing'] is not False:
            raise ValueError('This figure requires the recorded shared-host campaign scope')
    rows=measured_rows(reports['measured'])
    integrity,attribution=execution_integrity_rows(reports['measured'])
    guard_rows,guard_episodes=guard_integrity_rows(reports['measured'])
    comparisons=paces_comparison_rows(reports['measured'])
    candidate_rows,candidate_proofs=same_input_savings(study,reports)
    if len(reports['immediate']['per_episode'])!=144 or len(reports['immediate']['groups'])!=3:
        raise ValueError('Complete immediate diagnostic required')
    historical=None;physical_rows=None
    if prior_data is not None:
        from experiments.scout_execution_reuse import report as previous_reporting
        historical=previous_reporting.load_admitted(Path(prior_data)/'measured',prior_registration)
        physical_rows=physical_campaign_rows(reports['measured'],historical)
    out.mkdir(parents=True,exist_ok=True)
    _csv(out/'measured_metrics.csv',rows)
    _csv(out/'immediate_metrics.csv',reports['immediate']['groups'])
    _csv(out/'task_strata.csv',reports['measured']['stratified'])
    (out/'zero_low_level_miss_diagnostic.json').write_text(json.dumps(
        reports['measured']['zero_low_level_miss_diagnostic'],indent=2,allow_nan=False)+'\n')
    render(rows,out,'outcomes');render(rows,out,'timing');render(rows,out,'compact')
    write_tables(rows,out);write_compact_figure(out,reports['measured']['guard_configuration'])
    write_execution_integrity(integrity,attribution,out)
    write_paces_comparisons(comparisons,out)
    write_guard_integrity(guard_rows,guard_episodes,out)
    write_same_input_savings(candidate_rows,candidate_proofs,out)
    if physical_rows is not None:
        write_physical_campaign_table(physical_rows,out)
    caption=('Scout Mini: all three planners use the same registered one-step guard, bounded '
        'restoration and model-derived internal reference reserve. The previous high-level QP problems, '
        'precision, guidance, horizon policies, physical constraints and inverse residual tolerance '
        'are retained. Full, PACES and fixed N=12 each reuse all 48 '
        'original test starts; this is a regression cohort, not a new holdout. N=12 is retained to isolate '
        'the execution change and is not claimed optimal for the new interface. All budgets and both orders '
        'are retained. Planner/reference and low-level services are measured separately on a shared host. '
        'Delivery latency is produced by the declared sampled preemptive single-core scheduling model, '
        'not by measured OS concurrency or an observed end-to-end loop. Low-level overruns hold the previous '
        'command; skipped control ticks remain in the denominators but are excluded from service-time '
        'quantiles. Unfinished delivery tails are censored, not dropped. Acceleration and speed violations '
        'are reported separately for side means and individual wheels, as episode counts, 2 ms tick counts '
        'and maximum excesses. Physical task success keeps the original thresholds independently of those '
        'constraint diagnostics. The zero-low-level-miss subset is diagnostic and never replaces the full '
        'population. The common physical cost uses mean squared targets per side, including differential '
        'correction effort; it is not energy. CPU panels and columns show sums over the 48 episodes in '
        'each group, not per-request or per-episode averages. Total measured CPU includes complete outer '
        'planner/reference CPU plus low-level CPU, excluding physical integration and offline setup. '
        'The plots show only this registered campaign; prior-controller timings from separately run '
        'campaigns are not pooled or presented as simultaneous controls. Physical constraint benefits '
        'belong to the common execution interface, not PACES. The compact figure reports docking '
        'success, mean restricted settling, full-episode execution cost, and panel (d) measured '
        'planner-plus-reference service P95; the supplementary timing figure retains modeled delivery '
        'P95 separately. Execution-integrity tables retain every release, computed inverse failure, '
        'applied inverse failure, updated/held physical tick and eligible/cache-audited call. Computed '
        'calls include proposals discarded on overrun; held commands have no fresh inverse status. '
        'Execution-mode attribution does not itself establish counterfactual causality. '
        'Guard-status tables additionally retain rejected nominal proposals, bounded restorations and '
        'uncertified failed holds, including failures discarded on overrun. A failed guard hold with '
        'a fresh fallback prediction belongs to updated-mode attribution, not scheduler-held mode.\n')
    configuration=reports['measured']['guard_configuration']
    caption+=(f"Registered guard: L={configuration['hold_steps']}, restoration cap "
        f"{configuration['restoration_iterations']}, reference reserve "
        f"{configuration['reference_speed_reserve_mps']:.17g} m/s, internal reference cap "
        f"{(.75-configuration['reference_speed_reserve_mps']):.17g} m/s. "
        'These shared execution settings leave the physical 0.75 m/s and 1 m/s² limits unchanged.\n')
    (out/'caption.txt').write_text(caption)
    provenance=dict(schema=1,script_sha256=style.digest(__file__),report_script_sha256=style.digest(reporting.__file__),
        phases={phase:r['provenance'] for phase,r in reports.items()},
        separate_campaign_physical_provenance=None if historical is None else historical['provenance'],
        artifacts={p.name:style.digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='provenance.json'})
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2,allow_nan=False)+'\n')
    return provenance


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--prior-data',type=Path,help='Optional preceding reuse campaign; physical diagnostics only')
    parser.add_argument('--prior-registration',type=Path)
    args=parser.parse_args()
    publish(args.data,args.out,args.registration,args.prior_data,args.prior_registration)
