"""Scout actuator figures from complete admitted simulation archives only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from experiments.scout_actuation import report as reporting
from figure_source.publication import scout_fixed_mpc as style

GROUPS=(('primary',50),('primary',100),('reverse',50),('reverse',100))
METHODS=('full','paces','fixed')
INTERFACES=('step','feedback')
LABELS=dict(full='Full scan',paces='PACES',fixed='Fixed MPC')
COLORS=dict(full='#8DA9CA',paces='#39376B',fixed='#A26345')


def measured_rows(report):
    rows=report['groups']
    keyed={(r['order'],r['budget_ms'],r['interface'],r['method']):r for r in rows}
    expected={(order,budget,interface,method) for order,budget in GROUPS
              for interface in INTERFACES for method in METHODS}
    if len(rows)!=24 or set(keyed)!=expected or len(report['per_episode'])!=1152:
        raise ValueError('Keep all interfaces, methods, budgets and both execution orders')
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


def render(rows,out,kind):
    style._style()
    import matplotlib.pyplot as plt
    import numpy as np

    if kind=='compact':
        panels=(('max_individual_wheel_acceleration_excess','Peak excess (m/s²)','(a) Acceleration'),
                ('motor_acceleration_violation_ticks','Violating ticks (×10³)','(b) Sampled violations'),
                ('modeled_delivery_p95_ms','P95 (ms, model)','(c) Modeled delivery'),
                ('successes','Successful starts / 48','(d) Docking success'))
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
        scale=1000. if kind=='compact' and metric=='motor_acceleration_violation_ticks' else 1.
        for interface in INTERFACES:
            for m,method in enumerate(METHODS):
                offset=(m-1)*.045+(-.012 if interface=='step' else .012)
                xs=np.arange(4)+offset
                vals=[keyed[order,budget,interface,method][metric] for order,budget in GROUPS]
                ys=[np.nan if value is None else value/scale for value in vals]
                line,=ax.plot(xs,ys,color=COLORS[method],lw=1.05,
                    linestyle=':' if interface=='step' else '-',
                    marker='s' if interface=='step' else 'o',ms=3.6,
                    mfc='white' if interface=='step' else COLORS[method],mew=.75,
                    label=LABELS[method]+' · '+interface)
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
    stem='scout_actuation_'+kind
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
            r'\caption{Scout execution-interface comparison: '+stem+
            r'. All 48 reused starts remain in each group. Fixed MPC retains $N=12$ to isolate the interface; it is not retuned. '
            r'Services are measured; delivery is a sampled scheduling model. Shared host.'+cpu_note+'}',
            r'\label{tab:scout-actuation-'+stem+'}',r'\setlength{\tabcolsep}{4pt}',
            r'\begin{tabular}{lll'+'r'*len(keys)+'}',r'\toprule',
            'Order/budget & Interface & Method & '+' & '.join(headers)+r'\\',r'\midrule']
        for i,row in enumerate(rows):
            if i and i%6==0: lines.append(r'\addlinespace[2pt]')
            values=[]
            for key in keys:
                value=row[key]
                values.append(str(value)+'/48' if key=='successes' else str(value) if type(value) is int else number(value))
            group=('P' if row['order']=='primary' else 'R')+f"/{row['budget_ms']}"
            lines.append(' & '.join((group,row['interface'],LABELS[row['method']],*values))+r'\\')
        lines.extend((r'\bottomrule',r'\end{tabular}',r'\end{table*}'))
        (out/('paper_'+stem+'_table.tex')).write_text('\n'.join(lines)+'\n')


def write_compact_figure(out):
    path=(out/'scout_actuation_compact.pdf').resolve()
    try: path=path.relative_to(ROOT)
    except ValueError: pass
    caption=('Scout Mini execution interfaces on 48 reused starts per group. Step applies the previous '
        'servo-target interface; feedback uses the sampled wheel governor. All six interface/planner '
        'combinations and both timing orders are shown. Violations concern individual wheels at 2-ms samples. '
        'Planner and governor services are measured separately; the displayed delivery P95 comes from '
        'the declared single-core scheduling model, not measured concurrent execution. Fixed MPC retains '
        '$N=12$ without retuning. Shared-host conditions apply.')
    (out/'paper_compact_figure.tex').write_text('\n'.join((r'\begin{figure*}[t]',r'\centering',
        r'\includegraphics[width=.99\textwidth]{\detokenize{'+str(path)+'}}',
        r'\caption{'+caption+'}',r'\label{fig:scout}',r'\end{figure*}'))+'\n')


def publish(study,out,registration=None):
    study,out=Path(study),Path(out)
    registry=Path(registration) if registration else (
        study/'registration.json' if (study/'registration.json').exists()
        else ROOT/'experiments/scout_actuation/registration.json')
    reports={phase:reporting.load_admitted(study/phase,registry) for phase in ('immediate','measured')}
    for phase,result in reports.items():
        stored=study/phase/'report/report.json'
        if stored.exists() and style.read(stored)!=result:
            raise ValueError('Stored report does not reproduce from complete admitted raw data')
        if result['provenance']['shared_host'] is not True or result['provenance']['exclusive_timing'] is not False:
            raise ValueError('This figure requires the recorded shared-host campaign scope')
    rows=measured_rows(reports['measured'])
    if len(reports['immediate']['per_episode'])!=288 or len(reports['immediate']['groups'])!=6:
        raise ValueError('Complete immediate diagnostic required')
    out.mkdir(parents=True,exist_ok=True)
    _csv(out/'measured_metrics.csv',rows)
    _csv(out/'immediate_metrics.csv',reports['immediate']['groups'])
    _csv(out/'task_strata.csv',reports['measured']['stratified'])
    (out/'zero_low_level_miss_diagnostic.json').write_text(json.dumps(
        reports['measured']['zero_low_level_miss_diagnostic'],indent=2,allow_nan=False)+'\n')
    render(rows,out,'outcomes');render(rows,out,'timing');render(rows,out,'compact')
    write_tables(rows,out);write_compact_figure(out)
    caption=('Scout Mini: the old step interface and the sampled feedback interface use identical high-level '
        'QP problems, precision, guidance and horizon policies. Full, PACES and fixed N=12 each reuse all 48 '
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
        'planner/reference CPU plus low-level CPU, excluding physical integration and offline setup.\n')
    (out/'caption.txt').write_text(caption)
    provenance=dict(schema=1,script_sha256=style.digest(__file__),report_script_sha256=style.digest(reporting.__file__),
        phases={phase:r['provenance'] for phase,r in reports.items()},
        artifacts={p.name:style.digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='provenance.json'})
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2,allow_nan=False)+'\n')
    return provenance


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--registration',type=Path)
    args=parser.parse_args()
    publish(args.data,args.out,args.registration)
