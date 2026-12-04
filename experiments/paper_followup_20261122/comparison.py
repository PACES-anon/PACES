"""Source-bound three-method tables; no new timing or inferred tail samples."""
from __future__ import annotations
import argparse, csv, hashlib, io, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'data'
HOSTS = {
    'Gold 6430': 'experiments/gc_lifetime_confirmation/rental',
    'Platinum 8358': 'experiments/rental_hover_repeat/rental',
    'Threadripper PRO 7965WX': 'experiments/rental_hover_repeat/workstation/campaign',
}
LABEL = {'full': 'Full', 'paces': 'PACES', 'fixed_refined': 'Fixed', 'fixed': 'Fixed'}
DISPLAY_HOST = {'Gold 6430': '6430', 'Platinum 8358': '8358', 'Threadripper PRO 7965WX': '7965WX'}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def collect():
    sources, hover, scout = {}, [], []
    def read(rel):
        p = ROOT / rel
        sources[rel] = sha(p)
        return json.loads(p.read_text())
    for host, base in HOSTS.items():
        pub = read(base + '/report/publication.json')
        rel = base + '/report/plot_data.json'
        d = read(rel)
        assert pub['ready'] and sources[rel] == pub['files']['plot_data.json']
        for g in d['measured_groups']:
            for key in ('full', 'paces', 'fixed_refined'):
                m = g['methods'][key]
                s, p, c = m['statistics'], m['physical_checks'], m['cost_vs_fixed']
                assert s['qp_count_unknown_requests'] == 0
                assert s['logged_attempt_work_unknown'] == 0
                assert c['paired_complete_cost_cases'] == p['episodes'] == 48
                assert c['incomplete_cost_exclusions'] == 0
                assert s['valid'] == p['requests'] == 960
                assert p['scheduled'] == p['on_time'] == 960
                assert sum(p['first_install_ticks'].values()) == p['episodes']
                assert p['first_tick'] == p['first_install_ticks'].get('1', 0)
                assert abs(s['requests_p95_ms'] - p['p95_ms']) < 1e-10
                hover.append(dict(host=host, order=g['phase'], deadline_ms=g['budget_ms'],
                    method=LABEL[key], episodes=p['episodes'], requests=p['requests'],
                    p50_ms=s['requests_p50_ms'], p95_ms=s['requests_p95_ms'],
                    p99_ms=s['requests_p99_ms'], first_5ms=p['first_tick'],
                    success=p['successes'], on_time=p['on_time'], scheduled=p['scheduled'],
                    executed_cost_mean=p['full_duration_cost_sum']/p['episodes'],
                    cost_vs_fixed_pct=c['paired_sum_cost_change_percent'],
                    cost_vs_fixed_ci95=[c['paired_sum_cost_change_percent_low'],c['paired_sum_cost_change_percent_high']],
                    candidate_qps=s['logged_candidate_qps'], refinement_qps=s['logged_refinement_qps'],
                    logged_lower_evaluations=s['logged_certificate_evaluations'],
                    raw_violations=p['raw_violations'], applied_violations=p['applied_violations'],
                    failed_attempt_raw_violations=p['failed_attempt_raw_violations']))
    d = read('experiments/task_value_measured/data/summary.json')
    assert d['fixed_horizon'] == 10 and d['distinct_test_starts'] == 48
    for g in d['groups']:
        for key in ('full', 'paces', 'fixed'):
            s = g['methods'][key]
            assert s['on_time'] + s['late'] + s['busy'] == s['scheduled'] == 1920
            assert s['attempted_requests'] == s['on_time'] + s['late']
            scout.append(dict(order=g['order'],deadline_ms=g['budget_ms'],method=LABEL[key],
                episodes=s['episodes'], success=s['successes'], p95_ms=s['p95_ms'],
                on_time=s['on_time'], scheduled=s['scheduled'], late=s['late'], busy=s['busy'],
                attempts=s['attempted_requests'], settle_s=s['settle_s'], executed_cost_mean=s['cost'],
                cost_vs_fixed_pct=100*(s['cost']/g['methods']['fixed']['cost']-1),
                wheel_acceleration_violation_ticks=s['motor_acceleration_violation_ticks'],
                    wheel_acceleration_violation_episodes=s['motor_acceleration_violation_episodes'],
                    paces_settle_vs_fixed_pct_ci95=g['settle_vs_fixed_pct_ci95'] if key=='paces' else None,
                    paces_cost_vs_fixed_pct_ci95=g['cost_vs_fixed_pct_ci95'] if key=='paces' else None))
    assert len(hover) == 36 and len(scout) == 12
    return dict(schema=1, sources=sources, hover=hover, scout=scout,
        scope={'hover':'Original seven-horizon PACES; archived complete-request point estimates, all four-second flights retained. Fixed N=30. A first 5-ms hit is actual installation, not service time alone.',
               'scout':'Archived eight-second measured-delay simulation; failures have capped settling=8 s and remain in mean cost. Fixed N=10. No P50/P99 or 5-ms metric inferred from a summary that does not contain them.',
               'work':'Candidate QPs, SQP QPs and logged lower-bound evaluations are distinct counts; lower counts exclude upper validations and unsuccessful checks. Fixed uses SQP directly and has zero outer candidate-QP calls. Counts are totals over 960 requests; no timing inferred from work counts.',
               'uncertainty':'Existing paired start-cluster intervals retained for hover cost; these are conditional on recorded campaigns, not rerun confidence intervals.',
               'amd':'Pooled P99 is an already archived publication-bound estimate. Missing local per-request archive prevents new release-stratified P99/CI computation.'})

def csv_text(rows):
    b=io.StringIO(); w=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    return b.getvalue()

def tables(d):
    lines=['% Generated by comparison.py; archived observations only.']
    for i, host in enumerate(HOSTS):
        lines += [r'\begin{table}[H]\centering\small',
          r'\caption{Hover latency and outcomes on '+DISPLAY_HOST[host]+r'.}',
          r'\label{tab:followup-hover-'+str(i)+r'}',r'\setlength{\tabcolsep}{4pt}',
          r'\begin{tabular}{@{}llrrrrrrr@{}}\toprule',
          r'Deadline/order & Method & P50 & P95 & P99 & 5-ms hit & Capture & Mean cost & $\Delta C$ (\%)\\\midrule']
        for j,row in enumerate(x for x in d['hover'] if x['host']==host):
            if j and j%3==0: lines.append(r'\addlinespace')
            cond=f"{row['deadline_ms']}/"+('P' if row['order']=='primary' else 'R') if j%3==0 else ''
            lines.append(f"{cond} & {row['method']} & {row['p50_ms']:.2f} & {row['p95_ms']:.2f} & {row['p99_ms']:.2f} & {row['first_5ms']}/48 & {row['success']}/48 & {row['executed_cost_mean']:.3f} & {row['cost_vs_fixed_pct']:+.3f}"+r'\\')
        lines += [r'\bottomrule\end{tabular}',
          r'\par\vspace{3pt}\begin{minipage}{.98\linewidth}\scriptsize',
          r'Complete-request quantiles are in ms; outcomes are the first queue installed by 5 ms, capture, and executed cost. Each row has 48 flights and 960 on-time requests out of 960 scheduled; P/R denote primary/reverse order.',
          r'\end{minipage}\end{table}']
    lines += [r'\begin{table}[H]\centering\small',
      r'\caption{Hover work counters.}',
      r'\label{tab:followup-work}',r'\begin{tabular}{@{}llrrr@{}}\toprule',
      r'CPU & Deadline/order & Full & PACES & Fixed\\\midrule']
    for host in HOSTS:
        rows=[x for x in d['hover'] if x['host']==host]
        for i in range(0,len(rows),3):
            batch=rows[i:i+3];h=DISPLAY_HOST[host] if i==0 else ''
            cond=f"{batch[0]['deadline_ms']}/"+('P' if batch[0]['order']=='primary' else 'R')
            cells=[' / '.join(str(x[k]) for k in ('candidate_qps','refinement_qps','logged_lower_evaluations')) for x in batch]
            lines.append(f'{h} & {cond} & '+' & '.join(cells)+r'\\')
        lines.append(r'\addlinespace')
    lines += [r'\bottomrule\end{tabular}',
      r'\par\vspace{3pt}\begin{minipage}{.98\linewidth}\scriptsize',
      r'Counts cover 960 requests per method/condition. Entries are candidate QPs / SQP refinement QPs / logged lower-bound evaluations. These are different operations, not interchangeable work units. Lower counts exclude upper validation and unsuccessful checks. Fixed has no outer candidate scan.',
      r'\end{minipage}\end{table}',
      r'\begin{table}[H]\centering\small',
      r'\caption{Scout planning latency and docking outcomes on the 8358.}',
      r'\label{tab:followup-scout}',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{@{}llrrrrrrr@{}}\toprule',
      r'Deadline/order & Method & P95 (ms) & On time & Docks & Settle (s) & Mean cost & $\Delta C$ (\%) & Wheel ticks\\\midrule']
    for i,row in enumerate(d['scout']):
        if i and i%3==0: lines.append(r'\addlinespace')
        cond=f"{row['deadline_ms']}/"+('P' if row['order']=='primary' else 'R') if i%3==0 else ''
        lines.append(f"{cond} & {row['method']} & {row['p95_ms']:.2f} & {row['on_time']}/1920 & {row['success']}/48 & {row['settle_s']:.3f} & {row['executed_cost_mean']:.3f} & {row['cost_vs_fixed_pct']:+.2f} & {row['wheel_acceleration_violation_ticks']}"+r'\\')
    lines += [r'\bottomrule\end{tabular}',
      r'\par\vspace{3pt}\begin{minipage}{.98\linewidth}\scriptsize',
      r'Metrics are complete planning-service P95, return-deadline hits, docking success, capped settling and eight-second executed cost. Wheel-acceleration violation counts describe simulated plant states, not command-box breaches.',
      r'\end{minipage}\end{table}']
    return '\n'.join(lines)+'\n'

def main_rows(d):
    out=[r'\multicolumn{9}{l}{\textit{Hover (P): $\Delta C$ is PACES cost relative to fixed $N=30$}}\\',
      r'CPU & Deadline & \multicolumn{3}{c}{Pooled P95 (ms)} & \multicolumn{3}{c}{First 5-ms hits / 48} & $\Delta C$\\',
      r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
      r' & (ms) & Full & PACES & Fixed & Full & PACES & Fixed & (\%)\\\midrule']
    for host in HOSTS:
        for budget in (50,100):
            rows=[x for x in d['hover'] if x['host']==host and x['order']=='primary' and x['deadline_ms']==budget]
            short={'Gold 6430':'6430','Platinum 8358':'8358','Threadripper PRO 7965WX':'7965WX'}[host]
            cells=[short,str(budget)]+[f"{x['p95_ms']:.2f}" for x in rows]+[str(x['first_5ms']) for x in rows]+[f"{rows[1]['cost_vs_fixed_pct']:+.2f}"]
            out.append(' & '.join(cells)+r'\\')
    out += [r'\midrule',
      r'\multicolumn{9}{l}{\textit{PACES first hits by order/deadline (each /48)}}\\',
      r'\multicolumn{2}{l}{CPU} & P, 50 & P, 100 & R, 50 & R, 100 & \multicolumn{3}{c}{Total /192}\\']
    for host in HOSTS:
        counts=[]
        for order, budget in (('primary',50),('primary',100),('reverse',50),('reverse',100)):
            rows=[x for x in d['hover'] if x['host']==host and x['order']==order
                  and x['deadline_ms']==budget and x['method']=='PACES']
            assert len(rows)==1 and rows[0]['episodes']==48
            counts.append(rows[0]['first_5ms'])
        out.append(r'\multicolumn{2}{l}{'+DISPLAY_HOST[host]+'} & '
                   +' & '.join(str(n) for n in counts)
                   +r' & \multicolumn{3}{c}{'+str(sum(counts))+r'}\\')
    out += [r'\midrule',r'\multicolumn{9}{l}{\textit{Scout: $\Delta t$ is PACES capped settling relative to fixed $N=10$}}\\',
      r'Order & Deadline & \multicolumn{3}{c}{Planning P95 (ms)} & \multicolumn{3}{c}{Docks / 48} & $\Delta t$\\',
      r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
      r' & (ms) & Full & PACES & Fixed & Full & PACES & Fixed & (\%)\\\midrule']
    for order in ('primary','reverse'):
        for budget in (50,100):
            rows=[x for x in d['scout'] if x['order']==order and x['deadline_ms']==budget]
            cells=[order[0].upper(),str(budget)]+[f"{x['p95_ms']:.2f}" for x in rows]+[str(x['success']) for x in rows]+[f"{100*(rows[1]['settle_s']/rows[2]['settle_s']-1):+.2f}"]
            out.append(' & '.join(cells)+r'\\')
    return '\n'.join(out)+'\n'

def main():
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args()
    d=collect()
    outputs={'comparison.json':json.dumps(d,indent=2,sort_keys=True)+'\n',
             'comparison_hover.csv':csv_text(d['hover']),'comparison_scout.csv':csv_text(d['scout']),
             'comparison_tables.tex':tables(d),'comparison_main_rows.tex':main_rows(d)}
    OUT.mkdir(exist_ok=True,parents=True)
    for name,text in outputs.items():
        path=OUT/name
        if a.check:
            assert path.read_text()==text, f'stale {path}'
        else: path.write_text(text)
    print(('Verified' if a.check else 'Wrote')+' 36 hover and 12 Scout rows; seven source hashes; no new timing samples.')
if __name__=='__main__':main()
