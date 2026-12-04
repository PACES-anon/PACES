"""Aggregate logged results; no sampling or parameter selection."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np

HERE = Path(__file__).resolve().parent

def load(data, name):
    with (data / (name+".csv")).open() as f:
        return list(csv.DictReader(f))

def quantiles(x):
    return [round(float(v), 5) for v in np.quantile(x, [.25,.5,.75])]

def metrics(rows, key):
    k = np.array([int(r["K_"+key]) for r in rows])
    n = np.array([int(r["cap"]) for r in rows])
    return dict(cells=len(rows), early=int(sum(k<n)), K_q25_q50_q75=quantiles(k),
                pct_skipped_q25_q50_q75=quantiles(100*(1-k/n)),
                pct_pooled_stages_saved=round(float(100*(1-sum(k)/sum(n))),5))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    data = parser.parse_args().data
    rows = load(data, "design")
    out = {}
    out['prefix'] = metrics(rows, "prefix")
    out['time_only'] = metrics(rows, "time")
    out['by_price']={w:{mode:metrics([r for r in rows if float(r['w'])==w],mode) for mode in ('time','prefix')}
                     for w in (0.,.001,.03,.3)}
    out['by_size']={n:metrics([r for r in rows if int(r['n'])==n],'prefix') for n in (4,12,24)}
    out['by_cap']={n:metrics([r for r in rows if int(r['cap'])==n],'prefix') for n in (40,100,250,500)}
    out['by_family_price']={f:{w:metrics([r for r in rows if float(r['w'])==w and r['family']==f],'prefix')
                              for w in (0.,.001,.03,.3)} for f in ('weak_unstable','damped')}
    out['matches']={mode:sum(r['T_'+mode]==r['T_full'] for r in rows) for mode in ['time','prefix']}
    out['largest_J_diff']={mode:max(abs(float(r['J_'+mode])-float(r['J_full'])) for r in rows) for mode in ['prefix','time']}
    out['near_ties']={w:sum(float(r['w'])==w and int(r['near_optimal_horizons'])>1 for r in rows) for w in (0.,.001,.03,.3)}
    out['extra_prefix_help']=sum(int(r['K_prefix'])<int(r['K_time']) for r in rows)
    out['deadline_bound_violations']=sum(float(r['deadline_regret'])>float(r['deadline_gap'])+1e-9 for r in rows)
    out['oracle_cells']=len(o:=load(data, 'oracle'))
    out['oracle_exact_T_matches']=sum(r['T_oracle']==r['T_prefix'] for r in o)
    out['max_abs_oracle_curve_err']=max(float(r['max_abs_curve_error']) for r in o)
    out['max_abs_oracle_min_err']=max(float(r['Jmin_abs_error']) for r in o)
    timings=load(data, 'timings')
    out['timed'] = dict(runs=len(timings), traceKmatches=sum(r['trace_K_match']=='True' for r in timings),
                        traceTmatches=sum(r['trace_T_match']=='True' for r in timings),
                        max_abs_J_diff=max(float(r['trace_abs_J_diff']) for r in timings))
    groups={}
    for r in timings:
        k=(int(r['n']),r['family'],int(r['seed']),int(r['cap']),float(r['w']))
        groups.setdefault(k,{}).setdefault(r['method'],[]).append(float(r['seconds']))
    stats=[]
    for (n,f,seed,cap,w),g in groups.items():
        full=statistics.median(g['off']); pr=statistics.median(g['prefix']); ti=statistics.median(g['time'])
        stats.append(dict(n=n,family=f,seed=seed,cap=cap,w=w,off_s=full,time_s=ti,prefix_s=pr,
                          off_to_prefix=full/pr,off_to_time=full/ti))
    with (data/'paired_timing_medians.csv').open('w',newline='') as file:
        wr=csv.DictWriter(file,list(stats[0]));wr.writeheader();wr.writerows(stats)
    for price in (0.,.03):
        for cap in (40,500):
            rs=[r['off_to_prefix'] for r in stats if r['w']==price and r['cap']==cap]
            out['timed'][f'w={price},N={cap}']=dict(cells=len(rs),q25_median_q75=quantiles(rs),min=min(rs),max=max(rs),slower=sum(x<1 for x in rs))
    (data/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('by_size','by_cap','by_family_price')},indent=2))

if __name__=='__main__':
    main()
