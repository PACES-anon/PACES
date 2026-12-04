"""Offline paired binding/floor diagnostics for a verified proposal-only run."""
from collections import defaultdict
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    summary=json.loads((args.source/'summary.json').read_text())
    complete=json.loads((args.source/'completion.json').read_text())
    assert summary['verified_within_board'] and summary['protocol_complete'] and not summary['smoke']
    assert complete['summary_sha256']==digest(args.source/'summary.json')
    assert summary['passes']==8 and summary['fixtures']==144 and summary['returns']==4608
    inputs=json.loads((args.source/'inputs.json').read_text())
    rows=[]
    for name in sorted(summary['raw_sha256']):
        assert digest(args.source/name)==summary['raw_sha256'][name],name
        if not name.startswith('pairs-'):
            continue
        with gzip.open(args.source/name,'rt') as stream:
            for line in stream:
                group=json.loads(line);sample=inputs[group['fixture']]
                row={'pass':group['pass'],'fixture':group['fixture'],'start_id':sample['start_id'],
                     'cycle':sample['cycle'],'cohort':'first' if sample['previous_controls'] is None else 'history_restored'}
                for arm in ('paces','optimized'):
                    plan=group['outputs'][arm]
                    row[arm+'_binding_ns']=plan['certificate_reuse']['binding_ns']
                    row[arm+'_floor_ns']=sum(t['certificate_components_ns']['floor_ns'] for t in plan['search_trace'])
                    row[arm+'_nonbinding_floor_residual_ns']=row[arm+'_floor_ns']-row[arm+'_binding_ns']
                rows.append(row)
    assert len(rows)==1152
    starts=sorted({r['start_id'] for r in rows});assert len(starts)==24
    selection=np.random.default_rng(20261122).integers(0,24,(2000,24))
    strata={}
    for stratum in ('first','history_restored','cycle_7','cycle_19'):
        chosen=[r for r in rows if (r['cohort']==stratum if not stratum.startswith('cycle_') else r['cycle']==int(stratum[6:]))]
        clocks={}
        for clock in ('binding_ns','floor_ns','nonbinding_floor_residual_ns'):
            groups=defaultdict(list)
            for r in chosen:
                groups[r['start_id']].append((r['optimized_'+clock]-r['paces_'+clock])/1000)
            assert len({len(v) for v in groups.values()})==1 and set(groups)==set(starts)
            delta=np.asarray([v for s in starts for v in groups[s]])
            means=np.asarray([np.mean(groups[s]) for s in starts])
            ci=np.quantile(np.mean(means[selection],axis=1),[.025,.975])
            clocks[clock]={'old_mean_us':float(np.mean([r['paces_'+clock]/1000 for r in chosen])),
                          'new_mean_us':float(np.mean([r['optimized_'+clock]/1000 for r in chosen])),
                          'mean_paired_delta_us':float(np.mean(delta)),
                          'median_paired_delta_us':float(np.median(delta)),
                          'mean_paired_delta_ci95_us':ci.tolist()}
        strata[stratum]={'pairs':len(chosen),'clocks':clocks}
    result={'scope':'Recorded nested binding timer and floor residual. Binding nests inside floor; never add them. Residual changes do not establish a native floor implementation change.',
            'method':'optimized minus original paces; 2000 paired start-cluster draws, 24 start_ids, seed 20261122; all conditions/cycles/passes retained within each sampled start',
            'summary_sha256':digest(args.source/'summary.json'),'input_sha256':digest(args.source/'inputs.json'),
            'raw_sha256':summary['raw_sha256'],'analysis_source_sha256':digest(__file__),'strata':strata}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'binding_report.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    with (args.out/'binding_pairs.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(strata,indent=2))


if __name__=='__main__':
    main()
