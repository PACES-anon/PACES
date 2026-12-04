"""Offline paired binding/floor diagnostics for a verified ARM certificate run."""
from collections import defaultdict
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.agx_arm_cert_20261122 import report


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    accepted_path=args.out/'report.json'
    report.require(accepted_path.is_file(),'Run the accepted formal offline report before binding analysis')
    accepted=json.loads(accepted_path.read_text())
    report.require(accepted.get('status')=='Measured and independently recomputed'
                   and accepted.get('groups')==1152 and accepted.get('returns')==4608,
                   'Missing accepted formal report')
    for name,expected in accepted['sources'].items():
        path=Path(name) if Path(name).is_absolute() else report.ROOT/name
        report.require(path.is_file() and digest(path)==expected,'Accepted report source changed: '+name)
    summary=json.loads((args.source/'summary.json').read_text())
    complete=json.loads((args.source/'completion.json').read_text())
    report.require(summary['verified_within_board'] and summary['protocol_complete'] and not summary['smoke'],
                   'Rejected or smoke acquisition')
    report.require(complete['summary_sha256']==digest(args.source/'summary.json'),'Completion hash mismatch')
    report.require(summary['passes']==8 and summary['fixtures']==144 and summary['returns']==4608,'Wrong acquisition census')
    summary_path=(args.source/'summary.json').resolve()
    source_key=str(summary_path.relative_to(report.ROOT)) if summary_path.is_relative_to(report.ROOT) else str(summary_path)
    report.require(accepted['sources'].get(source_key)==digest(args.source/'summary.json'),
                   'Accepted report belongs to a different acquisition')
    inputs=json.loads((args.source/'inputs.json').read_text())
    rows=[]
    for name in sorted(summary['raw_sha256']):
        report.require(digest(args.source/name)==summary['raw_sha256'][name],'Raw checksum mismatch: '+name)
        if not name.startswith('pairs-'):
            continue
        with gzip.open(args.source/name,'rt') as stream:
            for line in stream:
                group=json.loads(line);sample=inputs[group['fixture']]
                row={'pass':group['pass'],'fixture':group['fixture'],'start_id':sample['start_id'],
                     'cycle':sample['cycle'],'cohort':'first' if sample['previous_controls'] is None else 'history_restored'}
                for arm in ('paces','arm_cert_paces'):
                    plan=group['outputs'][arm]
                    row[arm+'_binding_ns']=plan['certificate_reuse']['binding_ns']
                    row[arm+'_floor_ns']=sum(t['certificate_components_ns']['floor_ns'] for t in plan['search_trace'])
                    report.require(type(row[arm+'_binding_ns']) is int and 0<=row[arm+'_binding_ns']<=row[arm+'_floor_ns'],
                                   'Binding clock missing, invalid, or not nested in floor')
                    row[arm+'_nonbinding_floor_residual_ns']=row[arm+'_floor_ns']-row[arm+'_binding_ns']
                rows.append(row)
    report.require(len(rows)==len({(r['pass'],r['fixture']) for r in rows})==1152,'Incomplete or duplicate binding groups')
    starts=sorted({r['start_id'] for r in rows});report.require(len(starts)==24,'Wrong cluster census')
    selection=np.random.default_rng(20261122).integers(0,24,(2000,24))
    strata={}
    for stratum in ('first','history_restored','cycle_7','cycle_19'):
        chosen=[r for r in rows if (r['cohort']==stratum if not stratum.startswith('cycle_') else r['cycle']==int(stratum[6:]))]
        clocks={}
        for clock in ('binding_ns','floor_ns','nonbinding_floor_residual_ns'):
            groups=defaultdict(list)
            for r in chosen:
                groups[r['start_id']].append((r['arm_cert_paces_'+clock]-r['paces_'+clock])/1000)
            report.require(len({len(v) for v in groups.values()})==1 and set(groups)==set(starts),'Unbalanced binding clusters')
            delta=np.asarray([v for s in starts for v in groups[s]])
            means=np.asarray([np.mean(groups[s]) for s in starts])
            ci=np.quantile(np.mean(means[selection],axis=1),[.025,.975])
            clocks[clock]={'old_mean_us':float(np.mean([r['paces_'+clock]/1000 for r in chosen])),
                          'new_mean_us':float(np.mean([r['arm_cert_paces_'+clock]/1000 for r in chosen])),
                          'mean_paired_delta_us':float(np.mean(delta)),
                          'median_paired_delta_us':float(np.median(delta)),
                          'mean_paired_delta_ci95_us':ci.tolist()}
        strata[stratum]={'pairs':len(chosen),'clocks':clocks}
    result={'scope':'Recorded nested binding timer and floor residual. Binding nests inside floor; never add them. Residual changes do not establish a native floor implementation change.',
            'method':'arm_cert_paces minus original paces; 2000 paired start-cluster draws, 24 start_ids, seed 20261122; all conditions/cycles/passes retained within each sampled start',
            'accepted_report_sha256':digest(accepted_path),
            'summary_sha256':digest(args.source/'summary.json'),'input_sha256':digest(args.source/'inputs.json'),
            'raw_sha256':summary['raw_sha256'],'analysis_source_sha256':digest(__file__),'strata':strata}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'binding_report.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    with (args.out/'binding_pairs.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(strata,indent=2))


if __name__=='__main__':
    main()
