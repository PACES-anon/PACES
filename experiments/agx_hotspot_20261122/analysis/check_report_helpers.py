"""Exercise offline report checks on old logs; never produce formal new results."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

from experiments.agx_hotspot_20261122 import report
from experiments.agx_hotspot_20261122.analysis import analyze_original as attr


def main():
    source=report.ROOT/'experiments/onboard_three_arm/agx_orin64gb/results'
    inputs=json.loads((source/'inputs.json').read_text())
    rows=[];extracted=[];first=None
    for path in sorted(source.glob('pairs-*.jsonl.gz')):
        with gzip.open(path,'rt') as stream:
            for line in stream:
                group=json.loads(line)
                # Explicit synthetic alias, used only to test a zero contrast.
                group['outputs']['optimized']=group['outputs']['paces']
                if first is None:
                    first=group
                i=group['fixture'];sample=inputs[i]
                cohort='first' if sample['previous_controls'] is None else 'later_history_restored'
                for arm,plan in group['outputs'].items():
                    rows.append({'pass':group['pass'],'fixture':i,'start_id':sample['start_id'],'cycle':sample['cycle'],
                        'arm':arm,'cohort':cohort,'wall_ms':plan['wall_ns']/1e6,'gc_ms':0.,'valid':True})
                    detail=attr.extract(group,arm,sample);detail['cohort']=cohort;extracted.append(detail)
    assert all(report.identity(first['outputs']['paces'],first['outputs']['optimized']).values())
    bad=deepcopy(first['outputs']['optimized']);bad['queue'][17][2]+=1e-5
    assert not report.identity(first['outputs']['paces'],bad)['queue']
    bad=deepcopy(first['outputs']['optimized']);bad['queue']=bad['queue'][:-1]
    assert not report.identity(first['outputs']['paces'],bad)['queue']
    assert len(report.component_report(extracted))==4
    clocks=report.paired_clock_differences(extracted,inputs)
    for stratum in clocks['strata'].values():
        for field in stratum.values():
            for clock in field.values():
                if 'paired_delta_ms' in clock:
                    assert clock['paired_delta_ms']['mean']==0
                    assert clock['mean_paired_delta_ci95_ms']==[0.,0.]
    for contrast in report.bootstrap_contrasts(rows,draws=50):
        if contrast['reference']=='paces' and contrast['method']=='optimized':
            assert contrast['delta_P95_ms']==contrast['delta_P95_ms_ci95_low']==contrast['delta_P95_ms_ci95_high']==0
    for row in rows:
        if row['arm']=='optimized':
            row['wall_ms']+=.25
    for contrast in report.bootstrap_contrasts(rows,draws=50):
        if contrast['reference']=='paces' and contrast['method']=='optimized':
            assert all(abs(contrast[k]-.25)<1e-12 for k in
                       ['delta_P95_ms','delta_P95_ms_ci95_low','delta_P95_ms_ci95_high'])
    try:
        report.analyze(source)
    except ValueError:
        pass
    else:
        raise AssertionError('Old three-arm data incorrectly accepted as the new formal run')
    record={'purpose':'Offline report helper validation using historical data and an explicitly synthetic optimized alias; not a new acquisition',
        'complete_queue_mutation_detected':True,'unequal_length_detected':True,'all_P95_component_sums_reconstruct':True,
        'identical_arm_cluster_interval_zero':True,'constant_025_ms_shift_interval_exact':True,
        'identical_arm_paired_subclock_mean_intervals_zero':True,
        'old_three_arm_report_rejected':True,'bootstrap_test_draws':50,
        'report_source_sha256':report.digest(report.__file__),'check_source_sha256':report.digest(__file__)}
    Path(__file__).with_name('report-helper-check.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
