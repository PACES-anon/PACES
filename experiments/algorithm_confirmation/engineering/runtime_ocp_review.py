"""Independent review of the immutable runtime-lifetime preflight archive.

The original combined gate incorrectly requires equal QP work between Full and
PACES. Keep that failed summary intact; use the established complete numerical
comparison for cross-search identity. Within-owner comparisons still require
identical work. No performance or candidate-admission gate is added or relaxed.
"""
import argparse
import gzip
import json
from pathlib import Path
from experiments.algorithm_confirmation import selection
from experiments.algorithm_latency.engineering.costate_mechanism import complete_comparison
from .runtime_ocp_probe import identity


def review(data,out):
    data=Path(data);out=Path(out)
    if out.exists():raise FileExistsError(out)
    before=selection.census(data);registration=selection.read(data/'registration.json')
    rows={mode:[json.loads(s) for s in gzip.open(data/(mode+'.jsonl.gz'),'rt')] for mode in registration['modes']}
    results={}
    for mode,values in rows.items():
        original=selection.read(data/(mode+'.json'))
        if selection.digest(data/(mode+'.jsonl.gz'))!=original['raw_sha256']:raise ValueError('Raw archive changed')
        checks=[identity(r['before'],r['after']) for r in values]
        if len(values)!=144 or any(c!=r['comparison'] for c,r in zip(checks,values,strict=True)):raise ValueError('Within-owner reconstruction differs')
        results[mode]={'pairs':len(values),'bitwise_pairs':sum(c['bitwise'] for c in checks),
            'options_unchanged':original['options_unchanged'],'gc_policy_unchanged':original['gc_policy_unchanged'],
            'native_fallbacks_exercised':original['fallback_pairs'],
            'tracked_controller_before':original['before_heap']['controller']['tracked_nodes'],
            'tracked_controller_after':original['after_heap']['controller']['tracked_nodes']}
    cross=[]
    for left,right in zip(rows['full'],rows['paces'],strict=True):
        if left['input']!=right['input']:raise ValueError('Cross-search inputs differ')
        cross.append(complete_comparison(left['after'],right['after'],full_reference=True))
    result={'scope':'Independent numerical/ownership review, not latency or candidate admission',
        'raw_files_unchanged':before==selection.census(data),'arms':results,
        'current_full_paces_pairs':len(cross),'current_full_paces_bitwise':sum(c['bitwise'] for c in cross),
        'original_summary_preserved':True,'original_gate_issue':'Cross-search work equality is inapplicable: Full solves all candidates; PACES skips certified candidates. Within-owner work equality remains required.',
        'source_files':{str(Path(p).relative_to(selection.ROOT)):selection.digest(p) for p in (__file__,__import__('inspect').getsourcefile(complete_comparison))},
        'registration_sha256':selection.digest(data/'registration.json'),
        'performance_tested':False,'native_gn_path_tested':False,'candidate_admitted':False,
        'cross_search_checks':cross}
    result['numerical_identity_passed']=bool(result['raw_files_unchanged'] and all(v['bitwise_pairs']==144 and v['options_unchanged'] and v['gc_policy_unchanged'] for v in results.values()) and result['current_full_paces_bitwise']==144)
    selection.write(out,result)
    if not result['numerical_identity_passed']:raise ValueError('Independent numerical identity failed')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','out'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();r=review(a.data,a.out)
    print(json.dumps({k:v for k,v in r.items() if k not in ('cross_search_checks','source_files')},indent=2))


if __name__=='__main__':main()
