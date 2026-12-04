"""Attribute previous optimized P95 using its actual order-statistic observations."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def components(row):
    value = lambda key: int(row[key] or 0)
    forecast, backend = value('prediction_ns'), value('backend_wall_ns')
    search, cert, qp = (value(key) for key in ('policy_search_ns','certificate_ns','native_qp_ns'))
    build = value('policy_initialize_ns') + value('policy_linearize_ns')
    refine = value('policy_refine_ns') or backend
    result = dict(forecast=forecast, outer_queue=value('wall_ns')-forecast-backend,
                  build_model=build, certification=cert, candidate_qp=qp,
                  search_other=search-cert-qp, refinement=refine,
                  policy_other=backend-build-search-refine)
    if min(result.values()) < 0 or sum(result.values()) != value('wall_ns'):
        raise ValueError('Nonadditive request')
    return result


def summarize(rows):
    rows = sorted(rows,key=lambda r:(int(r['wall_ns']),r['case_id'],int(r['cycle'])))
    lo,frac = divmod(95*(len(rows)-1),100)
    pair=rows[lo:lo+2]
    weights=[(100-frac)/100,frac/100]
    weighted=lambda values:sum(w*v for w,v in zip(weights,values,strict=True))
    parts=[components(r) for r in pair]
    window=rows[(94*len(rows)+99)//100-1:(96*len(rows)+99)//100]
    return dict(n=len(rows),p95_ns=weighted([int(r['wall_ns']) for r in pair]),
                rank_1_based=[lo+1,lo+2],weights=weights,
                requests=[dict(case=r['case_id'],cycle=int(r['cycle']),T=int(r['T']),
                    wall_ns=int(r['wall_ns']),parts_ns=components(r),
                    certificate_components_ns={k:int(r[k]or 0) for k in
                     ('floor_ns','witness_generation_ns','dual_validation_ns','face_generation_ns',
                      'upper_validation_ns','screening_ns','scheduling_ns')}) for r in pair],
                parts_at_p95_ns={k:weighted([r[k] for r in parts]) for k in parts[0]},
                p94_to_p96=dict(n=len(window),cycles=dict(Counter(r['cycle'] for r in window)),
                    mean_components_ns={k:sum(components(r)[k] for r in window)/len(window) for k in parts[0]}))


def analyze(data):
    audit=json.loads((data/'verification.json').read_text())
    if not audit['verified'] or audit['episodes']!=768 or audit['errored'] or audit['requests_csv_sha256']!=digest(data/'requests.csv'):
        raise ValueError('Requires previous complete audit')
    with (data/'requests.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    results={}
    for phase in ('primary','reverse'):
        for budget in (50,100):
            arms={m:summarize([r for r in rows if r['phase']==phase and int(r['budget_ms'])==budget and r['mode']==m])
                  for m in ('optimized','fixed_refined')}
            delta={k:arms['optimized']['parts_at_p95_ns'][k]-v
                   for k,v in arms['fixed_refined']['parts_at_p95_ns'].items()}
            results[f'{phase}-{budget}ms']=dict(arms=arms,difference_ns=delta,
                total_p95_gap_ns=arms['optimized']['p95_ns']-arms['fixed_refined']['p95_ns'])
    return dict(source_sha256=digest(Path(__file__)),request_csv_sha256=digest(data/'requests.csv'),
                verification_sha256=digest(data/'verification.json'),
                definitions=['P95 is linear interpolation of the two reported wall-time ranks.',
                    'Component comparisons use each arm\'s own ranked requests, which can be different inputs.',
                    'Certification components nest inside certification. Refinement includes fixed backend work.'],
                groups=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(analyze(args.data),indent=2,allow_nan=False)+'\n')
