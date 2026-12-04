"""All-original-development refinement comparison; no retained-case tuning."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.fixed_nmpc.run import safe_json
from experiments.horizon_policy.controller import PREVIOUS_CONFIG
from experiments.nonlinear_screen.backend import NativeFlight
from experiments.tail_latency.backend import Refiner


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episodes(path, mode):
    found=[]
    for file in sorted(Path(path).glob("episodes-*.jsonl.gz")):
        for line in gzip.open(file,"rt"):
            row=json.loads(line)
            if row["mode"]==mode and row["phase"]=="primary":
                assert row["cohort"]=="development"
                found.append(row)
    assert len(found)==16 and len({e['start_id'] for e in found})==8
    return found


parser=argparse.ArgumentParser()
parser.add_argument("--development",type=Path,required=True)
parser.add_argument("--out",type=Path,required=True)
parser.add_argument("--generated",type=Path,required=True)
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=False)
cases={"explicit":episodes(args.development/"candidate_13","paces"),
       "fixed":episodes(args.development/"anchors","fixed_refined")}
horizons=sorted({r['T'] for e in cases['explicit'] for r in e['plans']})
native=NativeFlight(args.generated)
solvers={mode:{n:Refiner(n,generated=args.generated/mode,native=native,
                         config=PREVIOUS_CONFIG['refiner'],io_mode=mode)
               for n in horizons} for mode in ('reference','prepared')}
records=[]
keys=('T','status','iterations','qps','converged','iteration_limit','raw_controls',
      'raw_queue','nominal_states','residuals','J','refinement_fallback',
      'failed_exact_memory_reset','refinement_work_complete')
with gzip.open(args.out/'pairs.jsonl.gz','wt',compresslevel=6) as archive:
    for population,cohort in cases.items():
        for order in ('primary','reverse'):
            for e in cohort if order=='primary' else reversed(cohort):
                for family in solvers.values():
                    for solver in family.values():solver.reset()
                for index,p in enumerate(e['plans']):
                    n=p['T'];seed=None
                    if population=='explicit':
                        trace=p['search_trace'][0]
                        seed=np.asarray(next(s['controls'] for s in trace['solved']
                                             if s['N']==trace['selected_horizon']))
                    outputs={}
                    modes=('reference','prepared') if (index+(order=='reverse'))%2==0 else ('prepared','reference')
                    for mode in modes:
                        solver=solvers[mode][n]
                        before=perf_counter_ns()
                        answer=solver.request(np.asarray(p['state']),elapsed_stages=p['elapsed_stages'],
                                              seed_u=seed,reset_memory=population=='explicit')
                        answer['outer_wall_ns']=perf_counter_ns()-before
                        assert 'error' not in answer,(population,e['case_id'],index,mode,answer.get('error'))
                        outputs[mode]=answer
                    mismatches=[]
                    for key in keys:
                        if not np.array_equal(outputs['reference'][key],outputs['prepared'][key]):
                            mismatches.append(key)
                    row={'population':population,'order':order,'case_id':e['case_id'],'cycle':p['cycle'],
                         'mismatches':mismatches,'reference':outputs['reference'],'prepared':outputs['prepared']}
                    archive.write(json.dumps(safe_json(row),separators=(',',':'),allow_nan=False)+'\n')
                    records.append(row)
                print(population,order,e['case_id'],'complete',flush=True)
summary=[]
for population in cases:
    for order in ('primary','reverse'):
        for mode in ('reference','prepared'):
            rows=[r for r in records if r['population']==population and r['order']==order]
            values=[r[mode]['outer_wall_ns']*1e-6 for r in rows]
            result={'population':population,'order':order,'mode':mode,'requests':len(rows),
                    'p50_ms':float(np.percentile(values,50)),'p95_ms':float(np.percentile(values,95)),
                    'mean_ms':float(np.mean(values)),'mismatched_requests':sum(bool(r['mismatches']) for r in rows)}
            for phase in ('initialize','solve','recover'):
                samples=[r[mode]['component_ns'][phase]*1e-6 for r in rows]
                result[phase+'_p50_ms']=float(np.percentile(samples,50))
                result[phase+'_p95_ms']=float(np.percentile(samples,95))
            summary.append(result)
manifest={'scope':'All eight original development starts only; archived observed states; explicit seeds or causal fixed-SQP histories; refinement-only engineering timing, not closed-loop or retained-case evidence',
          'pairs':len(records),'complete_output_mismatch_pairs':sum(bool(r['mismatches']) for r in records),
          'horizons':horizons,'affinity':sorted(os.sched_getaffinity(0)),
          'backend_sha256':digest(Path(__file__).resolve().parents[1]/'backend.py'),
          'script_sha256':digest(__file__),'archive_sha256':digest(args.out/'pairs.jsonl.gz'),
          'source_manifests':{kind:digest(args.development/name/'manifest.json')
                              for kind,name in (('explicit','candidate_13'),('fixed','anchors'))},
          'summary':summary}
(args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2),flush=True)
