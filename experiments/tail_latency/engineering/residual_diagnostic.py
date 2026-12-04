"""Compare cached and recomputed final SQP residuals on original development only."""
import argparse,gzip,hashlib,json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from experiments.horizon_policy.controller import PREVIOUS_CONFIG
from experiments.tail_latency.backend import Refiner

p=argparse.ArgumentParser();p.add_argument('--development',type=Path,required=True)
p.add_argument('--generated',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();samples=[];context={}
def instrument(solver,label):
    original=solver.get_residuals
    def checked(recompute=False):
        began=perf_counter_ns();cached=original(False);before=perf_counter_ns()
        actual=original(recompute);after=perf_counter_ns()
        samples.append(context|{'backend':label,'status':solver.status,'cached':cached.tolist(),
                                'recomputed':actual.tolist(),'identical':bool(np.array_equal(cached,actual)),
                                'max_difference':float(np.max(np.abs(cached-actual))),
                                'read_ns':before-began,'recomputed_ns':after-before})
        return actual
    solver.get_residuals=checked
families={n:Refiner(n,generated=a.generated,config=PREVIOUS_CONFIG['refiner'],io_mode='reference')
          for n in (30,35,40,45)}
for n,f in families.items():
    instrument(f.solver,'EXACT')
    instrument(f.fallback.solver,'GAUSS_NEWTON')
for population,directory,mode in (('explicit','candidate_13','paces'),('fixed','anchors','fixed_refined')):
    episodes=[]
    for file in sorted((a.development/directory).glob('episodes-*.jsonl.gz')):
        for line in gzip.open(file,'rt'):
            e=json.loads(line)
            if e['phase']=='primary' and e['mode']==mode:
                assert e['cohort']=='development';episodes.append(e)
    assert len(episodes)==16
    for e in episodes:
        for f in families.values():f.reset()
        for r in e['plans']:
            context={'population':population,'case_id':e['case_id'],'cycle':r['cycle'],'N':r['T']}
            seed=None
            if population=='explicit':
                t=r['search_trace'][0];seed=np.array(next(s['controls'] for s in t['solved'] if s['N']==r['T']))
            answer=families[r['T']].request(r['state'],elapsed_stages=r['elapsed_stages'],
                                            seed_u=seed,reset_memory=population=='explicit')
            assert 'error' not in answer
summary={}
for status in sorted({x['status'] for x in samples}):
    rows=[x for x in samples if x['status']==status]
    summary[status]={'attempts':len(rows),'all_identical':all(x['identical'] for x in rows),
                     'maximum_difference':max(x['max_difference'] for x in rows),
                     'cached_read_median_us':float(np.median([x['read_ns'] for x in rows]))/1e3,
                     'recomputed_read_median_us':float(np.median([x['recomputed_ns'] for x in rows]))/1e3}
a.out.parent.mkdir(parents=True,exist_ok=True)
a.out.write_text(json.dumps({'scope':'Original eight development starts only; both fixed and explicit-seed requests; original recompute retained','summary':summary,'records':samples,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
print(json.dumps(summary,indent=2))
