"""Original-development local-QP objective curves; no validation inputs."""
import argparse, gzip, hashlib, json, os
from pathlib import Path
import numpy as np
from experiments.refinement_frontier import run
from experiments.nonlinear_screen.backend import NativeFlight, QpPool
from experiments.nonlinear_screen.controller import model_for, extend_controls
from experiments.fixed_nmpc.backend import relative, GOAL

p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--generated',type=Path,required=True);args=p.parse_args()
manifest=json.loads((args.data/'manifest.json').read_text())
assert manifest['kind']=='development'
ns=tuple(range(30,61,5)); native=NativeFlight(args.generated); pool=QpPool(ns,args.generated,native=native)
rhos=(.05,.1,.2,.5,1.,2.,5.)
rows=[]
for episode in run.load_episodes(args.data):
 if episode['phase']!='primary' or episode['mode']!='paces':continue
 assert episode['cohort']=='development'
 for request in episode['plans']:
  nominal=extend_controls(None if request['previous_controls'] is None else np.array(request['previous_controls']),60,request['elapsed_stages'])
  np.testing.assert_array_equal(nominal,request['search_trace'][0]['nominal_controls'])
  x=relative(np.array(request['state']))+GOAL
  model,_=model_for(native,x,nominal)
  solved={n:pool.solve(model,n) for n in ns}; assert all('error' not in a for a in solved.values())
  costs={n:a['J'] for n,a in solved.items()}
  selected=min(ns,key=lambda n:(costs[n],n)); assert selected==request['search_trace'][0]['selected_horizon']
  picks={str(r):min(ns,key=lambda n:(costs[n]+(r-.05)*n,n)) for r in rhos}
  # Every crossing in rho>=.05; only exact lower envelope crossings are relevant.
  crossings=sorted({.05+(costs[a]-costs[b])/(b-a) for a in ns for b in ns if b>a and .05+(costs[a]-costs[b])/(b-a) >= .05})
  envelope=[]
  for r in crossings:
   left=min(ns,key=lambda n:(costs[n]+(max(.05,r-1e-8)-.05)*n,n))
   right=min(ns,key=lambda n:(costs[n]+(r+1e-8-.05)*n,n))
   if left!=right:envelope.append({'rho':r,'before':left,'after':right})
  rows.append({'case_id':episode['case_id'],'start_id':episode['start_id'],'condition':episode['condition'],'cycle':request['cycle'],'base_J':costs,'picked_horizon':picks,'envelope':envelope,
               'first_motors':{n:(a['controls'][0]).tolist() for n,a in solved.items()},'selected_original':selected})
 print('episodes',episode['case_id'],len(rows),flush=True)
summary={}
for r in rhos:
 picks=[a['picked_horizon'][str(r)] for a in rows]
 summary[str(r)]={'horizons':{str(n):picks.count(n) for n in ns},'mean_horizon':float(np.mean(picks)),
  'original_changed':sum(a['picked_horizon'][str(r)]!=a['selected_original'] for a in rows),
  'original_objective_regret_sum':sum(a['base_J'][a['picked_horizon'][str(r)]]-a['base_J'][a['selected_original']] for a in rows)}
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps({'scope':'original eight development starts only; same archived feedback inputs, not a reclosed-loop campaign','source_manifest_sha256':run.digest(args.data/'manifest.json'),'source_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'affinity':sorted(os.sched_getaffinity(0)),'rhos':rhos,'summary':summary,'records':rows},indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
