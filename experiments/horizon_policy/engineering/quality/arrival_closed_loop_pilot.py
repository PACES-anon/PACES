"""Explicit price development pilot, no holdout and no frozen-source edit."""
import argparse, gzip, hashlib, json, os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from experiments.refinement_frontier import controller, run, design
from experiments.nonlinear_screen import controller as proposal

CONFIG=proposal.DEFAULT|{'refiner':{'hessian':'EXACT','regularization':'NO_REGULARIZE','condensing_horizon':5}}
class PricedController(controller.Controller):
 def __init__(self,rho,generated):
  super().__init__('paces',CONFIG,generated);self.rho=rho
 def request(self,state,elapsed_stages=4):
  old=proposal.model_for
  def priced(*args,**kwargs):
   model,states=old(*args,**kwargs); return replace(model,price=self.rho),states
  # The historical module is patched only inside this one-process engineering
  # call. No source file changes; formal implementation must expose price.
  with patch.object(proposal,'model_for',priced):
   result=super().request(state,elapsed_stages=elapsed_stages)
  result['arrival_price']=self.rho
  return result

p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--generated',type=Path,required=True);p.add_argument('--hop',type=Path,required=True);args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=False)
inputs=json.loads((run.HERE/'inputs.json').read_text()); cases=design.cases(inputs,'development'); assert len(cases)==16
f=run.physical.plant(args.hop)
methods=[('fixed',None)]+[(f'price_{rho:g}',rho) for rho in (.05,.1,.2,.5,1.)]
active={name:(controller.make_controller('fixed_refined',CONFIG,args.generated/name) if rho is None else PricedController(rho,args.generated/name)) for name,rho in methods}
archives=[]; summaries={}
for name,rho in methods:
 solver=active[name];file=args.out/(name+'.jsonl.gz'); all_episodes=[]
 with gzip.open(file,'wt',compresslevel=6) as fp:
  for case in cases:
   solver.reset()
   def request(x,elapsed):return run.timed_request(solver,x,elapsed)
   episode=run.prior.simulate(f,request,np.array(case['x0']),case['condition'],0,immediate=True)
   episode.update(case,method=name,arrival_price=rho,config=CONFIG,scope='engineering development only; immediate delivery; fixed single method order')
   fp.write(json.dumps(episode,separators=(',',':'),allow_nan=False)+'\n')
   all_episodes.append(episode)
   print(name,case['case_id'],episode['success'],episode['observed_cost'],flush=True)
 horizons=[r.get('T') for e in all_episodes for r in e['plans']]
 summaries[name]={'episodes':len(all_episodes),'success':sum(e['success'] for e in all_episodes),'complete':sum(e['completed'] for e in all_episodes),'cost_sum':sum(e['observed_cost'] for e in all_episodes),'raw_violation_requests':sum(p.get('raw_box_violation',0)>0 for e in all_episodes for p in e['plans']),'invalid':sum('error' in p for e in all_episodes for p in e['plans']),'horizon_counts':{str(n):horizons.count(n) for n in range(30,61,5)},'cases':[{'case_id':e['case_id'],'cost':e['observed_cost'],'success':e['success']} for e in all_episodes]}
 archives.append({'file':file.name,'sha256':run.digest(file),'episodes':len(all_episodes)})
 print(json.dumps({name:summaries[name]},indent=2),flush=True)
manifest={'scope':'all eight original development starts only; explicit arrival objective price; same old physical cost, constraints, solver tol; not formal timing evidence','archives':archives,'summary':summaries,'config':CONFIG,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'affinity':sorted(os.sched_getaffinity(0)),'input_sha256':run.digest(run.HERE/'inputs.json')}
(args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
