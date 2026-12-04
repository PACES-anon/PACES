import json,sys,numpy as np
from pathlib import Path
from time import perf_counter_ns
from experiments.nonlinear_screen.backend import NativeFlight
from refine_backend import Refiner
rows=json.loads(Path(sys.argv[1]).read_text()); root=Path(sys.argv[2])
native=NativeFlight(root/'generated')
solvers={n:Refiner(n,generated=root/'exact_generated',native=native,config={"hessian":"EXACT","regularization":"NO_REGULARIZE","condensing_horizon":10}) for n in sorted({r['N'] for r in rows})}
results=[]
for r in rows:
 n=r['N']; state=np.array(r['state']); seed=np.array(r['seed']); nominal=np.array(r['nominal']); trial=[]
 for alpha in (1.,.5,.25,.125,0.):
  u=nominal+alpha*(seed-nominal)
  began=perf_counter_ns(); x=native.rollout(state,u); J=native.cost(x,u); pre=perf_counter_ns()-began
  solver=solvers[n]; solver.reset()
  answer=solver.request(state,elapsed_stages=0,seed_u=u,reset_memory=True)
  out={k:answer.get(k) for k in ('status','iterations','residuals','solver_time_s','wall_ns','converged','error')}
  out.update(alpha=alpha,seed_J=J,seed_rollout_ns=pre,final_J=None if 'error' in answer else native.cost(native.rollout(state,np.array(answer['raw_controls'])),np.array(answer['raw_controls'])),old_control_max_abs_delta=None if 'error' in answer else float(np.max(np.abs(np.array(answer['raw_controls'])-r['old_controls']))))
  trial.append(out)
 results.append(dict(start_id=r['start_id'],N=n,old_J=r['old_J'],old_iterations=r['old_iterations'],trials=trial)); print(json.dumps(results[-1]),flush=True)
(root/'seed_results_exact.json').write_text(json.dumps(results,indent=2))
