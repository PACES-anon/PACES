import json
from pathlib import Path
import numpy as np
from experiments.refinement_latency.backend import Refiner as NativeRefiner
from experiments.algorithm_latency.engineering.nonlinear_costate import Refiner
from experiments.algorithm_latency.controller import PREVIOUS_CONFIG
from experiments.fixed_nmpc import backend as physical

study=Path('/home/aa/.cache/paces-simulation/algorithm-latency-20261113')
sample=json.loads((study/'costate_smoke_fixture.json').read_text())
source=sample['source_plan'];N=source['T']
seed=np.asarray(next(row['controls'] for row in source['search_trace'][0]['solved'] if row['N']==N))
state=physical.relative(np.asarray(source['state']))+physical.GOAL
results={}
for label in ('unseeded','nonlinear'):
    generated=study/'generated'/'costate_native_smoke'/label
    raw=NativeRefiner(N,generated,config=PREVIOUS_CONFIG['refiner'])
    active=raw if label=='unseeded' else Refiner(raw,generated/'costate',strategy='nonlinear')
    kwargs={} if label=='unseeded' else {'compute_costates':True}
    answer=active.request(state,elapsed_stages=source['elapsed_stages'],seed_u=seed,reset_memory=True,**kwargs)
    from experiments.fixed_nmpc.run import safe_json
    (study/('costate_native_smoke_detail_'+label+'.json')).write_text(json.dumps(safe_json(answer),indent=2)+'\n')
    print(label,{k:answer.get(k) for k in ('error','status','converged','iterations','refinement_fallback','residuals')},flush=True)
    results[label]={'status':answer['status'],'iterations':answer['iterations'],'residuals':answer['residuals'],
                    'costate_shape':np.shape(answer.get('initial_refinement_costates'))}
    if label=='nonlinear':assert raw.solver is active.raw_io
print(json.dumps({'scope':'Native compatibility/iteration smoke only; no timing claim','results':results}),flush=True)
(study/'costate_native_smoke_detail.json').write_text(json.dumps(results,indent=2)+'\n')
