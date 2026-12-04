"""Engineering-only shared first-face witness with the original fallback policy.

Free witnesses, candidate solvers, tolerances and rejection guards are frozen.
Only compatible initial face patterns share a forward propagation. Every failed
or changing face falls back to the original complete per-target face loop.
"""
import hashlib
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.first_tick.native_bounds import NativeBounds as PreviousBounds
from experiments.nonlinear_screen import bounds
from .kernel import SharedFaceKernel


class NativeBounds(PreviousBounds):
    def __init__(self,generated,**kwargs):
        super().__init__(generated,**kwargs)
        self.shared_face=SharedFaceKernel(generated,max_horizon=self.capacity[0],
            max_states=self.capacity[1],max_controls=self.capacity[2],max_targets=self.capacity[0])
        self.metadata=self.metadata|{'shared_face':self.shared_face.metadata,
            'implementation':'engineering shared first-face prefix; original second-pass and failure fallback',
            'python_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'bound_equality':'roundoff may differ; original-box dual and exclusion guards are unchanged'}

    def evaluate(self,model,horizons,seed_controls=None,*,face_passes=None,incumbent=None):
        started=perf_counter_ns()
        passes=self.face_passes if face_passes is None else face_passes
        if not isinstance(passes,int) or passes<0:raise ValueError('face_passes must be a nonnegative integer')
        targets=list(horizons)
        # Preserve original type/shape/finite/seed/incumbent validation and free
        # witness caching. Its entire work remains inside this complete timer.
        result=super().evaluate(model,targets,seed_controls,face_passes=0,incumbent=incumbent)
        if passes==0:
            result['wall_ns']=perf_counter_ns()-started
            return result
        seed=(np.empty((0,len(model.r)),dtype=np.float64) if seed_controls is None else
              np.ascontiguousarray(seed_controls,dtype=np.float64))
        cutoff=np.inf
        if incumbent is not None and self.stop_on_exclusion:
            cutoff=float(incumbent)+1e-7*max(1.,abs(float(incumbent)))
        shared=None;error=None;trial_ns=0;fallback_diagnostics=None
        eligible=(len(targets)<=self.capacity[0] and
                  all(int(h) in self._free_cache for h in targets) and not np.any(result['status'] & 1))
        if eligible:
            trial_began=perf_counter_ns()
            try:
                shared=self.shared_face.evaluate(model,targets,seed,self._free_cache,passes,self.face_tolerance,cutoff)
            except (ArithmeticError,RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                error=f'{type(exc).__name__}: {exc}'
            finally:
                trial_ns=perf_counter_ns()-trial_began
        if shared is None:
            fallback_indices=list(range(len(targets)))
            shared_status=np.full(len(targets),5,dtype=np.int32)
        else:
            shared_status=shared['shared_status']
            result['face_dual']=bounds.guarded(shared['raw_face_dual'])
            result['active_faces']=shared['active_faces'].copy()
            fallback_indices=[i for i,code in enumerate(shared_status) if code>=2]
        if fallback_indices:
            fallback=super().evaluate(model,[targets[i] for i in fallback_indices],seed_controls,
                                      face_passes=passes,incumbent=incumbent)
            fallback_diagnostics={key:fallback[key] for key in ('status','forward_attempts','forward_error',
                'forward_status','forward_ns','forward_counters','riccati_solves_by_horizon','riccati_stages_by_horizon','wall_ns')}
            # Keep exact original fallback result, including its raw status and
            # full work. A discarded shared trial never becomes a hidden solve.
            for local,index in enumerate(fallback_indices):
                for key in ('free_lower','box_dual','face_dual','active_faces'):
                    result[key][index]=fallback[key][local]
                result['status'][index] |= fallback['status'][local]
                result['riccati_solves_by_horizon'][index] += fallback['riccati_solves_by_horizon'][local]
                result['riccati_stages_by_horizon'][index] += fallback['riccati_stages_by_horizon'][local]
            # Normally free witnesses are already cached. Failure-path retries
            # retain any additional native forward attempts and their counters.
            result['forward_attempts']+=fallback['forward_attempts']
            result['forward_ns']+=fallback['forward_ns']
            for key,value in fallback['forward_counters'].items():
                result['forward_counters'][key]=result['forward_counters'].get(key,0)+value
        result['values']=np.maximum.reduce([result['free_lower'],result['box_dual'],result['face_dual']])
        result['max_bound']=result['values']
        result['riccati_solves']=int(np.sum(result['riccati_solves_by_horizon']))
        result['riccati_stages']=int(np.sum(result['riccati_stages_by_horizon']))
        result.update(face_passes=passes,shared_face_status=shared_status,
            shared_face_counters={} if shared is None else shared['counters'],
            shared_face_ns=trial_ns,shared_face_error=error,shared_face_attempts=int(eligible),
            shared_face_work_known=shared is not None or not eligible,shared_face_fallback_diagnostics=fallback_diagnostics,
            shared_face_fallback_targets=[int(targets[i]) for i in fallback_indices],
            shared_face_applied_targets=[int(targets[i]) for i,code in enumerate(shared_status) if code==1],
            wall_ns=perf_counter_ns()-started)
        return result
