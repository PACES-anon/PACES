"""Capture immutable lower inputs while executing only accepted CPU PACES.

Captured planner clocks are diagnostic: retaining model owners and copying a
witness can affect optional-certificate budget scheduling. GPU work is never
performed in the planner search. All captured planner outputs must be checked
before the later standalone lower-call benchmark is accepted.
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from experiments.agx_arm_cert_20261122 import kernels as accepted
from experiments.strict_latency.interval_bounds import FIELDS


def main():
    destination=Path(os.environ['PACES_CUDA_CAPTURE'])
    if destination.exists(): raise FileExistsError(destination)
    from experiments.onboard_hover_replay import worker as onboard
    onboard.install()
    from experiments.gc_lifetime_confirmation import factory,run
    original=factory.prior.make_controller
    records=[]; requests=[]

    def attach(mode,config,generated):
        if mode!='paces': raise ValueError('Capture only the accepted PACES path')
        controller=accepted.install(original(mode,config,generated),generated,'arm_cert')
        lower=controller.verifier.lower
        request=controller.request
        current={'fixture':None}
        def capture(model,witness,horizon=None):
            h=len(witness) if horizon is None else horizon
            records.append(dict(fixture=current['fixture'],model=model,
                                witness=np.array(witness,copy=True,order='C'),h=int(h)))
            result=lower(model,witness,horizon)
            records[-1]['expected']={'lower':result.lower,'upper':result.upper,
                                    'usable':result.usable,'reason':result.reason}
            return result
        def wrapped_request(*args,**kwargs):
            fixture=len(requests); current['fixture']=fixture
            first=len(records)
            try:
                result=request(*args,**kwargs)
                requests.append(dict(fixture=fixture,first_call=first,call_count=len(records)-first))
                return result
            finally:
                current['fixture']=None
        controller.verifier.lower=capture
        controller.request=wrapped_request
        return controller

    factory.prior.make_controller=attach
    failure=None
    try:
        run._engine.worker()
    except BaseException as exc:
        failure=repr(exc)
        raise
    finally:
        factory.prior.make_controller=original
        destination.mkdir(parents=True,exist_ok=False)
        arrays={}; models=[]; identities={}; calls=[]
        for i,record in enumerate(records):
            model=record['model']; key=id(model)
            if key not in identities:
                index=len(models); identities[key]=index
                for field in FIELDS: arrays[f'm{index}_{field}']=getattr(model,field)
                models.append(dict(index=index,price=float(model.price)))
            index=identities[key]
            arrays[f'w{i}']=record['witness']
            calls.append(dict(index=i,fixture=record['fixture'],model=index,h=record['h'],
                              expected=record.get('expected')))
        path=destination/'arrays.npz'
        np.savez_compressed(path,**arrays)
        record=dict(role='captured_lower_inputs_not_planner_latency',passed=failure is None,
                    failure=failure,models=models,calls=calls,requests=requests,
                    arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    capture_scope='Keep immutable model owners and copy witnesses; GPU never executes during search')
        (destination/'capture.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
