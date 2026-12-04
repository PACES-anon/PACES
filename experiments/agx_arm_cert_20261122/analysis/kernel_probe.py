"""Local differential probe. No latency collection or controller requests."""
import ctypes
from dataclasses import replace
import json
from pathlib import Path
import struct
import sys
from types import ModuleType
import numpy as np
sys.modules.setdefault('clarabel', ModuleType('clarabel'))
from experiments.agx_arm_cert_20261122 import kernels
from experiments.strict_latency.interval_bounds import IntervalBounds, _pointer
from experiments.strict_latency.interval_probe import case

out = Path('build/agx-arm-upper-local-probe')
reference = IntervalBounds(out, variant='neighbors')
lib, function, metadata = kernels.compile_upper(reference, out)
records = []
def direct(fn, model, controls):
    bound = reference.bind(model)
    array = np.ascontiguousarray(controls, dtype=np.float64)
    result = np.empty(2, dtype=np.float64)
    args = (len(array), *bound._fixed_args, _pointer(array), _pointer(result))
    status = fn(*args)
    return (int(status), result.tobytes().hex()), args

def check(name, model, controls):
    expected, _ = direct(reference.library.paces_interval_upper, model, controls)
    original, _ = direct(lib.paces_arm_reference_upper, model, controls)
    actual, args = direct(function, model, controls)
    eligible = bool(lib.paces_arm_upper_supported(*args))
    if expected != original or expected != actual:
        raise AssertionError((name, eligible, expected, original, actual))
    records.append(dict(name=name, supported=eligible, status=actual[0], endpoints=actual[1]))

for seed in range(20):
    for model, _, controls in case(seed):
        check(f'dense_{seed}_{model.cap}', model, controls)
model, witness, controls = next(case())
for label, val in [('positive_zero', 0.), ('negative_zero', -0.), ('subnormal', np.nextafter(0., 1.)), ('negative_subnormal', -np.nextafter(0.,1.)), ('tiny', 2.**-520)]:
    edge = replace(model, A=np.full_like(model.A,val), B=np.full_like(model.B,-val), d=np.full_like(model.d,val), x0=np.full_like(model.x0,-val), goal=np.full_like(model.goal,val),price=0.)
    check(label, edge, np.full_like(controls,val))
for field, value in [('A', np.inf), ('A', np.nan), ('A', np.finfo(float).max), ('x0', np.inf), ('q', np.nan)]:
    data=np.array(getattr(model,field));data.flat[0]=value
    # Bypass the Python validated-model constructor only for the native invalid-input
    # fallback probe. All arrays remain owned during the synchronous call.
    edge=replace(model)
    object.__setattr__(edge,field,data)
    check(f'{field}_{value}',edge,controls)
for value in (np.nan,np.inf,np.nextafter(model.umax[0],np.inf)):
    edge_controls=controls.copy();edge_controls[0,0]=value
    check(f'controls_{value}',model,edge_controls)
small=replace(model,A=model.A[:,:3,:3],B=model.B[:,:3,:2],d=model.d[:,:3],x0=model.x0[:3],goal=model.goal[:3],q=model.q[:3],r=model.r[:2],qf=model.qf[:3],umin=model.umin[:2],umax=model.umax[:2])
check('dimension_fallback',small,controls[:,:2])
result=dict(passed=True,scope='Local Mac native status and endpoint differential checks; no timing samples; unused Clarabel import stubbed',native=metadata,checks=len(records),records=records)
out.mkdir(parents=True,exist_ok=True)
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,checks=len(records),native_lanes=metadata['compiled_lanes'],supported=sum(r['supported'] for r in records)),indent=2))
