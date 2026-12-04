"""Controlled ownership diagnostic, never imported by a planner or campaign.

GC is deliberately suspended only inside this micro-experiment so the ctypes
owner cycles can be counted before collection. Production always uses normal GC.
"""
import ctypes as ct
import gc
import hashlib
import inspect
import json
import platform
import weakref

import numpy as np
from experiments.runtime_tail.native_backend import _ptr, _legacy_ptr


def probe(count=10000):
    result = {"scope":"ownership diagnostic only; not a planner timing experiment",
              "python":platform.python_version(),"numpy":np.__version__,"pointers_per_arm":count}
    for name,bridge in (("legacy",_legacy_ptr),("address",_ptr)):
        gc.collect(); was_enabled=gc.isenabled(); gc.disable()
        references=[]; values=np.arange(12.,dtype=np.float64)
        try:
            for _ in range(count):
                pointer=bridge(values)
                assert pointer[5] == 5.
                if name == "legacy":
                    owner=next(iter(pointer._objects.values()))
                    assert owner._objects is pointer._objects
                    references.append(weakref.ref(owner)); del owner
                else:
                    assert pointer._objects is None
                    references.append(weakref.ref(pointer))
                del pointer
            alive_before=sum(ref() is not None for ref in references)
            collected=gc.collect()
            alive_after=sum(ref() is not None for ref in references)
            result[name] = {"bridge_objects_alive_before_collection":alive_before,
                            "bridge_objects_alive_after_collection":alive_after,
                            "gc_collected_objects":collected}
        finally:
            if was_enabled:gc.enable()
    from acados_template import AcadosOcpQpSolver
    source=inspect.getsource(AcadosOcpQpSolver.get_stats)
    result["qp_statistics"]={"source_sha256":hashlib.sha256(source.encode()).hexdigest(),
                              "contains_data_as":"data_as" in source,
                              "statistics_bridge":"cast(out.ctypes.data, POINTER(c_double))",
                              "scalar_bridge":"byref(value) / cast(byref(value), c_void_p)",
                              "changed":False}
    return result

if __name__ == '__main__':print(json.dumps(probe(),indent=2))
