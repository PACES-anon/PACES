"""Diagnostic lower endpoints and alternating native-call timing, not requests."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.agx_restore_p95_20261122 import kernels
from experiments.hover_p95.kernel_probe import interval_inputs
from experiments.strict_latency.interval_bounds import IntervalBounds, _pointer
from experiments.strict_runtime.certificate import PairedBounds


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    scalar = IntervalBounds(args.generated / "original", variant="neighbors")
    paired = PairedBounds(scalar, args.generated / "original")
    library, candidate, metadata = kernels.compile_lower(paired, args.generated / "candidate")
    funcs = {"original_O2":paired.function, "paired_O3":library.paces_restore_reference_lower,
             "lower_SIMD":candidate}
    cases=list(interval_inputs())
    rows=[]; timings=[]
    for label, model, witness, _ in cases:
        bound=scalar.bind(model); witness=np.ascontiguousarray(witness)
        common=(len(witness),*bound._fixed_args,_pointer(witness))
        values={}
        for name,fn in funcs.items():
            out=(ct.c_double*2)(); status=fn(*common,out)
            values[name]={"status":status,"endpoints_hex":bytes(out).hex()}
        assert values['original_O2']==values['paired_O3']==values['lower_SIMD'],(label,values)
        rows.append({"case":label, "values":values,"admitted":bool(library.paces_restore_lower_supported(*common,(ct.c_double*2)()))})
    for label, model, witness, _ in cases[:3]:
        bound=scalar.bind(model); witness=np.ascontiguousarray(witness); out=(ct.c_double*2)()
        common=(len(witness),*bound._fixed_args,_pointer(witness),out)
        for repeat in range(12):
            order=list(funcs) if repeat%2==0 else list(reversed(funcs))
            for name in order:
                tick=perf_counter_ns()
                for _ in range(20):
                    status=funcs[name](*common)
                    assert status==0
                timings.append({"case":label,"horizon":len(witness),"repeat":repeat,"method":name,"calls":20,"total_ns":perf_counter_ns()-tick})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({"role":"diagnostic_only_not_complete_request_latency","passed":True,"metadata":metadata,"cases":rows,"timing":timings},indent=2)+'\n')
    print(json.dumps({"passed":True,"cases":len(rows),"metadata":metadata}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generated',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
