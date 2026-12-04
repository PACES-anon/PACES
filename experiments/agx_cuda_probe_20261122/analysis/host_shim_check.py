"""CPU-only expression/index check; never qualifies CUDA device arithmetic.

Run from the repository root with the numerical Python environment:
  python -B -m experiments.agx_cuda_probe_20261122.analysis.host_shim_check --out NEW.json

A host C++ shim replaces each explicit CUDA RN arithmetic intrinsic with the
same-order CPU binary64 operation and executes every CUDA term sequentially.
No CUDA runtime is loaded, no device is used, and no latency is measured.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

from experiments.agx_cuda_probe_20261122.qualify import cases
from experiments.agx_restore_p95_20261122.kernels import compile_lower
from experiments.strict_latency.interval_bounds import IntervalBounds, DP, _pointer
from experiments.strict_runtime.certificate import PairedBounds


def run():
    root = Path(__file__).resolve().parents[3]
    generated = Path(tempfile.mkdtemp(prefix="paces-cuda-host-shim-"))
    candidate = root / "experiments/agx_cuda_probe_20261122/lower.cu"
    source = generated / "shim.cpp"
    source.write_text('''#include <cstring>
#define __device__
#define __forceinline__ inline
#define __global__
struct Dim {unsigned int x;};
Dim blockIdx={0}, blockDim={1}, threadIdx={0};
inline long long __double_as_longlong(double x){long long v;std::memcpy(&v,&x,8);return v;}
inline double __longlong_as_double(long long x){double v;std::memcpy(&v,&x,8);return v;}
inline double __dadd_rn(double a,double b){return a+b;}
inline double __dmul_rn(double a,double b){return a*b;}
inline double __ddiv_rn(double a,double b){return a/b;}
#include "''' + str(candidate) + '''"
extern "C" void host_lower(const double *p,int h,int mh,const unsigned char *ties,double *terms,double *out,int *status){
for(unsigned int i=0;i<28U*h+24U;i++){threadIdx.x=i;paces_cuda_lower_terms(p,h,mh,ties,terms);}
threadIdx.x=0;paces_cuda_lower_fold(p,h,mh,terms,out,status);}
''')
    flags = ["-O2", "-std=c++14", "-fno-fast-math", "-ffp-contract=off", "-frounding-math",
             "-dynamiclib" if sys.platform == "darwin" else "-shared", "-fPIC"]
    libfile = generated / ("shim.dylib" if sys.platform == "darwin" else "shim.so")
    subprocess.run(["c++", *flags, str(source), "-o", str(libfile)], check=True)
    scalar = IntervalBounds(generated / "scalar", variant="neighbors")
    paired = PairedBounds(scalar, generated / "paired")
    native, _, _ = compile_lower(paired, generated / "lower")
    a = np.array([0., 0., -0., -0.])
    b = np.array([0., -0., 0., -0.])
    result, reference = np.empty(8), np.empty(8)
    minmax = scalar.library.paces_interval_minmax
    minmax.argtypes, minmax.restype = [ct.c_int, DP, DP, DP, DP], ct.c_int
    if minmax(4, _pointer(a), _pointer(b), _pointer(result), _pointer(reference)):
        raise RuntimeError("Original CPU minmax calibration failed")
    signs = np.signbit(reference).astype(np.uint8)
    ties = np.concatenate((signs[0::2], signs[1::2]))
    ties_pointer = ct.cast(ties.ctypes.data, ct.POINTER(ct.c_ubyte))
    library = ct.CDLL(str(libfile))
    host = library.host_lower
    host.argtypes = [DP, ct.c_int, ct.c_int, ct.POINTER(ct.c_ubyte), DP, DP, ct.POINTER(ct.c_int)]
    host.restype = None
    rows = []
    for label, model, witness in cases():
        bound, h = scalar.bind(model), len(witness)
        actual, expected = (ct.c_double * 2)(), (ct.c_double * 2)()
        args = (h, *bound._fixed_args, _pointer(witness), expected)
        if not native.paces_restore_lower_supported(*args):
            continue
        packed = np.concatenate([*[a.ravel() for a in bound._arrays],
                                 np.array([model.price]), witness.ravel()])
        terms, status = np.empty(2 * (28 * h + 24)), ct.c_int()
        reference_status = paired.function(*args)
        host(_pointer(packed), h, model.cap, ties_pointer, _pointer(terms), actual, ct.byref(status))
        if reference_status != status.value or bytes(expected) != bytes(actual):
            raise AssertionError((label, reference_status, status.value, bytes(expected).hex(), bytes(actual).hex()))
        rows.append(dict(case=label, horizon=h, status=reference_status,
                         endpoints_hex=bytes(expected).hex(), candidate_endpoints_hex=bytes(actual).hex(), match=True))
    if not rows:
        raise AssertionError("No admitted ARM-domain synthetic cases exercised")
    return dict(passed=True, role="CPU-only expression/index validation, not CUDA qualification",
                host_shim_only=True, admitted_cases=len(rows), zero_ties=ties.tolist(),
                architecture=platform.machine(), operating_system=platform.system(),
                compiler=subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
                flags=flags, candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                generated=str(generated), cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    record = run()
    if arguments.out:
        with arguments.out.open("x") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({k: record[k] for k in ("passed", "role", "admitted_cases", "candidate_sha256")}))
