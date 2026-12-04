"""Frozen forward witnesses with an optional constant-dimension C entry point.

The specialized translation unit is generated from the preceding C source.
Only linkage and the entry's dimension arguments change; floating-point
expressions, reduction order, guards and compilation arithmetic flags do not.
"""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from experiments.nonlinear_screen import bounds
from experiments.runtime_tail.native_forward import ForwardBounds as ReferenceForward
from experiments.runtime_tail.native_forward import SOURCE, DP, IP


def specialized_source(source, entry):
    """Retain the original body and make the sole private caller pass 12 and 4."""
    original = Path(source).read_text()
    pattern = re.compile(r'int '+re.escape(entry)+r'\((.*?)\)\s*\{', re.S)
    matches = list(pattern.finditer(original))
    if len(matches) != 1:
        raise ValueError('Expected exactly one frozen C entry point')
    match = matches[0]
    parameters = match.group(1)
    names = [re.search(r'([A-Za-z_]\w*)\s*$', item).group(1) for item in parameters.split(',')]
    if names[:4] != ['cap', 'n', 'm', 'count']:
        raise ValueError('Unexpected frozen dimension parameter layout')
    private = 'et_fixed_kernel'
    rewritten = (original[:match.start()]
                 + 'static inline __attribute__((always_inline)) int '+private+'('+parameters+') {'
                 + original[match.end():])
    arguments = ['12' if name == 'n' else '4' if name == 'm' else name for name in names]
    wrapper = ('\n/* The compiler sees fixed dimensions; original arithmetic above is intact. */\n'
               +'int '+entry+'('+parameters+') {\n'
               +'    if(n!=12 || m!=4) return -99;\n'
               +'    return '+private+'('+','.join(arguments)+');\n}\n')
    return rewritten+wrapper


def compile_specialized(source, entry, generated):
    """Offline build; the resulting function never owns or retains data pointers."""
    compiler = shutil.which(os.environ.get('CC', 'cc'))
    if compiler is None:
        raise RuntimeError('A C compiler is required for specialized bounds')
    version = subprocess.check_output([compiler, '--version'], text=True).splitlines()[0]
    flags = ['-O3', '-std=c11', '-ffp-contract=off', '-fPIC',
             '-dynamiclib' if sys.platform == 'darwin' else '-shared']
    translation = specialized_source(source, entry)
    translation_hash = hashlib.sha256(translation.encode()).hexdigest()
    key = hashlib.sha256((translation_hash+compiler+version+repr(flags)).encode()).hexdigest()
    directory = Path(generated).resolve()/'specialized_bounds'/f'{entry}_{key[:20]}'
    directory.mkdir(parents=True, exist_ok=True)
    c_file = directory/'kernel.c'
    library = directory/('kernel.dylib' if sys.platform == 'darwin' else 'kernel.so')
    if c_file.exists() and c_file.read_text() != translation:
        raise ValueError('Generated specialized source changed at the same fingerprint')
    if not c_file.exists():
        c_file.write_text(translation)
    if not library.exists():
        temporary = library.with_name(f'.{library.name}.{os.getpid()}.tmp')
        try:
            subprocess.run([compiler, *flags, str(c_file), '-o', str(temporary), '-lm'],
                           check=True, capture_output=True, text=True)
            temporary.replace(library)
        finally:
            temporary.unlink(missing_ok=True)
    loaded = ct.CDLL(str(library))
    metadata = {'source_sha256':hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                'translation_sha256':translation_hash, 'library_sha256':hashlib.sha256(library.read_bytes()).hexdigest(),
                'dimensions':[12,4], 'generic_fallback':True,
                'compiler':compiler, 'compiler_version':version, 'compiler_flags':flags,
                'specialization':'same source body, private inline entry called with literal n=12,m=4'}
    return loaded, getattr(loaded, entry), metadata


class ForwardBounds(ReferenceForward):
    def __init__(self, generated, *, specialized=False, **kwargs):
        super().__init__(generated, **kwargs)
        self.specialized_function = None
        self.specialized_library = None
        specialization = None
        if specialized:
            self.specialized_library, self.specialized_function, specialization = compile_specialized(
                SOURCE, 'ns_forward_bounds', generated)
            self.specialized_function.argtypes = self.function.argtypes
            self.specialized_function.restype = self.function.restype
        self.metadata = self.metadata | {'specialization':specialization,
                                         'python_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def evaluate(self, model, horizons):
        began = perf_counter_ns()
        if not isinstance(model, bounds.LocalQuadraticModel):
            raise TypeError("Expected a validated immutable LocalQuadraticModel")
        targets = list(horizons)
        if not targets or any(not isinstance(h, (int, np.integer)) for h in targets):
            raise ValueError("Expected a nonempty integer horizon list")
        cap, n, m = model.cap, len(model.q), len(model.r)
        if (cap > self.capacity[0] or n > self.capacity[1] or m > self.capacity[2]
                or min(targets) < 1 or max(targets) > cap):
            raise ValueError("Model or target exceeds prepared workspace")
        hs = np.ascontiguousarray(targets, dtype=np.int32)
        arrays = [np.ascontiguousarray(getattr(model, key), dtype=np.float64)
                  for key in ("A", "B", "d", "x0", "goal", "q", "r", "qf", "umin", "umax")]
        free, boxed = np.empty(len(hs)), np.empty(len(hs))
        controls, multipliers = np.empty((len(hs), cap, m)), np.empty((len(hs), cap, n))
        status = np.empty(len(hs), dtype=np.int32)
        prepared = perf_counter_ns()
        function = (self.specialized_function if self.specialized_function is not None and (n,m) == (12,4)
                    else self.function)
        rc = function(cap, n, m, len(hs), self.ip(hs), *map(self.dp, arrays), float(model.price),
                           self.dp(free), self.dp(boxed), self.dp(controls), self.dp(multipliers), self.ip(status),
                           self.dp(self.workspace), len(self.workspace))
        solved = perf_counter_ns()
        if rc:
            raise ArithmeticError(f"Forward-bound interface failed: {rc}")
        free_lower, box_dual = bounds.guarded(free), bounds.guarded(boxed)
        control_list = [controls[i, :h] if status[i] == 0 else None for i, h in enumerate(hs)]
        multiplier_list = [multipliers[i, :h] if status[i] == 0 else None for i, h in enumerate(hs)]
        values = np.maximum(free_lower, box_dual)
        done = perf_counter_ns()
        return {"horizons": hs, "raw_free_lower": free, "raw_box_dual": boxed,
                "free_lower": free_lower, "box_dual": box_dual, "values": values, "max_bound": values,
                "free_controls": control_list, "controls": control_list, "multipliers": multiplier_list,
                "packed_controls": controls, "packed_multipliers": multipliers, "status": status,
                "wall_ns": done-began, "native_ns": solved-prepared,
                "component_ns": {"prepare": prepared-began, "native": solved-prepared, "recover": done-solved},
                "counters": {"forward_passes": 1, "forward_stages": int(max(hs)),
                             "terminal_factorizations": len(hs), "backward_stages": int(np.sum(hs-1)),
                             "free_witnesses": int(np.count_nonzero(status == 0)),
                             "original_box_dual_evaluations": int(np.count_nonzero(status == 0))}}
