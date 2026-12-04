"""Contiguous independent columns with each scalar accumulation order retained.

Only scheduling/storage layout of independent covariance and adjoint entries
changes. Bounds, guards, factors, per-entry reduction order and failure statuses
remain those of the frozen multi-RHS implementation. No fast-math is permitted.
"""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

from experiments.first_tick.native_forward import ForwardBounds as PreviousForward
from experiments.first_tick.native_forward import source_text as previous_source_text


TRANSFORMS = (
    (
'''        memset(next,0,n*n*sizeof(double));
        for(int z=0;z<n;z++)for(int j=0;j<n;j++)if(Ak[j*n+z]!=0.)
            for(int i=0;i<n;i++)next[i*n+j]+=PA[i*n+z]*Ak[j*n+z];
        for(int i=0;i<n;i++)for(int j=0;j<n;j++) {
            for(int a=0;a<m;a++)next[i*n+j]+=Bk[i*m+a]*Bk[j*m+a]/r[a];
            if(!isfinite(next[i*n+j]))return 1;
        }''',
'''        /* W is no longer live after the inverse-column solve. Transposing
         * A makes independent output columns contiguous without changing the
         * z-ordered reduction of any next[i,j]. Exact zeros remain skipped. */
        for(int z=0;z<n;z++)for(int j=0;j<n;j++)W[z*n+j]=Ak[j*n+z];
        memset(next,0,n*n*sizeof(double));
        for(int z=0;z<n;z++)for(int i=0;i<n;i++)
            for(int j=0;j<n;j++)if(W[z*n+j]!=0.)next[i*n+j]+=PA[i*n+z]*W[z*n+j];
        /* Each element still adds motor terms a=0,...,m-1, and each term
         * retains its multiplication followed by division. */
        for(int a=0;a<m;a++)for(int i=0;i<n;i++)for(int j=0;j<n;j++)
            next[i*n+j]+=Bk[i*m+a]*Bk[j*m+a]/r[a];
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)
            if(!isfinite(next[i*n+j]))return 1;'''
    ),
    (
'''        for(int a=0;a<m;a++) {
            double c=0.;for(int i=0;i<n;i++)c+=B[(k*n+i)*m+a]*y[k*n+i];
            double u=-c/r[a],v=u<lo[a]?lo[a]:(u>hi[a]?hi[a]:u);''',
'''        double motor_linear[m];
        for(int a=0;a<m;a++)motor_linear[a]=0.;
        for(int i=0;i<n;i++)for(int a=0;a<m;a++)
            motor_linear[a]+=B[(k*n+i)*m+a]*y[k*n+i];
        for(int a=0;a<m;a++) {
            double c=motor_linear[a];
            double u=-c/r[a],v=u<lo[a]?lo[a]:(u>hi[a]?hi[a]:u);'''
    ),
    (
'''        if(k)for(int j=0;j<n;j++) {
            double c=-y[(k-1)*n+j];
            for(int i=0;i<n;i++)c+=A[(k*n+i)*n+j]*y[k*n+i];
            common+=c*goal[j]-.5*c*c/q[j];
        }''',
'''        if(k) {
            double state_linear[n];
            for(int j=0;j<n;j++)state_linear[j]=-y[(k-1)*n+j];
            for(int i=0;i<n;i++)for(int j=0;j<n;j++)
                state_linear[j]+=A[(k*n+i)*n+j]*y[k*n+i];
            /* The shared objective accumulation remains in original j order. */
            for(int j=0;j<n;j++) {
                double c=state_linear[j];
                common+=c*goal[j]-.5*c*c/q[j];
            }
        }'''
    ),
    (
'''            for(int j=0;j<n;j++) {
                double value=0.;for(int i=0;i<n;i++)value+=A[(k*n+i)*n+j]*y[k*n+i];
                rhs[j]=qh[j]*(mu[k*n+j]-goal[j])+value/qh[j];
            }''',
'''            for(int j=0;j<n;j++)rhs[j]=0.;
            for(int i=0;i<n;i++)for(int j=0;j<n;j++)
                rhs[j]+=A[(k*n+i)*n+j]*y[k*n+i];
            for(int j=0;j<n;j++)
                rhs[j]=qh[j]*(mu[k*n+j]-goal[j])+rhs[j]/qh[j];'''
    ),
)


def source_text():
    text = previous_source_text()
    for old, new in TRANSFORMS:
        if text.count(old) != 1:
            raise ValueError("Frozen multi-RHS source does not match registered vector-layout transformation")
        text = text.replace(old, new)
    return text


def compile_kernel(generated):
    compiler = shutil.which(os.environ.get("CC", "cc"))
    if compiler is None:
        raise RuntimeError("A C compiler is required for contiguous-column forward bounds")
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    flags = ["-O3", "-std=c11", "-ffp-contract=off", "-fPIC",
             "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    translation = source_text()
    translation_hash = hashlib.sha256(translation.encode()).hexdigest()
    key = hashlib.sha256((translation_hash + compiler + version + repr(flags)).encode()).hexdigest()
    directory = Path(generated).resolve() / "column_forward" / key[:20]
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "kernel.c"
    library = directory / ("kernel.dylib" if sys.platform == "darwin" else "kernel.so")
    if source.exists() and source.read_text() != translation:
        raise ValueError("Generated kernel changed at the same source fingerprint")
    if not source.exists():
        source.write_text(translation)
    if not library.exists():
        temporary = library.with_name(f".{library.name}.{os.getpid()}.tmp")
        try:
            subprocess.run([compiler, *flags, str(source), "-o", str(temporary), "-lm"],
                           check=True, capture_output=True, text=True)
            temporary.replace(library)
        finally:
            temporary.unlink(missing_ok=True)
    return ct.CDLL(str(library)), {
        "previous_translation_sha256": hashlib.sha256(previous_source_text().encode()).hexdigest(),
        "translation_sha256": translation_hash,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "compiler": compiler, "compiler_version": version, "flags": flags,
        "arithmetic": "same scalar reduction order, products/divisions, factors, guards and status checks; independent entries interleaved",
        "scratch": "original W transpose workspace; local per-stage vector scratch; no heap allocation",
    }


class ForwardBounds(PreviousForward):
    def __init__(self, generated, **kwargs):
        super().__init__(generated, **kwargs)
        old_function = self.function
        self.library, kernel_metadata = compile_kernel(generated)
        self.function = self.library.ns_forward_bounds
        self.function.argtypes, self.function.restype = old_function.argtypes, old_function.restype
        self.metadata = self.metadata | kernel_metadata | {
            "implementation": "contiguous_columns",
            "python_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
