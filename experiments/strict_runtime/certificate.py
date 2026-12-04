"""Evaluate independent dual coefficients in pairs with original interval endpoints."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

from experiments.certificate_reuse.controller import RequestVerifier
from experiments.strict_latency import interval_bounds as scalar

SOURCE = Path(__file__).with_name("paired_lower.c")
SCALAR_SHA = "3d0b374fb3ffe5a2ee911c5aa3fe7ae48ec2c0623de2ffad32157d0e205ee125"


class PairedBounds:
    def __init__(self, reference, generated):
        if reference.variant != "neighbors" or hashlib.sha256(scalar.SOURCE.read_bytes()).hexdigest() != SCALAR_SHA:
            raise ValueError("Unexpected scalar certificate reference")
        self.reference = reference
        compiler = reference.metadata["compiler"]
        flags = reference.metadata["compiler_flags"]
        source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        key = hashlib.sha256((source_hash+SCALAR_SHA+compiler+
            reference.metadata["compiler_version"]+repr(flags)).encode()).hexdigest()
        folder = Path(generated).resolve() / "paired_interval"
        folder.mkdir(parents=True, exist_ok=True)
        library = folder / ("paired_" + key[:20] + Path(reference.library._name).suffix)
        if not library.exists():
            fd, path = tempfile.mkstemp(prefix=".paired-", dir=folder)
            os.close(fd)
            temporary = Path(path)
            try:
                subprocess.run([compiler, *flags, str(SOURCE), "-lm", "-o", str(temporary)],
                               check=True, capture_output=True, text=True)
                temporary.replace(library)
            finally:
                temporary.unlink(missing_ok=True)
        self.library = ct.CDLL(str(library))
        self.function = self.library.paces_paired_lower
        self.function.argtypes = reference.library.paces_interval_lower.argtypes
        self.function.restype = ct.c_int
        lanes = self.library.paces_paired_lane_count
        lanes.argtypes = []
        lanes.restype = ct.c_int
        self.metadata = reference.metadata | {
            "paired_lower_compiled_lanes": lanes(),
            "fallback": "Original scalar lower on other dimensions, unsupported compiler, unsupported thread fenv or out-of-range coefficients",
            "paired_lower_sha256": source_hash,
            "paired_lower_library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "paired_lower_scope": "Independent coefficients in pairs; same scalar reduction, original-box checks, rounding sites and fallback",
        }

    def bind(self, model):
        bound = self.reference.bind(model)
        bound._functions["lower"] = self.function
        return bound


def install(controller, generated):
    engine = PairedBounds(controller.verifier.engine, generated)
    controller.verifier = RequestVerifier(engine)
    controller.metadata["numerical_certificate"] = dict(engine.metadata)
    return controller
