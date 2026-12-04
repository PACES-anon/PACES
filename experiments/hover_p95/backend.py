"""Endpoint-preserving strict interval evaluation on four independent coordinates."""
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile

from experiments.certificate_reuse.controller import RequestVerifier
from experiments.first_tick import native_forward
from experiments.strict_runtime import certificate


SOURCE = Path(__file__).with_name("interval.c")


class FourBounds:
    def __init__(self, paired, generated):
        if type(paired) is not certificate.PairedBounds:
            raise TypeError("Expected the registered two-lane interval backend")
        self.paired = paired
        scalar = paired.reference
        compiler = scalar.metadata["compiler"]
        architecture = platform.machine()
        cpu_flags = []
        if architecture in ("x86_64", "AMD64") and Path("/proc/cpuinfo").exists():
            if "avx2" in Path("/proc/cpuinfo").read_text().split("flags", 1)[-1].splitlines()[0].split():
                cpu_flags = ["-mavx2"]
        flags = [*scalar.metadata["compiler_flags"], "-O3", *cpu_flags]
        binding = [SOURCE, certificate.SOURCE, certificate.scalar.SOURCE]
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in binding}
        key = hashlib.sha256(repr((hashes, compiler, scalar.metadata["compiler_version"],
                                   flags, architecture)).encode()).hexdigest()
        directory = Path(generated) / "hover_p95_interval"
        directory.mkdir(parents=True, exist_ok=True)
        library = directory / ("four_" + key[:24] + Path(scalar.library._name).suffix)
        if not library.exists():
            fd, name = tempfile.mkstemp(dir=directory, prefix=".four-")
            os.close(fd)
            temporary = Path(name)
            try:
                subprocess.run([compiler, *flags, str(SOURCE), "-lm", "-o", str(temporary)], check=True)
                temporary.replace(library)
            finally:
                temporary.unlink(missing_ok=True)
        self.library = ctypes.CDLL(str(library))
        self.functions = {}
        for kind in ("lower", "upper"):
            function = getattr(self.library, "paces_four_" + kind)
            function.argtypes = getattr(scalar.library, "paces_interval_" + kind).argtypes
            function.restype = ctypes.c_int
            self.functions[kind] = function
        self.metadata = paired.metadata | {
            "four_coordinate_sources": hashes, "four_coordinate_flags": flags,
            "four_coordinate_library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "four_coordinate_scope": "Serial binary64 outward arithmetic per coordinate; original ordered total",
        }

    def bind(self, model):
        bound = self.paired.bind(model)
        bound._functions.update(self.functions)
        return bound


FORWARD = Path(__file__).with_name("forward.c")
REFERENCE = "9fee9d3ba4bb7c6ac7c6d7be7e20e1ef364d6478f1834c29568f48067ccf0c6c"
FORWARD_FUNCTIONS = ("factor", "solve", "solve_columns", "forward", "dual_pair",
                     "ns_forward_workspace_size", "ns_forward_bounds")


def _proposal_translation():
    reference = native_forward.source_text()
    if hashlib.sha256(reference.encode()).hexdigest() != REFERENCE:
        raise ValueError("Registered multi-RHS proposal translation changed")
    entry = re.search(r"int ns_forward_bounds\((.*?)\) \{", reference, re.S)
    parameters = entry[1]
    arguments = [re.search(r"(\w+)$", field.strip())[1] for field in parameters.split(",")]
    original_call = "prior_ns_forward_bounds(" + ",".join(arguments) + ")"
    fast_call = "fast_ns_forward_bounds(" + ",".join(arguments) + ")"

    inverse = "        solve_columns(lk,W,n);"
    begin = reference.index("        memset(next,0,n*n*sizeof(double));")
    end = reference.index("        for(int i=0;i<n;i++) {\n            mn[i]", begin)
    fast = reference[:begin] + "        if(proposal_covariance(next,PA,Ak,Bk,r))return 1;\n" + reference[end:]
    fast = fast.replace(inverse, "        proposal_inverse(lk,W);")
    fast = fast.replace("static int factor(", FORWARD.read_text() + "\nstatic int factor(")
    # All callers of this separately named translation pass exactly 12 and 4.
    # Exposing those constants also specializes the original scalar-order solves.
    for name in ("factor", "solve", "solve_columns", "forward", "dual_pair", "ns_forward_bounds"):
        pattern = r"(\b(?:int|void) " + name + r"\()([^)]*)(\)\s*\{)"
        def specialize(match):
            signature = match[2]
            constants = ""
            for dimension, size in (("n", 12), ("m", 4)):
                signature, replaced = re.subn(r"\bint " + dimension + r"\b", "int " + dimension + "_argument", signature)
                if replaced:
                    constants += f"const int {dimension}={size};"
            return match[1] + signature + match[3] + constants
        fast, count = re.subn(pattern, specialize, fast)
        if count != 1:
            raise RuntimeError("Unexpected forward helper " + name)

    symbols = r"\b(" + "|".join(FORWARD_FUNCTIONS) + r")\b"
    dispatch = ("\nint ns_forward_bounds(" + parameters + ") {\n"
                "    if(n!=12 || m!=4) return " + original_call + ";\n"
                "    int result=" + fast_call + ";\n"
                "    if(result) return " + original_call + ";\n"
                "    for(int t=0;t<count;t++) if(status[t]) return " + original_call + ";\n"
                "    return 0;\n}\n")
    return (re.sub(symbols, r"prior_\1", reference) + "\n" +
            re.sub(symbols, r"fast_\1", fast) + dispatch)


def install_proposals(controller, generated, interval):
    engine = controller.bounder.forward.engine
    if type(engine) is not native_forward.ForwardBounds:
        raise TypeError("Unexpected native proposal owner")
    text = _proposal_translation()
    digest = hashlib.sha256(text.encode()).hexdigest()
    compiler = interval.metadata["compiler"]
    flags = ["-O3", "-std=c11", "-fno-fast-math", "-ffp-contract=off", "-fno-math-errno", "-fPIC"]
    if "-mavx2" in interval.metadata["four_coordinate_flags"]:
        flags.append("-mavx2")
    flags.append("-dynamiclib" if platform.system() == "Darwin" else "-shared")
    key = hashlib.sha256(repr((digest, compiler, interval.metadata["compiler_version"], flags)).encode()).hexdigest()
    directory = Path(generated) / "hover_p95_proposal" / key[:20]
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / ("proposal" + Path(engine.library._name).suffix)
    c_file = directory / "proposal.c"
    if not library.exists():
        fd, name = tempfile.mkstemp(dir=directory, prefix=".proposal-")
        os.close(fd)
        temporary = Path(name)
        try:
            subprocess.run([compiler, *flags, "-x", "c", "-", "-lm", "-o", str(temporary)],
                           input=text, text=True, check=True)
            temporary.replace(library)
        finally:
            temporary.unlink(missing_ok=True)
    if not c_file.exists():
        c_file.write_text(text)
    if hashlib.sha256(c_file.read_bytes()).hexdigest() != digest:
        raise ValueError("Archived proposal translation differs from its source key")
    engine.library = ctypes.CDLL(str(library))
    function = engine.library.ns_forward_bounds
    function.argtypes, function.restype = engine.function.argtypes, engine.function.restype
    engine.function = function
    controller.metadata["hover_p95_proposal"] = {
        "scope": "Triangular inverse and symmetric covariance for free proposals; original native fallback",
        "reference_translation_sha256": REFERENCE, "translation_sha256": digest,
        "translation_file": str(c_file), "source_sha256": hashlib.sha256(FORWARD.read_bytes()).hexdigest(),
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(), "compiler": compiler,
        "compiler_version": interval.metadata["compiler_version"], "flags": flags,
    }

def install(controller, generated):
    engine = FourBounds(controller.verifier.engine, generated)
    controller.verifier = RequestVerifier(engine)
    controller.metadata["numerical_certificate"] = dict(engine.metadata)
    install_proposals(controller, generated, engine)
    return controller
