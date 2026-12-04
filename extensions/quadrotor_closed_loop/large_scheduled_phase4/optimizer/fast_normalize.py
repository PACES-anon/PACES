"""Install in the PACES process before main() starts accepting timed requests."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile


def install(worker):
    original = worker.normalize
    source = Path(__file__).with_suffix(".c")
    if sys.implementation.name != "cpython":
        raise RuntimeError("Native PACES result normalization requires CPython")
    with tempfile.TemporaryDirectory(prefix="paces-normalizer-") as directory:
        binary = Path(directory)/("_paces_normalize"+sysconfig.get_config_var("EXT_SUFFIX"))
        flags = ["-bundle","-undefined","dynamic_lookup"] if sys.platform=="darwin" else ["-shared"]
        subprocess.run([os.environ.get("CC","cc"), "-std=c11", "-fPIC", "-O3", "-fno-fast-math",
                        "-I"+sysconfig.get_path("include"), *flags, str(source), "-o", str(binary)],
                       check=True, capture_output=True)
        spec = spec_from_file_location("_paces_normalize", binary)
        native = module_from_spec(spec)
        spec.loader.exec_module(native)
        digest = sha256(binary.read_bytes()).hexdigest()

    def normalized(value):
        return native.normalize(value, original)

    worker.normalize = normalized
    return {"C_source_sha256":sha256(source.read_bytes()).hexdigest(), "binary_sha256":digest}
