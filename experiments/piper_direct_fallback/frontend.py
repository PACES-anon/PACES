"""Build and load the fixed-shape PiPER input checker with the certificate compiler flags."""
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sysconfig
from tempfile import TemporaryDirectory

from experiments.piper_motion_tail import second


SOURCE = Path(__file__).with_suffix(".c")


@lru_cache(maxsize=1)
def load():
    compiler = shutil.which(os.environ.get("CC", "cc"))
    if compiler is None:
        raise RuntimeError("A C11 compiler is required for the PiPER input checker")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    flags = second._flags()
    build = dict(source_sha256=second._digest(SOURCE), flags=flags, compiler=compiler,
                 compiler_version=subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
                 architecture=platform.machine(), binary="_piper_frontend" + suffix)
    key = hashlib.sha256(json.dumps(build, sort_keys=True).encode()).hexdigest()
    cache = Path(os.environ.get("PIPER_KERNEL_CACHE", Path.home() / ".cache" / "paces-piper"))
    folder = cache / key
    if not folder.is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp) / "build"
            stage.mkdir()
            binary = stage / build["binary"]
            subprocess.run([compiler, *flags, str(SOURCE), "-o", str(binary), "-lm"], check=True)
            (stage / "build.json").write_text(json.dumps(dict(build, binary_sha256=second._digest(binary))))
            try:
                stage.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
    binary = folder / build["binary"]
    info = json.loads((folder / "build.json").read_text())
    if info != dict(build, binary_sha256=second._digest(binary)):
        raise RuntimeError("Input checker differs from the build manifest")
    spec = importlib.util.spec_from_file_location("_piper_frontend", binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, info


def require_native():
    return load()[1].copy()


if __name__ == "__main__":
    print(json.dumps(require_native(), indent=2))
