"""Source-bound successor of the strict-hover worker with identical request timing."""
from pathlib import Path
from experiments.strict_latency import run as prior
from . import _reuse

_engine = _reuse.load("run")
HERE, ROOT = _reuse.HERE, _reuse.ROOT
PARENT_REGISTRATION = prior.HERE / "rental/data/registration.json"


def source_map():
    sources = prior.source_map()
    if sources != prior.original.read(PARENT_REGISTRATION)["sources"]:
        raise ValueError("Historical strict-hover sources differ")
    local = {str(p.relative_to(ROOT)): prior.original.digest(p) for p in HERE.iterdir()
             if p.is_file() and p.name not in {"report.py", "figure.py"} and (p.suffix in {".py", ".c", ".h"} or p.name == "protocol.md")}
    return dict(sorted((sources | _reuse.bindings()["sources"] | local).items()))


class Worker(_engine.Worker):
    def request(self, source):
        return super().request(prior.payload(source))


_original_write = _engine.write
_original_check = _engine.check_registration


def write(path, value):
    if Path(path).name == "registration.json" and value.get("role") == "strict_certification_closed_loop":
        value = value | {"study": "strict_runtime", "engine_bindings": _reuse.bindings()}
    return _original_write(path, value)


def check_registration(out):
    record = _original_check(out)
    if record.get("study") != "strict_runtime" or record.get("engine_bindings") != _reuse.bindings():
        raise ValueError("Strict runtime study or inherited measurement source changed")
    return record


_engine.write = write
_engine.check_registration = check_registration
_engine.HERE = HERE
_engine.PRECEDING_MANIFEST = PARENT_REGISTRATION
_engine.Worker = Worker
_engine.source_map = source_map


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    _engine.main()
