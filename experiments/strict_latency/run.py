"""Retest exact numerical optimizations with the frozen physical executor.

The inherited runner owns scheduling, timing, simulation and replay. This
adapter binds the new factory and source closure and trims every arm's offline
RPC payload identically; no state-dependent numerical work leaves the timer.
"""
from pathlib import Path

from experiments.certificate_closed_loop import run as original
from . import _reuse

_engine = _reuse.load("run")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRECEDING_MANIFEST = original.HERE / "rental/data/registration.json"
EXCLUDED = {"report.py", "figure.py"}


def source_map():
    old = original.source_map()
    retained = original.read(PRECEDING_MANIFEST)
    if retained["sources"] != old:
        raise ValueError("Previous 661-source numerical closure changed")
    current = {str(path.relative_to(ROOT)): original.digest(path)
               for path in sorted(HERE.iterdir()) if path.is_file()
               and path.name not in EXCLUDED
               and (path.suffix in (".py", ".c", ".h") or path.name in ("protocol.md", "selection.json"))}
    if not current:
        raise ValueError("Missing additive numerical sources")
    return dict(sorted((old | _reuse.bindings()["sources"] | current).items()))


def payload(source):
    """Only controller inputs enter any worker; source evidence stays archived."""
    return {key: source[key] for key in ("state", "previous_controls", "elapsed_stages")}


class Worker(_engine.Worker):
    def request(self, source):
        return super().request(payload(source))


_original_write = _engine.write


def write(path, value):
    if Path(path).name == "registration.json" and value.get("role") == "strict_certification_closed_loop":
        value = value | {"study": "strict_latency", "engine_bindings": _reuse.bindings(),
                        "implementation_selection": original.read(HERE / "selection.json"),
                        "selection_scope": "No control-parameter retuning; implementation choice uses development-only measurements"}
    return _original_write(path, value)


_original_check_registration = _engine.check_registration


def check_registration(out):
    registration = _original_check_registration(out)
    if (registration.get("study") != "strict_latency"
            or registration.get("engine_bindings") != _reuse.bindings()
            or registration.get("implementation_selection") != original.read(HERE / "selection.json")):
        raise ValueError("Private engine routing or source binding changed")
    return registration


# Every adaptation is explicit. The underlying numerical executor and timer
# are inherited without replacement, including the original legacy verdict.
_engine.HERE = HERE
_engine.PRECEDING_MANIFEST = PRECEDING_MANIFEST
_engine.source_map = source_map
_engine.Worker = Worker
_engine.write = write
_engine.check_registration = check_registration


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    _engine.main()
