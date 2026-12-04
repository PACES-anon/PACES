"""Complete inherited experiment with gated, arm-specific worker cleanup."""
from pathlib import Path
from experiments.strict_runtime import run as prior
from experiments.strict_latency.run import payload
from . import _reuse, worker

_engine = _reuse.load("run")
HERE, ROOT = _reuse.HERE, _reuse.ROOT
BASE = HERE / "base_sources.json"
_original_write, _original_check, _original_run = _engine.write, _engine.check_registration, _engine.run


def base_sources():
    expected = prior.read(BASE)
    if len(expected) != 704 or prior.source_map() != expected:
        raise ValueError("Frozen strict_runtime 704-source closure differs")
    return expected


def source_map():
    local = {str(p.relative_to(ROOT)): prior.digest(p) for p in HERE.iterdir()
             if p.is_file() and p.name not in {"report.py", "figure.py", "README.md", "eligibility.json"}
             and (p.suffix in {".py", ".json"} or p.name == "protocol.md")}
    return dict(sorted((base_sources() | _reuse.bindings()["sources"] | local | worker.source_identity()).items()))


def admission():
    from . import gate
    return gate.load_admission(HERE / "eligibility.json")


class Worker(_engine.Worker):
    def request(self, source):
        return super().request(payload(source))


def write(path, value):
    if Path(path).name == "registration.json" and value.get("role") == "strict_certification_closed_loop":
        value = value | {"study": "gc_lifetime_confirmation", "engine_bindings": _reuse.bindings(),
                         "development_admission": admission(), "base_704_sha256": prior.digest(BASE),
                         "worker_reference_cleanup": worker.binding()}
    return _original_write(path, value)


def check_registration(out):
    record = _original_check(out)
    if (record.get("study") != "gc_lifetime_confirmation" or record.get("engine_bindings") != _reuse.bindings()
            or record.get("development_admission") != admission() or record.get("base_704_sha256") != prior.digest(BASE)
            or record.get("worker_reference_cleanup") != worker.binding()):
        raise ValueError("Confirmation source/admission/worker binding differs")
    return record


def run(args):
    admission()
    return _original_run(args)


_engine.HERE, _engine.PRECEDING_MANIFEST = HERE, BASE
_engine.Worker, _engine.source_map = Worker, source_map
_engine.write, _engine.check_registration, _engine.run = write, check_registration, run
_engine.worker = worker.prepare(_engine)


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    _engine.main()
