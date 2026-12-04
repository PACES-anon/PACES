"""Bind the independent whole-queue, local transition and physical replay checkers."""
from . import _reuse

_engine = _reuse.load("supplemental")


def source_hashes():
    files = [__file__, _reuse.HERE / "supplemental_queue.py", _reuse.HERE / "_reuse.py",
             _reuse.ORIGINAL / "supplemental_queue.py"]
    from pathlib import Path
    return _reuse.bindings()["sources"] | {
        str(Path(p).relative_to(_reuse.ROOT)): _engine.digest(p) for p in files}


_engine.source_hashes = source_hashes
_engine.SCOPE = ("Predeclared verification of bitwise native queues, independent single-step "
                 "transitions and complete physical execution. Preserve the original verdict.")


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    _engine.main()
