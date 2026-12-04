"""Predeclared supplementary replay; retain every legacy forecast verdict."""
from pathlib import Path
from . import _reuse

_engine = _reuse.load("supplemental")


def source_hashes():
    names = ("supplemental.py", "supplemental_queue.py", "_reuse.py")
    here = Path(__file__).resolve().parent
    return {str((here/name).relative_to(_engine.ROOT)): _engine.digest(here/name)
            for name in names} | _reuse.bindings()["sources"]


_engine.source_hashes = source_hashes
_engine.SCOPE = ("Predeclared supplementary finite-precision replay. The original accumulated Python-rollout verdict remains separate and immutable. "
                 "Native whole queues are checked bitwise, independent Python single steps use unchanged tolerances, and physical replay retains all original checks. "
                 "No solver, tolerance, timing or certificate change is made by this verifier.")


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    _engine.main()
