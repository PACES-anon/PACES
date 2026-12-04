"""Reuse predeclared complete native queue and physical replay gates."""
from . import _reuse
_engine = _reuse.load("supplemental", _reuse.RUNTIME)


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    _engine._engine.main()
