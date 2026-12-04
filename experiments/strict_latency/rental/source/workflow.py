"""Preserve original acquisition checks and run predeclared supplementary replay."""
from . import _reuse

_engine = _reuse.load("workflow")


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    _engine.main()
