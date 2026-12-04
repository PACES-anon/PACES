"""Unchanged native queue and independent single-step replay checker."""
from . import _reuse

_engine = _reuse.load("supplemental_queue")


def __getattr__(name):
    return getattr(_engine, name)
