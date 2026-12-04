"""The established native whole-queue and local-transition checker."""
from experiments.certificate_closed_loop import supplemental_queue as _engine


def __getattr__(name):
    return getattr(_engine, name)
