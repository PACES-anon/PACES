"""Source-bound per-arm post-RPC cleanup, with the original numerical worker."""
import ast
import hashlib
from pathlib import Path

from experiments.strict_runtime.engineering import gc_lifetime
from . import _reuse


def source_identity():
    path = Path(gc_lifetime.__file__)
    return {str(path.relative_to(_reuse.ROOT)): gc_lifetime.digest(path)}


def source():
    path = _reuse.ORIGINAL / "run.py"
    if gc_lifetime.digest(path) != gc_lifetime.WORKER_SHA256:
        raise ValueError("Original worker source changed")
    text = path.read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "worker")
    text = ast.get_source_segment(text, node)
    if text.count(gc_lifetime.OLD) != 1 or text.count("locals()") != 2:
        raise ValueError("Unreviewed original cleanup")
    cleanup = ('        if mode == "previous_paces":\n'
               + "\n".join("    " + line for line in gc_lifetime.OLD.splitlines()) + "\n"
               + "        else:\n    " + gc_lifetime.NEW)
    return text.replace(gc_lifetime.OLD, cleanup)


def prepare(engine):
    namespace = dict(vars(engine))
    path = str(_reuse.ORIGINAL / "run.py") + "#arm-specific-reference-cleanup"
    exec(compile(source(), path, "exec"), namespace)
    return namespace["worker"]


def binding():
    return {
        "original_worker_sha256": gc_lifetime.WORKER_SHA256,
        "prepared_source_sha256": hashlib.sha256(source().encode()).hexdigest(),
        "engineering_sources": source_identity(),
        "explicit_clear_arms": ["full", "paces", "fixed_refined"],
        "original_cleanup_arms": ["previous_paces"],
        "request_timer": "experiments.first_tick.run.timed_request",
        "ordinary_gc": True,
    }
