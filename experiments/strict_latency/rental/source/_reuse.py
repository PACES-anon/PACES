"""Private, source-bound reuse of the frozen closed-loop measurement engine.

Each module receives its own globals and a new relative-import package. The
original module objects and files are never modified. Only the named wrapper
bindings in this package can change; their source hashes join registration.
"""
import hashlib
from pathlib import Path
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = HERE.parent / "certificate_closed_loop"
MODULES = ("run", "audit", "workflow", "supplemental", "supplemental_queue")


def bindings():
    return {
        "schema": 1,
        "source_package": "experiments.certificate_closed_loop",
        "relative_import_package": "experiments.strict_latency",
        "mechanism": "unchanged source compiled into private module globals",
        "sources": {str((ORIGINAL/(name+".py")).relative_to(ROOT)):
                    hashlib.sha256((ORIGINAL/(name+".py")).read_bytes()).hexdigest()
                    for name in MODULES},
        "audit_payload": ["state", "previous_controls", "elapsed_stages"],
        "audit_trace_arms": {"full": "full", "previous_paces": "combined", "paces": "combined"},
    }


def load(name):
    if name not in MODULES and name not in ("report", "figure"):
        raise ValueError("Undeclared inherited engine: " + str(name))
    alias = "experiments.strict_latency._inherited_" + name
    if alias in sys.modules:
        return sys.modules[alias]
    path = ORIGINAL/(name+".py")
    module = ModuleType(alias)
    module.__package__ = "experiments.strict_latency"
    module.__file__ = str(path)
    sys.modules[alias] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    except BaseException:
        del sys.modules[alias]
        raise
    return module
