"""Load declared, hash-bound measurement code into this isolated namespace."""
import hashlib
from pathlib import Path
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = HERE.parent / "certificate_closed_loop"
PRIOR = HERE.parent / "strict_latency"
RUNTIME = HERE.parent / "strict_runtime"
LAYERS = {
    ORIGINAL: ("run", "audit", "supplemental", "workflow", "report", "figure"),
    PRIOR: ("campaign", "report"),
    RUNTIME: ("report", "figure", "supplemental"),
}


def bindings():
    return {"package": __package__, "sources": {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder, names in LAYERS.items() for name in names
        for path in (folder / (name + ".py"),)}}


def load(name, folder=ORIGINAL):
    if name not in LAYERS[folder]:
        raise ValueError("Undeclared inherited module")
    alias = f"{__package__}._{folder.name}_{name}"
    if alias in sys.modules:
        return sys.modules[alias]
    path = folder / (name + ".py")
    module = ModuleType(alias)
    module.__package__, module.__file__ = __package__, str(path)
    sys.modules[alias] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), vars(module))
    except BaseException:
        del sys.modules[alias]
        raise
    return module
