"""Run the measured executor and its verifiers in this study's import namespace."""
import hashlib
from pathlib import Path
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = HERE.parent / "certificate_closed_loop"
PRIOR = HERE.parent / "strict_latency"
LAYERS = {
    ORIGINAL: ("run", "audit", "supplemental", "workflow", "report", "figure"),
    PRIOR: ("audit", "development", "campaign", "report"),
}


def bindings():
    return {"package": __package__, "sources": {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder, names in LAYERS.items() for name in names
        for p in (folder / (name + ".py"),)}}


def load(name, folder=ORIGINAL):
    if name not in LAYERS[folder]:
        raise ValueError(f"Undeclared measurement module {folder.name}/{name}")
    alias = f"{__package__}._{folder.name}_{name}"
    if alias in sys.modules:
        return sys.modules[alias]
    path = folder / (name + ".py")
    module = ModuleType(alias)
    module.__package__ = __package__
    module.__file__ = str(path)
    sys.modules[alias] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), vars(module))
    except BaseException:
        del sys.modules[alias]
        raise
    return module
