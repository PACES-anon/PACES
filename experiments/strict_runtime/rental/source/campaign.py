"""Use one pinned rental CPU and a fresh archive per run."""
from . import _reuse

_engine = _reuse.load("campaign", _reuse.PRIOR)
_original_commands = _engine.commands


def commands(root, directory, *, smoke=False):
    phases = _original_commands(root, directory, smoke=smoke)
    for _, command in phases:
        py_module = command.index("-m") + 1
        command[py_module] = __package__ + "." + command[py_module].rsplit(".", 1)[1]
    return phases


_engine.commands = commands
# The inherited launcher archives its own directory as the current source snapshot.
_engine.__file__ = __file__

if __name__ == "__main__":
    _engine.main()
