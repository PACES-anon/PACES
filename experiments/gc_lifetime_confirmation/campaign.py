"""Conditional serial launch; never share the allocated CPU with another run."""
from . import _reuse, run

_engine = _reuse.load("campaign", _reuse.PRIOR)
_original_commands, _original_execute = _engine.commands, _engine.execute


def commands(root, directory, *, smoke=False):
    phases = _original_commands(root, directory, smoke=smoke)
    for _, command in phases:
        index = command.index("-m") + 1
        command[index] = __package__ + "." + command[index].rsplit(".", 1)[1]
    return phases


def execute(args):
    run.admission()
    return _original_execute(args)


_engine.commands, _engine.execute, _engine.__file__ = commands, execute, __file__

if __name__ == "__main__":
    _engine.main()
