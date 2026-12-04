"""Use the frozen strict_runtime numerical controllers in every confirmation arm."""
import sys
from experiments.strict_runtime import factory as prior

FACTORY = __name__ + ":make_controller"
MODES = prior.MODES
configuration = prior.configuration


def make_controller(mode, config, generated):
    from . import run, worker
    if mode not in MODES:
        raise ValueError("Unknown confirmation arm")
    caller = sys._getframe(1).f_code
    if caller != run._engine.worker.__code__:
        raise ValueError("Instantiate the confirmation through its registered native worker")
    active = prior.make_controller("paces" if mode == "previous_paces" else mode, config, generated)
    active.metadata.update(
        closed_loop_arm=mode, closed_loop_factory=FACTORY,
        runtime_reference_arm="strict_runtime.paces" if mode == "previous_paces" else mode,
        worker_reference_cleanup=worker.binding() | {"actual_arm": mode, "explicit_clear": mode != "previous_paces"},
    )
    return active
