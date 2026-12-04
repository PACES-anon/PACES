"""Use the published strict PACES as the comparator and the same SQP adapter across new arms."""
from experiments.strict_latency import factory as prior

FACTORY = __name__ + ":make_controller"
MODES = prior.MODES
configuration = prior.configuration
COLD_ORDERING_ENABLED = True


def make_controller(mode, config, generated):
    if mode not in MODES:
        raise ValueError(f"Unknown controller {mode}")
    active = prior.make_controller("paces" if mode == "previous_paces" else mode, config, generated)
    if mode != "previous_paces":
        from . import sqp
        sqp.install(active, generated)
    if mode in ("paces", "full"):
        from . import certificate
        certificate.install(active, generated)
    if mode == "paces":
        from . import bootstrap
        bootstrap.install(active)
    active.metadata.update(closed_loop_arm=mode, closed_loop_factory=FACTORY,
                           runtime_reference_arm="strict_latency.paces" if mode == "previous_paces" else mode)
    return active
