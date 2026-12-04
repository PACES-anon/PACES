"""Initialize the optional native return normalizer in the actual PACES process."""
from . import fast_normalize


def install(executing):
    from experiments.gc_lifetime_confirmation import factory

    if executing.__name__ != "__main__" or executing.__spec__.name != "optimizer.worker":
        raise RuntimeError("Native normalizer hook did not receive the running PACES worker")
    metadata = fast_normalize.install(executing)
    optimized = factory.prior.make_controller

    def make(mode, config, generated):
        if mode != "paces":
            raise ValueError("Only the PACES process can use the native result normalizer")
        controller = optimized(mode, config, generated)
        controller.metadata["opi_result_normalizer"] = dict(metadata, executing_module=executing.__spec__.name)
        return controller

    factory.prior.make_controller = make
