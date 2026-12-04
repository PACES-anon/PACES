"""Original ARM worker with a preparation-only, full-domain kernel adapter."""
import argparse
import json
import os

from . import kernels


def binding(variant=None):
    return kernels.binding(os.environ.get("PACES_AGX_VARIANT", "reference")
                           if variant is None else variant)


def source_paths():
    return kernels.source_paths()


def source_identity():
    return kernels.source_identity()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", action="store_true",
                        help="Print the source-bound declaration without native imports")
    args = parser.parse_args()
    declaration = binding()  # Reject undeclared variants before any native load.
    if args.binding:
        print(json.dumps(declaration, indent=2, sort_keys=True))
        return

    from experiments.onboard_hover_replay import worker as inherited
    inherited.install()
    from experiments.gc_lifetime_confirmation import factory, run
    variant = declaration["variant"]
    if variant == "reference":
        # Preserve the original factory, its caller guard, request code,
        # timer and arm-specific reference cleanup without an extra hook.
        run._engine.worker()
        return

    original = factory.prior.make_controller

    def attach(mode, config, generated):
        if mode != "paces":
            raise ValueError("Only PACES may use an AGX kernel candidate")
        controller = original(mode, config, generated)
        return kernels.install(controller, generated, variant)

    factory.prior.make_controller = attach
    try:
        # Call this exact function object: the inherited factory checks its
        # caller code. Reimplementing the worker would defeat that contract.
        run._engine.worker()
    finally:
        factory.prior.make_controller = original


if __name__ == "__main__":
    main()
