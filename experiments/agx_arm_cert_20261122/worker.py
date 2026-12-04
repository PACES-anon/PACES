"""Original ARM worker with a preparation-only proposal and ARM certificate adapter."""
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
    declaration = binding()
    if args.binding:
        print(json.dumps(declaration, indent=2, sort_keys=True))
        return

    from experiments.onboard_hover_replay import worker as inherited
    inherited.install()
    from experiments.gc_lifetime_confirmation import factory, run
    variant = declaration["variant"]
    if variant == "reference":
        run._engine.worker()
        return

    original = factory.prior.make_controller

    def attach(mode, config, generated):
        if mode != "paces":
            raise ValueError("Only PACES may use an ARM certificate candidate")
        return kernels.install(original(mode, config, generated), generated, variant)

    factory.prior.make_controller = attach
    try:
        # Retain this exact code object for the inherited factory caller guard.
        run._engine.worker()
    finally:
        factory.prior.make_controller = original


if __name__ == "__main__":
    main()
