"""Three-arm entry point for the unchanged registered native ARM worker.

The historical worker already supports ``fixed_refined`` and applies the same
explicit post-reply cleanup to Full, PACES and fixed SQP.  No planner, timer,
queue validator, history restoration or fallback is replaced here.
"""
from experiments.onboard_hover_replay import worker as inherited


def binding():
    return {
        "arm_entry_source_sha256": inherited.digest(__file__),
        "native_adapter": inherited.binding(),
        "arms": ["full", "paces", "fixed_refined"],
        "fixed_horizon": 30,
        "worker": "experiments.gc_lifetime_confirmation.run._engine.worker",
        "scope": "Unchanged historical three-arm factory and timer; fixed_refined skips candidate search by definition, with the same SQP/GN options and queue validation",
    }


def main():
    inherited.install()
    from experiments.gc_lifetime_confirmation import run
    run._engine.worker()


if __name__ == "__main__":
    main()
