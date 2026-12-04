"""Use the archived Orange Pi fixed-N=30 SQP worker in the feedback experiment."""

import json
from pathlib import Path


def verify_metadata(metadata):
    reference = json.loads(Path(__file__).with_name("expected_fixed.json").read_text())
    for path, expected in reference["fields"].items():
        actual = metadata
        for key in path.split("."):
            if not isinstance(actual, dict) or key not in actual:
                raise ValueError(f"Missing fixed-SQP setup field: {path}")
            actual = actual[key]
        if actual != expected:
            raise ValueError(f"Fixed-SQP setup differs from its Orange Pi reference: {path}")


def make_worker(spec, config, generated, hop, specs):
    from experiments.onboard_three_arm.replay import Worker

    worker = Worker(spec, "fixed_refined", config, generated, hop, specs)
    try:
        verify_metadata(worker.metadata)
    except BaseException:
        worker.close()
        raise
    return worker
