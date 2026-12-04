"""Balanced, development-only lower-bound measurement on identical inputs."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
from statistics import median

import numpy as np

from experiments.strict_latency.interval_probe import case, signature
from experiments.strict_latency.interval_bounds import prepare
from .certificate import PairedBounds


def measure(generated, seed=942, repeats=20, passes=6):
    if min(repeats, passes) < 1 or passes % 2:
        raise ValueError("Use positive repetitions and an even pass count")
    reference = prepare(generated, variant="neighbors")
    paired = PairedBounds(reference, generated)
    original_gc = gc.isenabled(), gc.get_threshold()
    if not original_gc[0]:
        raise ValueError("Engineering probe uses ordinary GC")
    records = []
    for model, witness, _ in case(seed):
        bindings = [engine.bind(model) for engine in (reference, paired)]
        digest = hashlib.sha256()
        for field in model.__dataclass_fields__:
            digest.update(np.ascontiguousarray(getattr(model, field), dtype="<f8").tobytes())
        digest.update(np.ascontiguousarray(witness, dtype="<f8").tobytes())
        value = signature(bindings[0].lower(model, witness))
        observations = [[], []]
        for pass_id in range(passes):
            order = [0, 1] if pass_id % 2 == 0 else [1, 0]
            for index in order:
                lower = bindings[index].lower
                start = perf_counter_ns()
                for _ in range(repeats):
                    result = lower(model, witness)
                elapsed = perf_counter_ns() - start
                if signature(result) != value:
                    raise AssertionError("Cold development lower endpoint changed")
                observations[index].append(elapsed / repeats / 1000)
        records.append({
            "horizon": model.cap, "input_sha256": digest.hexdigest(),
            "return": value, "scalar_us": observations[0], "paired_us": observations[1],
            "median_us": dict(scalar=median(observations[0]), paired=median(observations[1])),
        })
    if original_gc != (gc.isenabled(), gc.get_threshold()):
        raise AssertionError("GC settings changed")
    return dict(scope="Fixed synthetic development models, local interval calls only",
                metadata=paired.metadata, seed=seed, calls_per_cell=repeats,
                passes=passes, arms_in_even_passes=["scalar", "paired"], records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.generated, repeats=args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
