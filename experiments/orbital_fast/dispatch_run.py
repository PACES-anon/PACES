"""Validate shared fresh-command dispatch on the existing 24 orbital streams.

Only execution changes: a newly delivered queue requests its first nominal
input directly, while an older queue retains the frozen Eq. 4 feedback. The
nominal LP, both search algorithms, actual planning timer, applied-input clip,
raw-input accounting and strict success criterion remain in the frozen runner.
These streams were previously observed and are not an independent holdout for
the dispatch-policy change. No delayed recursive-feasibility theorem is claimed.
"""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import design, run

METHODS = ("atcs", "screen")
EXECUTION_POLICY = "fresh_nominal"


def policy_metadata(case_limit=None):
    """Record the execution intervention separately from the search comparison."""
    cases = design.cases("all")[:case_limit]
    return {
        "execution_policy": EXECUTION_POLICY,
        "execution_policy_description": (
            "A freshly delivered queue requests nominal v0; an older queue uses "
            "the unchanged Eq. 4 feedback. Both methods use this same executor."
        ),
        "validation_role": (
            "Previously observed validation streams; not an independent holdout "
            "for the dispatch-policy change."
        ),
        "execution_policy_limits": (
            "The LP, objective, constraints, tolerances and strict success metric "
            "are unchanged. No delay-robust recursive-feasibility guarantee is claimed."
        ),
        "latency_is_injected": False,
        "full_campaign_expected_episodes": 192,
        "selected_expected_episodes": len(cases)
        * len(METHODS)
        * len(run.BUDGETS)
        * len(run.ORDERS),
        "validation_case_ids": [case.case_id for case in cases],
    }


@contextmanager
def dispatch_context():
    """Scope dispatch and provenance bindings; use sequentially, not in threads.

    Delegation captures the functions present on entry rather than module-global
    aliases. Nested use is safe and every exit, including exceptions, restores
    exactly those prior bindings. Planning/timing functions are never rebound.
    """
    original_command = run.command
    original_sources = run.sources

    def command(model, queue, slot, state, offset_s=0.0):
        if queue is not None and slot == queue["slot"]:
            return np.asarray(queue["inputs"][0], dtype=float), EXECUTION_POLICY
        return original_command(model, queue, slot, state, offset_s)

    def sources():
        result = dict(original_sources())
        path = Path(__file__).resolve()
        root = path.parents[2]
        result[str(path.relative_to(root))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        return result

    run.command = command
    run.sources = sources
    try:
        yield
    finally:
        run.command = original_command
        run.sources = original_sources


def measure(folder, allocation=None, cpu=None, case_limit=None):
    """Measure native ATCS/PACES with real delays and the shared fresh executor."""
    folder = Path(folder)
    if case_limit is not None and not 1 <= case_limit <= len(design.cases("all")):
        raise ValueError("case_limit must select 1 through 24 validation streams")
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use an empty dispatch-validation output folder")
    folder.mkdir(parents=True, exist_ok=True)
    metadata = policy_metadata(case_limit)
    run.write_json(folder / "execution_policy.json", metadata)
    with dispatch_context():
        try:
            run.measure(
                folder,
                allocation=allocation,
                cpu=cpu,
                case_limit=case_limit,
                cohort="all",
                methods=METHODS,
            )
        finally:
            # The sidecar already records this intervention before measurement.
            # Add the same fields to any protocol emitted by the frozen runner.
            path = folder / "protocol.json"
            if path.exists():
                protocol = json.loads(path.read_text())
                protocol.update(metadata)
                run.write_json(path, protocol)


def verify(folder, allow_source_mismatch=False):
    """Replay all physical quantities with the recorded execution policy."""
    folder = Path(folder)
    protocol = json.loads((folder / "protocol.json").read_text())
    if protocol.get("execution_policy") != EXECUTION_POLICY:
        raise ValueError("This replay requires a fresh_nominal dispatch dataset")
    if tuple(protocol.get("methods", ())) != METHODS:
        raise ValueError(
            "Dispatch validation requires the common native ATCS/PACES backend"
        )
    with dispatch_context():
        result = run.replay(folder, allow_source_mismatch)
    if result["episodes"] != protocol.get("selected_expected_episodes"):
        raise ValueError("Dispatch replay does not contain the declared episode count")
    result["execution_policy"] = EXECUTION_POLICY
    result["validation_role"] = policy_metadata()["validation_role"]
    run.write_json(folder / "replay.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify", "replay"))
    parser.add_argument("--data", "--out", type=Path, required=True)
    parser.add_argument("--allocation", type=Path)
    parser.add_argument("--cpu", type=int)
    parser.add_argument(
        "--case-limit", type=int, help="Development subset; omit for 192 episodes"
    )
    parser.add_argument("--allow-source-mismatch", action="store_true")
    args = parser.parse_args()
    if args.action == "measure":
        measure(args.data, args.allocation, args.cpu, args.case_limit)
    else:
        print(json.dumps(verify(args.data, args.allow_source_mismatch)))


if __name__ == "__main__":
    main()
