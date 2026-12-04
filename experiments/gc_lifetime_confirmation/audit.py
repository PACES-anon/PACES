"""All original strict trace, complete-output, seed and physical-queue checks."""
from experiments.strict_latency.audit import cold_schedule
from . import _reuse

_engine = _reuse.load("audit")
_engine.TRACE_ARMS = {"full": "full", "previous_paces": "combined", "paces": "combined"}
_engine.RULE |= {"source": "All 48 cleanup-confirmation PACES immediate source episodes",
                "worker_difference": "post-RPC reference lifetime only; numerical factories and complete timer inherited"}
_original_inspect = _engine.inspect_group


def inspect_group(row, sample, config, *, replay=True):
    result = _original_inspect(row, sample, config, replay=replay)
    for arm in ("paces", "previous_paces"):
        checked = cold_schedule(row["outputs"][arm], sample)
        result[arm + "_cold_schedule"] = checked
        result["checks"][arm + "_cold_schedule"] = checked["passed"]
    result["passed"] = all(result["checks"].values())
    return result


_engine.inspect_group = inspect_group


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    _engine.main()
