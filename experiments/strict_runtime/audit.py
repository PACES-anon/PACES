"""Keep every interval, output and seed audit, including cold ordering in both PACES arms."""
from . import _reuse
from experiments.strict_latency.audit import cold_schedule

_prior = _reuse.load("audit", _reuse.PRIOR)
_core = _reuse.load("audit")
_original = _core.inspect_group


def inspect_group(row, sample, config, *, replay=True):
    result = _original(row, sample, config, replay=replay)
    checked = cold_schedule(row["outputs"]["previous_paces"], sample)
    result["previous_cold_schedule"] = checked
    result["checks"]["previous_paces_cold_schedule"] = checked["passed"]
    result["passed"] = all(result["checks"].values())
    return result


_core.inspect_group = inspect_group


def __getattr__(name):
    return getattr(_core, name)


if __name__ == "__main__":
    _core.main()
