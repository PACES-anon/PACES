"""Horizon selection with a finite stage budget on a fixed local model."""

from dataclasses import dataclass
from operator import index

from .prefix_fast import search


@dataclass(frozen=True)
class BudgetedResult:
    horizon: int
    cost: float
    scanned: int
    lower_bound: float
    stop_reason: str

    @property
    def gap(self):
        """Upper bound on the incumbent's absolute suboptimality, up to roundoff."""
        return self.cost - self.lower_bound


def search_budgeted(x0, stages, min_horizon, max_horizon, time_price, stage_budget):
    """Read at most stage_budget stages from a model defined through max_horizon.

    The caller declares the original search domain. It must allow at least one
    candidate to be evaluated. Each item from stages may be generated on demand.
    The returned [lower_bound, cost] brackets the full-domain minimum in exact
    arithmetic. A stage budget counts model queries, not elapsed wall time.

    stop_reason identifies a reached boundary: 'domain_end' takes precedence
    over 'stage_budget' if they coincide. 'certificate' denotes an earlier stop.
    A certificate reached exactly on the budget still appears as 'stage_budget'
    with gap zero. The floating-point conventions are those of prefix_lqr.search.
    """
    first, last, budget = map(index, (min_horizon, max_horizon, stage_budget))
    if not 1 <= first <= last:
        raise ValueError("require 1 <= min_horizon <= max_horizon")
    if budget < first:
        raise ValueError("stage_budget must reach min_horizon to produce an incumbent")
    limit = min(budget, last)
    source = iter(stages)

    def requested_stages():
        for t in range(1, limit + 1):
            try:
                stage = next(source)
            except StopIteration:
                raise ValueError(f"missing model stage {t} in the declared domain") from None
            yield stage

    scan = search(x0, requested_stages(), first, time_price, stopping="prefix")
    if scan.scanned == last:
        lower, reason = scan.cost, "domain_end"
    else:
        lower = min(scan.cost, scan.future_lower_bound)
        reason = "stage_budget" if scan.scanned == limit else "certificate"
    return BudgetedResult(scan.horizon, scan.cost, scan.scanned, lower, reason)
