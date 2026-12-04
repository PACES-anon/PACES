"""Failure-inclusive Scout reporting and outcome-only fixed-horizon selection.

This module never calls a planner. The tuning rule consumes the complete
registered development grid and never reads request wall or CPU times.
"""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from .design import HORIZONS, cases, schedule


RULE = ("Maximize development successes; then minimize mean restricted settling "
        "time (8 s for failures); then mean execution cost with any incomplete "
        "episode penalized by infinity; then choose the smaller fixed horizon. "
        "No latency or test outcome enters selection.")
ENDPOINTS = ("position_m", "heading_rad", "speed_mps", "yaw_rate_radps")
EXCESSES = ("applied_command_excess", "max_wheel_speed_excess",
           "max_wheel_acceleration_excess")
KEYS = ("phase", "order", "budget_ms", "method")


def _finite(value, label, *, nonnegative=True):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"Expected numeric {label}")
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"Invalid {label}")
    return float(value)


def _mean(values):
    return math.fsum(values) / len(values) if values else None


def _quantile(values, fraction):
    """Linear quantile, including every supplied value and no tail filtering."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo = math.floor(index)
    hi = math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def _outcome(row):
    if type(row.get("success")) is not bool or type(row.get("completed")) is not bool:
        raise ValueError("success and completed must be Boolean")
    if row["success"] and not row["completed"]:
        raise ValueError("An incomplete episode cannot be successful")
    settled = row.get("settled_s")
    if settled is not None:
        settled = _finite(settled, "settled_s")
        if settled > 8.0:
            raise ValueError("Settlement must lie in the 8 s episode")
    if row["success"] and settled is None:
        raise ValueError("Successful episode lacks a settling time")
    restricted = settled if row["success"] else 8.0
    if _finite(row["restricted_settle_s"], "restricted_settle_s") != restricted:
        raise ValueError("Restricted settling does not retain failures at 8 s")
    cost = _finite(row["execution_cost"], "execution_cost")
    return restricted, cost


def select_horizon(rows, design):
    """Select only from all 24 x 58 prescribed zero-delivery-delay episodes."""
    rows = list(rows)
    development = {case["case_id"]: case for case in cases(design, "development")}
    expected = {(job["case_id"], job["horizon"]) for job in schedule(design, "development")}
    if len(rows) != 1392 or len(expected) != 1392:
        raise ValueError("Selection requires exactly 24 x 58 development episodes")
    seen, grouped = set(), defaultdict(list)
    for row in rows:
        key = (row.get("case_id"), row.get("horizon"))
        if type(row.get("horizon")) is not int or key not in expected or key in seen:
            raise ValueError("Duplicate, unregistered, or nondevelopment tuning episode")
        if (row.get("phase"), row.get("split"), row.get("method"),
                row.get("budget_ms"), row.get("order")) != (
                    "development", "development", "fixed", 0, "primary"):
            raise ValueError("Selection requires fixed-horizon immediate development only")
        original = development[row["case_id"]]
        for name in ("stratum", "distance", "side", "speed_mps"):
            if row.get(name) != original[name]:
                raise ValueError(f"Development stratum changed: {name}")
        _outcome(row)
        seen.add(key)
        grouped[row["horizon"]].append(row)
    if seen != expected:
        raise ValueError("Incomplete development horizon grid")

    frontier, scores = [], {}
    for horizon in HORIZONS:
        group = grouped[horizon]
        outcomes = [_outcome(row) for row in group]
        incomplete = sum(not row["completed"] for row in group)
        successes = sum(row["success"] for row in group)
        restricted = _mean([item[0] for item in outcomes])
        observed_cost = _mean([item[1] for item in outcomes])
        penalized_cost = math.inf if incomplete else observed_cost
        scores[horizon] = (-successes, restricted, penalized_cost, horizon)
        frontier.append(dict(
            horizon=horizon, episodes=len(group), successes=successes,
            incomplete=incomplete, mean_restricted_settle_s=restricted,
            mean_execution_cost=None if incomplete else observed_cost,
            execution_cost_penalized=bool(incomplete),
            mean_recorded_execution_cost=observed_cost,
        ))
    return dict(selected_horizon=min(scores, key=scores.get), rule=RULE,
                development_episodes=len(rows), development_cases=len(development),
                latency_used=False, test_outcomes_used=False, frontier=frontier)


def _episode(row):
    restricted, cost = _outcome(row)
    scheduled = row.get("scheduled_releases")
    if type(scheduled) is not int or scheduled <= 0:
        raise ValueError("Expected a positive scheduled-release denominator")
    plans = row["plans"]
    if len(plans) > scheduled:
        raise ValueError("More logged releases than scheduled")
    counts = dict(on_time=0, late=0, busy=0, error=0)
    wall, cpu = [], []
    seen = set()
    for plan in plans:
        cycle, status = plan.get("cycle"), plan.get("status")
        if (type(cycle) is not int or not 0 <= cycle < scheduled or cycle in seen
                or status not in counts):
            raise ValueError("Invalid or duplicate request record")
        seen.add(cycle)
        counts[status] += 1
        if status != "busy":
            wall.append(_finite(plan["wall_ns"], "wall_ns") / 1e6)
            cpu.append(_finite(plan["cpu_ns"], "cpu_ns") / 1e6)
    result = {key: row[key] for key in (*KEYS, "case_id", "split", "stratum",
                                      "distance", "side", "speed_mps", "horizon")}
    result.update(
        success=row["success"], completed=row["completed"],
        physics_failure=row.get("physics_failure"), settled_s=row.get("settled_s"),
        restricted_settle_s=restricted, execution_cost=cost,
        execution_cost_penalized=not row["completed"],
        scheduled_releases=scheduled, attempted_requests=len(wall),
        useful_deliveries=counts["on_time"],
        effective_delivery_rate=counts["on_time"] / scheduled,
        late=counts["late"], busy=counts["busy"], error=counts["error"],
        unreleased=scheduled-len(plans),
        latency_p50_ms=_quantile(wall, .5), latency_p95_ms=_quantile(wall, .95),
        latency_max_ms=max(wall, default=None),
        cpu_p50_ms=_quantile(cpu, .5), cpu_p95_ms=_quantile(cpu, .95),
    )
    # A nonfinite-physics exit may have no finite final value. Keep it null,
    # explicitly censored, rather than dropping its episode from the report.
    result["endpoint_censored"] = not row["completed"]
    for name in ENDPOINTS:
        value = row["ending"].get(name)
        if value is None and not row["completed"]:
            result[name] = None
        else:
            result[name] = _finite(value, name)
    for name in EXCESSES:
        result[name] = _finite(row[name], name)
    return result, wall, cpu


def _group(items):
    episodes = [item[0] for item in items]
    wall = [value for item in items for value in item[1]]
    cpu = [value for item in items for value in item[2]]
    complete = all(item["completed"] for item in episodes)
    scheduled = sum(item["scheduled_releases"] for item in episodes)
    deliveries = sum(item["useful_deliveries"] for item in episodes)
    result = dict(
        episodes=len(episodes), successes=sum(item["success"] for item in episodes),
        completed=sum(item["completed"] for item in episodes),
        incomplete=sum(not item["completed"] for item in episodes),
        success_rate=sum(item["success"] for item in episodes)/len(episodes),
        scheduled_releases=scheduled, attempted_requests=len(wall),
        useful_deliveries=deliveries, effective_delivery_rate=deliveries/scheduled,
        latency_p50_ms=_quantile(wall, .5), latency_p95_ms=_quantile(wall, .95),
        latency_max_ms=max(wall, default=None),
        cpu_p50_ms=_quantile(cpu, .5), cpu_p95_ms=_quantile(cpu, .95),
        mean_restricted_settle_s=_mean([item["restricted_settle_s"] for item in episodes]),
        mean_execution_cost=_mean([item["execution_cost"] for item in episodes]) if complete else None,
        execution_cost_penalized=not complete,
        mean_recorded_execution_cost=_mean([item["execution_cost"] for item in episodes]),
    )
    for name in ("late", "busy", "error", "unreleased"):
        result[name] = sum(item[name] for item in episodes)
    for name in ENDPOINTS:
        available = [item[name] for item in episodes if item[name] is not None]
        result[f"mean_{name}"] = _mean(available)
        result[f"observed_{name}_count"] = len(available)
    for name in EXCESSES:
        result[name] = max(item[name] for item in episodes)
    return result


def summarize(rows):
    """Report every episode and every attempted request, including failures."""
    grouped, stratified, per_episode = defaultdict(list), defaultdict(list), []
    seen = set()
    for row in rows:
        identity = tuple(row[name] for name in (*KEYS, "case_id", "horizon"))
        if identity in seen:
            raise ValueError("Duplicate episode in report")
        seen.add(identity)
        item = _episode(row)
        per_episode.append(item[0])
        key = tuple(row[name] for name in KEYS)
        grouped[key].append(item)
        for factor in ("stratum", "distance", "side", "speed_mps"):
            stratified[key + (factor, row[factor])].append(item)
    groups = [dict(zip(KEYS, key)) | _group(items) for key, items in sorted(grouped.items())]
    strata = [dict(zip(KEYS, key[:4])) | dict(factor=key[4], level=key[5]) | _group(items)
              for key, items in sorted(stratified.items(), key=lambda item: str(item[0]))]
    return dict(per_episode=per_episode, groups=groups, stratified=strata,
                scope="Actual latency includes all attempted requests; delivery uses all scheduled releases.",
                cost_policy="Any incomplete episode makes group failure-penalized cost null with a true flag; recorded partial costs remain diagnostic.")


def _csv(path, rows):
    with path.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def write_report(rows, out):
    report = summarize(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for filename, key in (("summary.csv", "groups"), ("per_episode.csv", "per_episode"),
                          ("stratified.csv", "stratified")):
        _csv(out / filename, report[key])
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    raise SystemExit(
        "Use python -m experiments.scout_fixed_mpc.run report with --design, "
        "--registration, --data and --out to enforce source, census, replay "
        "and same-input audit gates."
    )
