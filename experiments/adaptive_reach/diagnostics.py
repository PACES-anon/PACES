"""Classify closed-loop failures and separately score physical docking from the raw archive."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re


WHEEL_LIMIT = .75
TERMINAL_LIMITS = {"position_m": .12, "heading_rad": .15, "speed_mps": .15, "yaw_rate_radps": .15}
NUMERICAL = re.compile(r"ArithmeticError\('.+?, horizon \d+: constraint violation ([\d.e+\-]+)'\)")


def diagnose(data):
    raw = data / "episodes.jsonl.gz"
    expected = json.loads((data / "protocol.json").read_text())["archive_sha256"]
    if hashlib.sha256(raw.read_bytes()).hexdigest() != expected:
        raise ValueError("Episode archive digest differs from the measurement manifest")
    groups = defaultdict(Counter)
    classifications = []
    residuals = []
    errored_speeds = []
    with gzip.open(raw, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            counts = groups[(row["budget_ms"], row["mode"])]
            counts["episodes"] += 1
            counts["requests"] += len(row["plans"])
            errors = 0
            for p in row["plans"]:
                if p["status"] != "error":
                    continue
                errors += 1
                speed = max(abs(v) for v in p["observation"][3:5])
                overspeed = speed > WHEEL_LIMIT
                errored_speeds.append(speed)
                reason = p["error"]
                match = NUMERICAL.fullmatch(reason)
                residual = None
                if match:
                    kind = "reintegration_residual"
                    residual = float(match[1])
                    if not math.isfinite(residual) or residual <= 0:
                        raise ValueError(f"Invalid residual in {reason}")
                    residuals.append(residual)
                elif reason == "ValueError('Initial wheel speeds are outside the hard speed limits')":
                    kind = "initial_speed_guard"
                    if not overspeed:
                        raise ValueError("Speed guard fired with no observed overspeed")
                else:
                    kind = "other"
                counts[kind] += 1
                counts["error_with_overspeed"] += overspeed
                classifications.append(dict(seed=row["seed"], mode=row["mode"], budget_ms=row["budget_ms"],
                                            cycle=p["cycle"], kind=kind, observed_wheel_speed_max_mps=speed,
                                            observed_overspeed=overspeed, residual=residual, message=reason))
            terminal = all(abs(row["ending"][k]) <= lim for k, lim in TERMINAL_LIMITS.items())
            counts["position_ok"] += abs(row["ending"]["position_m"]) <= TERMINAL_LIMITS["position_m"]
            counts["error_requests"] += errors
            counts["episodes_with_error"] += errors > 0
            counts["terminal_ok"] += terminal
            counts["terminal_ok_with_error"] += terminal and errors > 0
            if bool(row["success"]) != (terminal and errors == 0):
                raise ValueError(f"Archived success differs for {row['seed']}, {row['mode']}")
            counts["strict_success"] += row["success"]
    methods = ("full", "paces", "always", "adaptive")
    keys = ("episodes", "requests", "error_requests", "error_with_overspeed", "initial_speed_guard",
            "reintegration_residual", "other", "position_ok", "terminal_ok", "episodes_with_error",
            "terminal_ok_with_error", "strict_success")
    rows = [dict(budget_ms=b, mode=m) | {k: groups[b, m][k] for k in keys}
            for b, m in sorted(groups, key=lambda entry: (entry[0], methods.index(entry[1])))]
    totals = {k: sum(row[k] for row in rows) for k in keys}
    totals["reintegration_with_overspeed"] = sum(r["kind"] == "reintegration_residual" and r["observed_overspeed"]
                                                for r in classifications)
    totals["reintegration_within_limit"] = totals["reintegration_residual"] - totals["reintegration_with_overspeed"]
    return dict(archive_sha256=expected, wheel_limit_mps=WHEEL_LIMIT, physical_end_limits=TERMINAL_LIMITS,
                totals=totals, error_residual_min=min(residuals, default=None),
                error_residual_max=max(residuals, default=None), error_speed_max_mps=max(errored_speeds, default=None),
                by_budget_and_method=rows, error_events=classifications)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
