"""Re-solve recorded Go2 board inputs with Full, PACES and a direct-cost oracle.

Usage: python3 -B verify_plans.py RUN_OR_CAMPAIGN_DIRECTORY --out audit.json
Each run has requests.jsonl. Run verification outside the timed experiment.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from math import atan2, cos, isfinite, sin
from pathlib import Path

try:
    from . import plan as implementation
except ImportError:
    import plan as implementation


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ratio(pair):
    return Fraction(int(pair[0]), int(pair[1]))


def minimum_from_samples(minus, center, plus, lower, upper):
    # Recover a quadratic from direct evaluations at d=-1,0,1.
    curvature = plus + minus - 2 * center
    require(curvature > 0, "Nonpositive curvature")
    candidate = Fraction(minus - plus, 2 * curvature)
    d = min(upper, max(lower, candidate))
    return center + ((plus - minus) * d + curvature * d * d) / 2, d


def oracle(observation, t, previous):
    """Independent direct evaluation on the entire grid, using the shared path only."""
    x, y, yaw = observation[:3]
    ct, st = cos(yaw), sin(yaw)
    p = [round(1_000_000 * u) for u in previous]
    limits = [(max(Fraction(-v - u, 4), Fraction(-a, 20)),
               min(Fraction(v - u, 4), Fraction(a, 20)))
              for v, a, u in zip((650000, 350000, 1100000), (1200000, 900000, 2400000), p)]
    # Per axis track three possible command-increment tests. Integrate their
    # velocity, then evaluate their tracking costs without expanding an MPC
    # polynomial. Denominators of all three test points are equal.
    positions = [[0, 0, 0] for _ in range(3)]
    running = [[0, 0, 0] for _ in range(3)]
    full, prefix = {}, {}
    score_unit = (20 * 1_000_000) ** 2
    for j in range(1, 21):
        rx, ry, ryaw = implementation.reference(t + j * .05)
        dx, dy = rx-x, ry-y
        target = (dx*ct+dy*st, -dx*st+dy*ct, atan2(sin(ryaw-yaw), cos(ryaw-yaw)))
        horizon = j in (4, 6, 8, 10, 12, 16, 20)
        prefix_total, full_total = Fraction(0), Fraction(0)
        inc = []
        for i, w in enumerate((4, 4, 1)):
            term = []
            goal = 20 * round(1_000_000 * target[i])
            for idx, trial in enumerate((-1, 0, 1)):
                positions[i][idx] += p[i] + min(j, 4)*trial
                track = w*(positions[i][idx]-goal)**2
                running[i][idx] += track + (100*trial**2 if j <= 4 else 0)
                term.append(running[i][idx] + 12 * track)
            if horizon:
                best_prefix, _ = minimum_from_samples(*running[i], *limits[i])
                best_full, d = minimum_from_samples(*term, *limits[i])
                prefix_total += best_prefix
                full_total += best_full
                inc.append(d)
        if horizon:
            prefix[j] = prefix_total / score_unit
            objective = full_total / score_unit + Fraction(j, 2000)
            full[j] = (objective, inc)
    return p, full, prefix


def check_result(result, method, p, full, prefix):
    grid = [10] if method == "fixed" else sorted(full)
    winner = min(grid, key=lambda j: (full[j][0], j))
    objective, increments = full[winner]
    queue = [[float((u + min(step, 4)*d) / 1_000_000) for u, d in zip(p, increments)]
             for step in range(1, winner+1)]
    require(result["T"] == winner and result["J"] == float(objective)
            and ratio(result["objective_ratio"]) == objective and result["queue"] == queue,
            "Horizon, objective or complete body-velocity queue differs")
    costs = {int(j): cost for j, cost in result["candidate_costs"].items()}
    require(list(costs) == grid[:len(costs)] or sorted(costs) == grid[:len(costs)], "Scanned domain differs")
    require(bool(costs) and all(isfinite(c) and c == float(full[j][0]) for j,c in costs.items()),
            "A solved objective differs")
    skipped = grid[len(costs):]
    require(result["n_qp"] == result["solved"] == len(costs) and result["skipped"] == len(skipped),
            "QP work counters differ")
    last = max(costs)
    expected_aux = len(costs) - int(last == grid[-1]) if method == "paces" else 0
    require(result["n_aux"] == expected_aux, "Prefix certificate work differs")
    if skipped:
        c = result["certificate"]
        require(method == "paces" and c and c["prefix_T"] == last and c["first_skipped_T"] == skipped[0],
                "Invalid suffix certificate domain")
        L = prefix[last] + Fraction(skipped[0], 2000)
        require(ratio(c["upper_ratio"]) == objective and ratio(c["lower_ratio"]) == L and
                c["lower"] == float(L) and c["upper"] == float(objective)
                and c["prefix_min"] == float(prefix[last]), "Certificate endpoints differ")
        require(L > objective and all(L <= full[j][0] for j in skipped), "Certificate does not exclude the suffix")
    else:
        require(result["certificate"] is None, "Reported certificate without an excluded suffix")
    return len(queue)*3, len(skipped)


def audit_file(path):
    counts = Counter()
    states = Counter()
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for line_no, raw in enumerate(source, 1):
            digest.update(raw)
            row = json.loads(raw)
            counts["logged_requests"] += 1
            states[row["status"]] += 1
            if row.get("J") is None:
                require(row["status"] in ("busy", "error", "unfinished"), f"{path}:{line_no}: missing returned result")
                continue
            obs, prior = row["observation"], row["previous"]
            t = row["model_release_ns"] / 1_000_000_000
            try:
                p, full, prefix = oracle(obs, t, prior)
                all_steps, _ = check_result(implementation.plan("full", obs, t, prior), "full", p, full, prefix)
                screened = implementation.plan("paces", obs, t, prior)
                _, skipped = check_result(screened, "paces", p, full, prefix)
                commands, online_skips = check_result(row, row["method"], p, full, prefix)
            except (KeyError, ValueError, IndexError, TypeError) as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error
            counts.update(numerical_requests=1, compared_full_paces_queue_scalars=all_steps,
                          archived_queue_scalars=commands, archived_excluded_candidates=online_skips,
                          replayed_excluded_candidates=skipped, replayed_certificates=int(skipped>0),
                          archived_certificates=int(online_skips>0))
    return dict(path=str(path), sha256=digest.hexdigest(), counts=dict(counts), statuses=dict(states))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paths = [args.data] if args.data.is_file() else sorted(args.data.rglob("requests.jsonl"))
    require(bool(paths), "No request archives found")
    results = [audit_file(path) for path in paths]
    total = Counter()
    for r in results:
        total.update(r["counts"])
    require(total["numerical_requests"] > 0, "No numerical result was available for verification")
    report = dict(passed=True, files=results, total=dict(total),
                  plan_sha256=hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest(),
                  verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.out:
        with args.out.open("x") as dest:
            json.dump(report, dest, indent=2, sort_keys=True)
            dest.write("\n")
    print(json.dumps(dict(passed=True, total=dict(total), checked_archives=len(paths)), sort_keys=True))


if __name__ == "__main__":
    main()
