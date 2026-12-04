"""Offline certificate comparison on archived full local-model cost curves.

The preview uses the next free-prefix value. In the separable unconstrained
affine-quadratic model this value can be computed from the current endpoint
message and the next running *state* penalty before requesting next dynamics.
The archive supplies it only for retrospective evaluation. This program does not
measure runtime or implement an online planner.
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from decimal import Decimal, Inexact, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = Decimal


def check(value, message):
    if not value:
        raise ValueError(message)


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(curve, price):
    """Each curve entry gives its horizon, free-prefix value, and endpoint optimum."""
    check(curve and price >= 0, "Invalid domain")
    first, cap = curve[0][0], curve[-1][0]
    check([item[0] for item in curve] == list(range(first, cap + 1)), "Incomplete curve")
    check(all(0 <= a[1] <= b[1] for a, b in zip(curve, curve[1:])), "Nonmonotone prefix")
    optimal_t, _, optimum = min(curve, key=lambda item: item[2])
    suffix_optima = []
    tail = D("Infinity")
    for _, _, cost in reversed(curve):
        suffix_optima.append(tail)
        tail = min(tail, cost)
    suffix_optima.reverse()

    # Continue through the cap even after the first decision to check both
    # lower bounds at every possible interruption of the exhaustive scan.
    earliest = {}
    incumbent = D("Infinity")
    for i, (t, free, cost) in enumerate(curve):
        if cost < incumbent:
            incumbent, selected = cost, t
        if t == cap:
            break
        base = free + price * (t + 1)
        preview = curve[i+1][1] + price * (t + 1)
        check(base <= preview <= suffix_optima[i], f"Invalid suffix bound at t={t}")
        for key, lower in (("base", base), ("preview", preview)):
            if key not in earliest and lower >= incumbent:
                earliest[key] = t, selected, incumbent
    for key in ("base", "preview"):
        earliest.setdefault(key, (cap, selected, incumbent))
        check(earliest[key][1:] == (optimal_t, optimum), f"Wrong solution for {key}")
    old, new = earliest["base"][0], earliest["preview"][0]
    check(0 <= old - new <= 1, f"Unexpected preview savings at cap {cap}")
    return {"T_min":first, "N":cap, "w":str(price), "T_full":optimal_t,
            "T_base":earliest["base"][1], "T_preview":earliest["preview"][1],
            "J_full":str(optimum), "U_base_at_stop":str(earliest["base"][2]),
            "U_preview_at_stop":str(earliest["preview"][2]),
            "K_base":old, "K_preview":new, "stages_saved":old-new,
            "nonempty_suffix_bounds_checked":cap-first}


def guarded_binary64(curve, price):
    """Reproduce the original sum order and strict relative stopping guard."""
    full_t, _, optimum = min(curve, key=lambda row: row[2])
    incumbent = float("inf")
    selected = None
    stops = {}
    for i, (t, free, cost) in enumerate(curve):
        if cost < incumbent:
            incumbent, selected = cost, t
        if i == len(curve)-1:
            break
        for key, b in (("base", free), ("preview", curve[i+1][1])):
            lower = b + price * (t+1)
            margin = 1e-11 * max(1., abs(incumbent), abs(lower))
            if key not in stops and lower > incumbent + margin:
                stops[key] = t, selected
    for key in ("base", "preview"):
        stops.setdefault(key, (curve[-1][0], selected))
        check(stops[key][1] == full_t, "Binary64 preview or baseline changed the full-grid decision")
    base, preview = stops["base"][0], stops["preview"][0]
    check(0 <= base-preview <= 1, "Unexpected difference under the numeric guard")
    return {"guarded_T_full":full_t, "guarded_T_preview":stops["preview"][1],
            "guarded_K_base":base, "guarded_K_preview":preview}


def scaling(experiments):
    data = experiments / "scaling/data"
    models = defaultdict(list)
    for row in read_rows(data / "traces.csv.gz"):
        key = row["family"], row["n"], row["seed"]
        models[key].append((int(row["t"]), D(row["prefix"]), D(row["terminal"])))
    result = []
    for row in read_rows(data / "design.csv"):
        key = row["family"], row["n"], row["seed"]
        price = D(row["w"])
        cap = int(row["cap"])
        curve = [(t, b, b + t*price + end) for t, b, end in models[key] if t <= cap]
        record = compare(curve, price)
        fprice = float(price)
        fcurve = [(t, float(b), float(b) + t*fprice + float(end)) for t, b, end in models[key] if t <= cap]
        guarded = guarded_binary64(fcurve, fprice)
        check(record["N"] == cap and guarded["guarded_T_full"] == int(row["T_full"])
              and guarded["guarded_K_base"] == int(row["K_prefix"]), "Recorded run not reproduced")
        recorded_cost = next(cost for t, _, cost in curve if t == guarded["guarded_T_full"])
        record["logged_horizon_decimal_excess"] = str(recorded_cost-D(record["J_full"]))
        record.update(guarded)
        result.append(dict(suite="scaling", family=key[0], n=key[1], seed=key[2],
                           release_s="", logged_K=int(row["K_prefix"]), **record))
    return result


def robot(experiments, name):
    data = experiments / name / "data"
    summary = json.loads((data / "summary.json").read_text(), parse_float=D)
    price = summary["time_price"]
    rows = read_rows(data / "certificate.csv")
    if name == "inclined_flight":
        curve = [(int(r["t"]), D(r["free_prefix_cost"]), D(r["endpoint_cost"])) for r in rows]
        logged_t = summary["selected_certificate"]["T"]
        logged_k = summary["selected_certificate"]["K"]
    else:
        curve = []
        for r in rows:
            t = int(r["steps"])
            free = D(r["future_lower_bound"]) - (t+1)*price
            curve.append((t, free, D(r["candidate_cost"])))
        logged_t = summary["audit_selected_T"]
        logged_k = summary["audit_scanned"]
    result = compare(curve, price)
    result["logged_horizon_decimal_excess"] = str(next(v for t, _, v in curve if t == logged_t)
                                                  - D(result["J_full"]))
    result.update(guarded_binary64([(t, float(b), float(v)) for t,b,v in curve],float(price)))
    check(result["guarded_T_full"] == logged_t and result["guarded_K_base"] == logged_k,
          f"{name}: recorded run not reproduced")
    check(result["N"] == summary["horizon_cap"] and result["T_full"] == logged_t,
          f"{name}: archived horizon mismatch")
    return dict(suite=name, family="", n="", seed="", release_s=rows[0]["release_s"],
                logged_K=logged_k, **result)


def totals(rows):
    return dict(domains=len(rows), horizon_and_incumbent_matches=len(rows),
                saved_one=sum(r["stages_saved"] == 1 for r in rows),
                saved_zero=sum(r["stages_saved"] == 0 for r in rows),
                base_stages=sum(r["K_base"] for r in rows),
                preview_stages=sum(r["K_preview"] for r in rows),
                nonempty_suffix_bound_pairs_checked=sum(r["nonempty_suffix_bounds_checked"] for r in rows),
                base_stop_differs_from_logged_guard=sum(r["K_base"] != r["logged_K"] for r in rows),
                guarded_preview_saved_one=sum(r["guarded_K_base"] - r["guarded_K_preview"] == 1 for r in rows),
                binary64_full_horizon_differs_from_decimal=sum(r["T_full"] != r["guarded_T_full"] for r in rows),
                worst_decimal_excess_of_binary64_horizon=str(max(D(r["logged_horizon_decimal_excess"]) for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=ROOT/"experiments")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # All operands are finite decimal strings from the archived binary64 curves.
    # The trap makes any unintended rounding of those strings fail this check.
    with localcontext() as context:
        context.prec = 80
        context.traps[Inexact] = True
        grid = scaling(args.experiments)
        robots = [robot(args.experiments, task) for task in ("inclined_flight", "scout_return_course")]
    rows = grid + robots
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(arithmetic="exact decimal comparisons of archived binary64 cost output",
                  scaling=totals(grid), scaling_by_price={w:totals([r for r in grid if r["w"] == w])
                      for w in sorted({r["w"] for r in grid}, key=D)},
                  robot_local_models=robots)
    with (args.out / "preview_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "preview_results.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
