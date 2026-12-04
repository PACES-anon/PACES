"""Secondary paired comparison of restricted sampled settling times."""
import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from math import comb
from pathlib import Path
from statistics import median


def two_sided_sign_probability(n, smaller):
    mass = sum(comb(n, i) for i in range(smaller + 1))
    return min(1.0, 2 * mass / 2**n)


def summarize(data, out):
    starts = json.loads(Path(__file__).with_name("starts.json").read_text())["heldout"]
    expected_starts = {(s["seed"], s["family"]) for s in starts}
    paired = defaultdict(dict)
    with (data / "settling.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            arm = r["mode"]
            if arm not in ("reference", "both"):
                continue
            key = (r["cohort"], int(r["budget_ms"]), int(r["seed"]), r["family"])
            if arm in paired[key]:
                raise ValueError(f"Duplicate settling time for {key}, {arm}")
            ticks = Decimal(r["restricted_time_s"]) * 5
            if ticks != int(ticks) or not 0 <= ticks <= 40:
                raise ValueError(f"Invalid 200 ms settling sample for {key}, {arm}")
            observed = r["settled_s"]
            if r["success"] == "False":
                valid = observed == "" and ticks == 40
            else:
                valid = r["success"] == "True" and observed != "" and Decimal(observed) * 5 == ticks
            if not valid:
                raise ValueError(f"Inconsistent observed/restricted endpoint for {key}, {arm}")
            paired[key][arm] = int(ticks)

    cohorts = {c for c, _, _, _ in paired}
    if cohorts not in ({"heldout"}, {"repeat"}):
        raise ValueError("Supply one complete primary or reverse-order repeat cohort")
    cohort = cohorts.pop()
    budgets = (20, 50, 100) if cohort == "heldout" else (20,)
    expected = {(cohort, b, s, side) for b in budgets for s, side in expected_starts}
    if set(paired) != expected or any(set(arms) != {"reference", "both"} for arms in paired.values()):
        raise ValueError("Settling times do not match the frozen budget, seed, side and arm pairs")

    rows = []
    for budget in budgets:
        savings = sorted(arms["reference"] - arms["both"] for (_, b, _, _), arms in paired.items()
                         if b == budget)
        n = len(savings)
        earlier = sum(v > 0 for v in savings)
        later = sum(v < 0 for v in savings)
        # Invert the symmetric binomial tails for order statistics k and n + 1 - k.
        k = max(i for i in range(1, n // 2 + 1) if two_sided_sign_probability(n, i - 1) <= 0.05)
        rows.append(dict(cohort=cohort, budget_ms=budget, reference="reference", comparison="both",
                         starts=n, earlier=earlier, tied=n - earlier - later, later=later,
                         median_saving_s=median(savings) / 5, lower_s=savings[k - 1] / 5,
                         upper_s=savings[-k] / 5, lower_rank=k, upper_rank=n + 1 - k,
                         iid_coverage=1 - two_sided_sign_probability(n, k - 1),
                         sign_p_unadjusted=two_sided_sign_probability(earlier + later, min(earlier, later))))
    out.mkdir(exist_ok=True, parents=True)
    with (out / "paired_settling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.data, args.out)
