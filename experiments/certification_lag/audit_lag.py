"""Exact rational arithmetic on archived decimal stage values, independent of solver code.

python audit_lag.py --data /path/to/experiments/scaling/data --out /path/to/results
"""
import argparse
import csv
from fractions import Fraction
import gzip
import json
from math import ceil, floor
from pathlib import Path


def quartile(values, p):
    a = sorted(values)
    index = (len(a) - 1) * p
    lo, hi = floor(index), ceil(index)
    return (a[lo] if lo == hi else (hi - index) * a[lo] + (index - lo) * a[hi])


def stats(rows):
    out = {"count": len(rows), "ceil_bound_equal": sum(x["lag"] == x["upper"] for x in rows),
           "positive_lag": sum(x["lag"] > 0 for x in rows),
           "Tstar_equals_cap": sum(x["Tstar"] == x["N"] for x in rows),
           "certificate_at_or_before_cap": sum(x["cert"] for x in rows),
           "strictly_shorter_than_trivial_cap": sum(x["upper"] < x["N"]-x["Tstar"] for x in rows),
           "equality_vs_logged_margin_K_disagree": sum(x["K"] != x["K_logged"] for x in rows)}
    for key in ("lag", "upper", "slack", "upper_uncapped"):
        data = [x[key] for x in rows]
        out[key] = {"min": min(data), "p25": quartile(data, 0.25), "median": quartile(data, 0.5),
                    "p75": quartile(data, 0.75), "p90": quartile(data, 0.9), "max": max(data)}
    return out


def audit(design, traces):
    out = []
    for row in design:
        w = Fraction(row["w"])
        if w <= 0:
            continue
        key = int(row["n"]), row["family"], int(row["seed"])
        cap = int(row["cap"])
        curve = [(t, b, q, b+w*t+q) for t, b, q in traces[key] if t <= cap]
        optimum = min(curve, key=lambda z: z[-1])
        T, b_star, q_star, J_star = optimum
        assert J_star - b_star - w*T == q_star >= 0
        incumbent = None
        K, cert = cap, False
        for t, b, _, J in curve:
            incumbent = J if incumbent is None else min(J, incumbent)
            if b + (t+1)*w >= incumbent:
                K, cert = t, True
                break
        upper_uncapped = max(0, ceil(q_star / w) - 1)
        upper = min(cap - T, upper_uncapped)
        lag = K - T
        assert T == int(row["T_full"]), "archived binary64 and rationalized trace minimizers differ"
        assert 0 <= lag <= upper
        out.append(dict(n=key[0], family=key[1], seed=key[2], N=cap, w=row["w"],
                        Tstar=T, K=K, cert=cert, K_logged=int(row["K_prefix"]), e_star=float(q_star),
                        lag=lag, upper=upper, upper_uncapped=upper_uncapped, slack=upper-lag))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with (args.data/"design.csv").open() as f:
        design = list(csv.DictReader(f))
    traces = {}
    with gzip.open(args.data/"traces.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            key = int(r["n"]), r["family"], int(r["seed"])
            b, q = Fraction(r["prefix"]), Fraction(r["terminal"])
            tr = traces.setdefault(key, [])
            assert min(b, q) >= 0 and (not tr or b >= tr[-1][1])
            tr.append((int(r["t"]), b, q))
    assert all([z[0] for z in tr] == list(range(5,501)) for tr in traces.values())
    rows = audit(design, traces)
    assert len(design) == 1152 and len(traces) == 72 and len(rows) == 864
    out = {"all": stats(rows), "positive_room": stats([r for r in rows if r["Tstar"] < r["N"]]),
           "by_price": {w: stats([r for r in rows if r["w"] == w]) for w in sorted({r["w"] for r in rows})},
           "max_lag_example": max(rows, key=lambda x: x["lag"]),
           "max_slack_example": max(rows, key=lambda x: x["slack"])}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"lag_cells.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (args.out/"lag_summary.json").write_text(json.dumps(out, indent=2)+"\n")


if __name__ == "__main__":
    main()
