"""Rebuild all lateral-flight outcome tables and the vector figure from closed-loop logs."""

import argparse
import csv
import gzip
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..cross_task.report import summarize
from ..cross_task.tasks import LEVER, LIMIT_TOL, PAIR_LIMIT, PHYSICS_DT
from .design import HERE, cohorts

METHODS = ("legacy_atcs", "legacy_screen", "atcs", "screen")
ORDERS = ("primary", "reverse")
BUDGETS = (50, 100)


def aggregate(rows):
    cs = cohorts()
    actual = [(r["case_id"], r["method"], r["budget_ms"], r["order"]) for r in rows]
    expected = {
        (c.case_id, m, b, o)
        for cc in cs.values()
        for c in cc
        for m, b, o in itertools.product(METHODS, BUDGETS, ORDERS)
    }
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Incomplete or duplicate campaign")
    if [x[:3] for x in actual if x[3] == "primary"][::-1] != [
        x[:3] for x in actual if x[3] == "reverse"
    ]:
        raise ValueError("Order check failed")
    by_case = {c.case_id: (co, c) for co, cc in cs.items() for c in cc}
    for r in rows:
        co, c = by_case[r["case_id"]]
        if (r["cohort"], r["seed"], r["task"]) != (co, c.seed, c.task):
            raise ValueError("Pairing")
        if any(
            v["delivered"]
            and (v["elapsed_ns"] > r["budget_ms"] * 1e6 or v.get("inputs") is None)
            for v in r["logs"]
        ):
            raise ValueError("Non-timely installation")
    results = []
    for co, m, b, o in itertools.product(cs, METHODS, BUDGETS, ORDERS):
        group = [
            r
            for r in rows
            if (r["cohort"], r["method"], r["budget_ms"], r["order"]) == (co, m, b, o)
        ]
        for label, g in (
            [("all", group)]
            + [
                (s, [r for r in group if r["task"] == s])
                for s in ("rotor_brake", "rotor_intercept")
            ]
            + [
                (s, [r for r in group if by_case[r["case_id"]][1].direction == sign])
                for s, sign in (("left_start", -1), ("right_start", 1))
            ]
        ):
            out = summarize(g)
            submitted = [
                v for r in g for v in r["logs"] if v.get("elapsed_ns") is not None
            ]
            clock = sum(v["elapsed_ns"] <= b * 1e6 for v in submitted)
            out.update(
                clock_timely=clock,
                clock_fraction=clock / len(submitted) if submitted else None,
                installed_planned_fraction=out["installed"] / out["planned"],
                unreleased=out["planned"] - out["released"],
            )
            valid_times = [
                v["latency_ms"] for v in submitted if v.get("inputs") is not None
            ]
            out["p95_valid_ms"] = (
                float(np.quantile(valid_times, 0.95)) if valid_times else None
            )
            out["raw_outside_ticks"] = sum(r["raw_outside_ticks"] for r in g)
            out["raw_outside_fraction"] = (
                out["raw_outside_ticks"] / out["simulation_steps"]
            )
            for key in ("raw_peak_collective_excess_N", "raw_peak_moment_excess_Nm"):
                out[key] = max(r[key] for r in g)
            counts = Counter(ax for r in g for ax in r["first_state_axes"])
            out.update(
                {
                    f"first_{ax}": counts[ax]
                    for ax in ("x", "z", "pitch", "vx", "vz", "pitch_rate")
                }
            )
            results.append(
                dict(cohort=co, method=m, budget_ms=b, order=o, stratum=label, **out)
            )
    return results


def plot(data, rows, out):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "font.family": "DejaVu Sans",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#919CA6",
            "axes.labelcolor": "#283645",
            "text.color": "#283645",
            "xtick.color": "#465463",
            "ytick.color": "#465463",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
        }
    )
    colors = ("#7995A8", "#303954")
    fig, axs = plt.subplots(2, 2, figsize=(7.15, 4.3), constrained_layout=True)
    for ax in axs.flat:
        ax.grid(axis="y", color="#E7EBEE", linewidth=0.6)
        ax.set_axisbelow(True)
    summary = {
        (r["cohort"], r["method"], r["budget_ms"], r["order"]): r
        for r in data
        if r["stratum"] == "all"
    }
    # Whole original controller vs. revised, selected a priori: first right-start braking case.
    # Draw state traces if directly saved, otherwise reconstruct with measured dispatch times.
    from .runner import replay_trace_for_report

    for k, (m, style) in enumerate((("legacy_screen", "--"), ("screen", "-"))):
        row = next(
            r
            for r in rows
            if (r["case_id"], r["budget_ms"], r["order"], r["method"])
            == ("rotor_brake-01", 100, "primary", m)
        )
        trace = replay_trace_for_report(row)
        c = cohorts()["original"][0]
        states = np.vstack((c.x0, trace[:, :6]))
        t = np.arange(len(states)) * PHYSICS_DT
        for a, ix, limit in ((axs[0, 0], 2, 0.75), (axs[0, 1], 3, 2.8)):
            a.plot(t, states[:, ix], style, c=colors[k], lw=1.4)
            if ("pitch" if ix == 2 else "vx") in row["first_state_axes"]:
                a.plot(t[-1], states[-1, ix], marker="x", c=colors[k], ms=4)
    for a, limit, title, unit in (
        (axs[0, 0], 0.75, "a   Pitch during braking", "Pitch (rad)"),
        (axs[0, 1], 2.8, "b   Horizontal speed", "Velocity (m/s)"),
    ):
        a.axhline(limit, ls=":", c="#866B5C", lw=0.8)
        a.axhline(-limit, ls=":", c="#866B5C", lw=0.8)
        a.set(
            xlim=(-0.07, 6.08),
            ylim=(-1.13 * limit, 1.22 * limit),
            xlabel="Time (s)",
            ylabel=unit,
        )
        a.set_title(title, loc="left")
    axs[0, 0].legend(
        [Line2D([0], [0], c=colors[0], ls="--"), Line2D([0], [0], c=colors[1])],
        ["Previous controller", "Revised controller"],
        frameon=False,
        ncols=2,
        fontsize=6.5,
        loc="center right",
        bbox_to_anchor=(1.0, 0.72),
        handlelength=1.4,
        columnspacing=0.7,
    )
    for a, metric, factor, title, unit in (
        (axs[1, 0], "p95_ms", 1.0, "c   Closed-loop planning", "P95 latency (ms)"),
        (
            axs[1, 1],
            "installed_planned_fraction",
            100.0,
            "d   Useful deliveries",
            "Installed / scheduled (%)",
        ),
    ):
        a.set_title(title, loc="left")
        for i, (co, b) in enumerate(
            itertools.product(("original", "holdout"), BUDGETS)
        ):
            for o, marker in (("primary", "o"), ("reverse", "|")):
                xx = [i - 0.10, i + 0.10]
                yy = [summary[co, m, b, o][metric] * factor for m in ("atcs", "screen")]
                a.plot(xx, yy, c="#B8C2CB", lw=0.8, ls="-" if o == "primary" else ":")
                for x, y, color in zip(xx, yy, colors):
                    a.plot(
                        x,
                        y,
                        marker=marker,
                        c=color,
                        markersize=5 if o == "primary" else 6,
                        markeredgewidth=1.0,
                    )
        a.set(
            xticks=range(4),
            xticklabels=[
                "Original\n50 ms",
                "Original\n100 ms",
                "New\n50 ms",
                "New\n100 ms",
            ],
            ylabel=unit,
            xlim=(-0.4, 3.4),
        )
        if metric == "p95_ms":
            a.set_ylim(bottom=0)
        else:
            a.set_ylim(0, 105)
    axs[1, 0].legend(
        handles=[
            Line2D([0], [0], marker="o", ls="", color=c, label=l)
            for c, l in zip(colors, ("ATCS", "PACES"))
        ],
        frameon=False,
        ncols=2,
        loc="best",
        fontsize=7,
        handlelength=1,
        columnspacing=0.7,
    )
    axs[1, 1].legend(
        handles=[
            Line2D([0], [0], marker=mk, ls=ls, color="#637180", label=lab, lw=0.8)
            for mk, ls, lab in (("o", "-", "Primary"), ("|", ":", "Reverse"))
        ],
        frameon=False,
        ncols=2,
        loc="best",
        fontsize=7,
        handlelength=1.3,
        columnspacing=0.7,
    )
    fig.savefig(
        out / "lateral_flight.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(out / "lateral_flight.png", dpi=210)
    plt.close(fig)


def paper_table(data, out):
    """Primary table: no mixing of timing orders or terminal policies."""
    q = {
        (r["cohort"], r["method"], r["budget_ms"]): r
        for r in data
        if r["stratum"] == "all" and r["order"] == "primary"
    }
    labels = {"original": "Flight: original", "holdout": "Flight: new"}
    lines = [
        r"\begin{table}[t]\centering\footnotesize",
        r"\caption{ATCS $\to$ screened ATCS (identical terminal rule). Budget and P95 in ms. Valid deliveries out of 480 scheduled (640 on new flights). A single capture fraction applies to both searches. Primary timing order.}",
        r"\label{tab:cross-task}\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lrrrr@{}}\toprule",
        r"Task set & Budget & P95 & Delivered & Capture\\\midrule",
    ]

    def pair(a, b, fmt):
        return "$" + format(a, fmt) + r"\to" + format(b, fmt) + "$"

    def captures(a, p):
        n = int(a["runs"])
        x, y = int(a["success"]), int(p["success"])
        return f"{x}/{n}" if x == y else f"${x}/{n}" + r"\to" + f"{y}/{n}$"

    for co, b in itertools.product(("original", "holdout"), BUDGETS):
        a, p = [q[co, m, b] for m in ("atcs", "screen")]
        lines.append(
            " & ".join(
                [
                    labels[co] if b == 50 else "",
                    str(b),
                    pair(a["p95_ms"], p["p95_ms"], ".1f"),
                    pair(a["installed"], p["installed"], "d"),
                    captures(a, p),
                ]
            )
            + r"\\"
        )
    with (HERE.parent / "cross_task/data/summary.csv").open() as f:
        arms = {
            (r["method"], int(r["budget_ms"])): r
            for r in csv.DictReader(f)
            if r["task"] == "all" and r["robot"] == "arm" and r["order"] == "primary"
        }
    for b in BUDGETS:
        a, p = [arms[m, b] for m in ("atcs", "screen")]
        lines.append(
            " & ".join(
                [
                    "Arm" if b == 50 else "",
                    str(b),
                    pair(float(a["p95_ms"]), float(p["p95_ms"]), ".1f"),
                    pair(int(a["installed"]), int(p["installed"]), "d"),
                    captures(a, p),
                ]
            )
            + r"\\"
        )
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    (out / "paper_table.tex").write_text("\n".join(lines) + "\n")


def main(data, out):
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(data / "episodes.jsonl.gz", "rt") as f:
        rows = [json.loads(l) for l in f]
    with np.load(data / "waveforms.npz", allow_pickle=False) as waves:
        cached = {}
        for r in rows:
            key = r["trace_sha256"]
            if key not in cached:
                raw = waves[key][:, 6:8]
                summed = np.maximum(abs(raw.sum(axis=1)) - PAIR_LIMIT, 0)
                diff = np.maximum(abs(raw[:, 1] - raw[:, 0]) - PAIR_LIMIT, 0)
                outside = (
                    (summed > LIMIT_TOL)
                    | (diff > LIMIT_TOL)
                    | np.any(abs(raw) > PAIR_LIMIT + LIMIT_TOL, axis=1)
                )
                if (
                    np.count_nonzero(outside & ~np.r_[False, outside[:-1]])
                    != r["raw_events"]
                ):
                    raise ValueError(
                        "Waveform clipping events differ from episode metrics"
                    )
                cached[key] = {
                    "raw_outside_ticks": int(outside.sum()),
                    "raw_peak_collective_excess_N": 2 * float(summed.max()),
                    "raw_peak_moment_excess_Nm": 2 * LEVER * float(diff.max()),
                }
            r.update(cached[key])
    result = aggregate(rows)
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    focused = [r for r in result if r["stratum"] == "all"]
    (out / "summary.json").write_text(
        json.dumps(focused, indent=2, allow_nan=False) + "\n"
    )
    paper_table(result, out)
    plot(result, rows, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.data, a.out)
