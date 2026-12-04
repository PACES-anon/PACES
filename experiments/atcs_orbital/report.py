"""Regenerate orbital rendezvous summaries and vector plots from measured logs."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from . import design

COLORS = {"atcs": "#7D98AC", "screen": "#313B5A"}
LABELS = {"atcs": "ATCS", "screen": "ATCS + PACES"}


def read(folder):
    with gzip.open(folder / "episodes.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def summarize(rows):
    result = []
    keys = sorted({(r["order"], r["budget_ms"], r["method"]) for r in rows})
    for order, budget, method in keys:
        group = [
            r
            for r in rows
            if (r["order"], r["budget_ms"], r["method"]) == (order, budget, method)
        ]
        logs = [q for r in group for q in r["logs"]]
        submitted = [q for q in logs if q.get("elapsed_ns") is not None]
        latency = np.array([q["elapsed_ns"] / 1e6 for q in submitted])
        valid = [q for q in submitted if q.get("inputs") is not None]
        installed = sum(bool(q["delivered"]) for q in logs)
        status = [q["status"] for q in logs]
        result.append(
            {
                "order": order,
                "budget_ms": budget,
                "method": method,
                "episodes": len(group),
                "success": sum(r["success"] for r in group),
                "completed": sum(r["terminal"] == "completed" for r in group),
                "terminal_members": sum(r["terminal_set_member"] for r in group),
                "released": len(logs),
                "submitted": len(submitted),
                "valid": len(valid),
                "installed": installed,
                "useful_fraction": installed / len(logs),
                "p50_ms": float(np.median(latency)),
                "p95_ms": float(np.quantile(latency, 0.95)),
                "p99_ms": float(np.quantile(latency, 0.99)),
                "max_ms": float(max(latency)),
                "lp_solves": sum(q.get("solved_lps", 0) for q in submitted),
                "late": status.count("late"),
                "infeasible": status.count("infeasible"),
                "busy": status.count("busy"),
                "search_limit": status.count("search_limit"),
                "c1": sum(q.get("branch") == "C1" for q in valid),
                "c2": sum(q.get("branch") == "C2" for q in valid),
                "state_violations": sum(r["state_violating_samples"] for r in group),
                "raw_input_violations": sum(
                    r["input_violating_segments"] for r in group
                ),
                "applied_input_violations": sum(
                    r["applied_input_violating_segments"] for r in group
                ),
                "median_position_error_m": float(
                    np.median([r["terminal_position_error_m"] for r in group])
                ),
                "max_position_error_m": float(
                    max(r["terminal_position_error_m"] for r in group)
                ),
                "median_velocity_error_m_s": float(
                    np.median([r["terminal_velocity_error_m_s"] for r in group])
                ),
                "median_duration_s": float(np.median([r["duration_s"] for r in group])),
            }
        )
    return result


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style():
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "font.family": "DejaVu Sans",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "text.color": "#293746",
            "axes.labelcolor": "#293746",
            "axes.edgecolor": "#A2ADB7",
            "xtick.color": "#4A5866",
            "ytick.color": "#4A5866",
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
        }
    )


def metrics_axes(axes, summary):
    from matplotlib.lines import Line2D

    table = {(r["order"], r["budget_ms"], r["method"]): r for r in summary}
    for ax, field, factor, title, ylabel in (
        (axes[0], "p95_ms", 1, "Planning latency", "P95 (ms)"),
        (
            axes[1],
            "useful_fraction",
            100,
            "Useful deliveries",
            "Installed / released (%)",
        ),
    ):
        for i, budget in enumerate((50, 100)):
            for order, marker, delta in (
                ("primary", "o", -0.025),
                ("reverse", "|", 0.025),
            ):
                vals = [
                    table[order, budget, m][field] * factor for m in ("atcs", "screen")
                ]
                xx = [i - 0.12 + delta, i + 0.12 + delta]
                ax.plot(
                    xx,
                    vals,
                    c="#BDC7D0",
                    lw=0.8,
                    ls="-" if order == "primary" else ":",
                    zorder=1,
                )
                for x, y, method in zip(xx, vals, ("atcs", "screen")):
                    ax.plot(
                        x,
                        y,
                        marker=marker,
                        color=COLORS[method],
                        ms=5,
                        mew=1.2,
                        ls="",
                        zorder=2,
                    )
        ax.set(
            xticks=[0, 1],
            xticklabels=["50 ms", "100 ms"],
            xlim=(-0.42, 1.42),
            ylabel=ylabel,
            xlabel="Compute budget",
        )
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1.13 * max(r[field] * factor for r in summary) + 1)
        if field == "useful_fraction":
            ax.set_ylim(-4, 105)
        ax.grid(axis="y", color="#E9EDF0", lw=0.6)
        ax.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", color=COLORS[m], lw=1, label=LABELS[m], ms=4)
        for m in ("atcs", "screen")
    ]
    return handles


def candidate_axis(ax, immediate):
    for method, line in (("atcs", "--"), ("screen", "-")):
        group = [r for r in immediate if r["method"] == method]
        slots = range(max(len(r["logs"]) for r in group))
        medians = [
            np.median([r["logs"][s]["solved_lps"] for r in group if len(r["logs"]) > s])
            for s in slots
        ]
        ax.plot(list(slots), medians, color=COLORS[method], ls=line, lw=1.2)
    ax.set(xlabel="Replan index", ylabel="LPs solved", xticks=[0, 5, 10], ylim=(-1, 45))
    ax.grid(axis="y", color="#E9EDF0", lw=0.6)
    ax.set_axisbelow(True)


def figures(rows, summary, immediate, out):
    style()
    import matplotlib.pyplot as plt

    # Small paper panel; numerical units and method legends appear only once.
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.75), layout="constrained")
    handles = metrics_axes(axes, summary)
    axes[1].clear()
    candidate_axis(axes[1], immediate)
    for i, ax in enumerate(axes):
        ax.set_title(f"({'ab'[i]})", loc="left", fontsize=7.5)
    fig.legend(
        handles=handles, loc="outside upper center", ncols=2, frameon=False, fontsize=7
    )
    fig.savefig(
        out / "orbital_compact.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(out / "orbital_compact.png", dpi=250)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.8), layout="constrained")
    ax = axes[0, 0]
    first = design.cases()[0].case_id
    src = immediate if immediate else rows
    for method, line in (("atcs", "--"), ("screen", "-")):
        trace = next(r for r in src if r["case_id"] == first and r["method"] == method)
        states = np.asarray(trace["sample_states"]) * design.POSITION_SCALE_M
        ax.plot(
            states[:, 0],
            states[:, 1],
            ls=line,
            lw=1.2,
            color=COLORS[method],
            label=LABELS[method],
        )
        ax.plot(states[0, 0], states[0, 1], marker="o", ms=3, color=COLORS[method])
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(
        design.CAPTURE_RADIUS_M * np.cos(theta),
        design.CAPTURE_RADIUS_M * np.sin(theta),
        c="#9DAAB5",
        lw=0.6,
    )
    ax.set(
        xlabel="Radial position (m)", ylabel="Along-track position (m)", aspect="equal"
    )
    ax.set_title("(a) Sampled rendezvous trajectory", loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[0, 1]
    for method in ("atcs", "screen"):
        latency = sorted(
            q["elapsed_ns"] / 1e6
            for r in rows
            if r["method"] == method and r["order"] == "primary"
            for q in r["logs"]
            if q.get("elapsed_ns") is not None
        )
        ax.plot(
            latency,
            np.arange(1, len(latency) + 1) / len(latency),
            lw=1.3,
            color=COLORS[method],
        )
    for deadline in (50, 100):
        ax.axvline(deadline, color="#A7B0B9", lw=0.7, ls=":")
    ax.set(xlabel="Planning time (ms)", ylabel="Empirical CDF", ylim=(0, 1.02))
    ax.set_title("(b) All submitted requests", loc="left")
    metrics_axes(axes[1], summary)
    axes[1, 0].set_title("(c) Planning latency", loc="left")
    axes[1, 1].clear()
    candidate_axis(axes[1, 1], immediate)
    axes[1, 1].set_title("(d) Immediate-delivery candidates", loc="left")
    fig.savefig(
        out / "orbital_rendezvous.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(out / "orbital_rendezvous.png", dpi=250)
    plt.close(fig)


def table(summary, immediate, out):
    lookup = {(r["order"], r["budget_ms"], r["method"]): r for r in summary}
    lines = [
        r"\begin{table}[t]\centering\footnotesize",
        r"\caption{Orbital task: ATCS $\to$ ATCS+PACES, including certificate overhead. Primary order; 12 disturbance streams at one published state. Shared delivery/completion counts apply to both methods.}",
        r"\label{tab:orbital}\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrr@{}}\toprule",
        r"Delivery & P95 (ms) & Installed & Completed\\\midrule",
    ]
    if immediate:
        a, b = [
            next(r for r in immediate if r["method"] == m) for m in ("atcs", "screen")
        ]
        lines.append(
            f"Immediate & ${a['p95_ms']:.1f}\\to{b['p95_ms']:.1f}$ & {a['installed']}/{a['released']} & {a['completed']}/{a['episodes']}"
            + r"\\"
        )
    for budget in (50, 100):
        a, b = [lookup["primary", budget, m] for m in ("atcs", "screen")]
        lines.append(
            f"Cold, {budget} ms & ${a['p95_ms']:.1f}\\to{b['p95_ms']:.1f}$ & {a['installed']}/{a['released']} & {a['completed']}/{a['episodes']}"
            + r"\\"
        )
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    (out / "paper_table.tex").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--immediate", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read(args.data)
    summary = summarize(rows)
    csv_file(args.out / "summary.csv", summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    immediate = read(args.immediate) if args.immediate else []
    if immediate:
        csv_file(args.out / "immediate_summary.csv", summarize(immediate))
    table(summary, summarize(immediate) if immediate else [], args.out)
    figures(rows, summary, immediate, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
