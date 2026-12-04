"""Audit and summarize the paired recovery ablation on the reserved benchmark host."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from experiments.atcs_quad.report import (
    SIGNALS,
    STATUSES,
    check,
    finite,
    read_jsonl,
    stats,
)

METHODS = ("atcs", "paces", "screen", "recover", "reanchored")
NAMES = (
    "ATCS",
    "PACES",
    "+ endpoint screening",
    "+ terminal restart",
    "+ queue reanchoring",
)
ORDERS = ("primary", "reverse")
BUDGETS = (50, 100)
DISPATCH_COUNTS = (
    "installs",
    "updates",
    "changed_updates",
    "legacy_events",
    "outward_samples",
    "anchor_events",
)
DISPATCH_PEAKS = ("legacy_peak_N", "delta_peak_N")


def audit(protocol, episodes):
    cases = {c["case_id"]: c for c in protocol["cases"]}
    prior = json.loads(
        (
            Path(__file__).resolve().parents[1] / "atcs_quad/data/protocol.json"
        ).read_text()
    )
    check(
        protocol["cases"] == prior["cases"],
        "Frozen case parameters differ from the archived cohort",
    )
    expected_seed_keys = {str(c["seed"]) for c in cases.values()}
    check(
        set(protocol["gust_sha256"]) == expected_seed_keys,
        "Missing paired external-force payload",
    )
    with np.load(
        Path(__file__).resolve().parent / "data/gusts.npz", allow_pickle=False
    ) as gusts:
        check(
            set(gusts.files) == expected_seed_keys,
            "Frozen gust set differs from study seeds",
        )
        for seed in sorted(expected_seed_keys):
            force = gusts[seed]
            check(
                force.shape == (1200,)
                and force.dtype.str == "<f8"
                and np.isfinite(force).all(),
                "Invalid external-acceleration program",
            )
            digest = hashlib.sha256(force.tobytes()).hexdigest()
            check(
                digest == protocol["gust_sha256"][seed],
                "External-acceleration bytes differ",
            )
    start, end = protocol["allocation_start"], protocol["allocation_end"]
    check(
        protocol["source"] == "reserved_workstation_simulation"
        and start["physical_exclusive"]
        and end["physical_exclusive"]
        and len(start["affinity"]) == 1
        and start["affinity"] == end["affinity"],
        "Missing matching exclusive allocation evidence",
    )
    check(
        set(protocol["methods"]) == set(METHODS)
        and sorted(protocol["budgets_ms"]) == list(BUDGETS),
        "Unexpected arm or deadline",
    )
    nslots = int(round(protocol["duration_s"] / protocol["period_s"]))
    check(nslots == 40, "Unexpected number of release slots")
    design = {
        (case, method, b, order)
        for case in cases
        for method in METHODS
        for b in BUDGETS
        for order in ORDERS
    }
    actual = [(e["case_id"], e["method"], e["budget_ms"], e["order"]) for e in episodes]
    check(
        len(actual) == len(design) and set(actual) == design,
        "Missing or duplicated case, arm, budget or order",
    )
    primary = [q[:3] for q in actual if q[-1] == "primary"]
    reverse = [q[:3] for q in actual if q[-1] == "reverse"]
    check(reverse == primary[::-1], "Repeat is not the exact reverse order")
    for episode in episodes:
        case = cases[episode["case_id"]]
        check(
            (episode["task"], episode["seed"]) == (case["task"], case["seed"]),
            "Case/seed mismatch",
        )
        logs = episode["logs"]
        check(
            [r["slot"] for r in logs] == list(range(len(logs)))
            and 0 < len(logs) <= nslots,
            "Invalid release grid",
        )
        check(
            episode["terminal"] in {"finished", "ground", "envelope"}
            and isinstance(episode["success"], bool),
            "Invalid terminal outcome",
        )
        check(
            episode["terminal"] != "finished" or len(logs) == nslots,
            "Complete episode missing releases",
        )
        check(
            not episode["success"] or episode["terminal"] == "finished",
            "Premature exit reported as success",
        )
        for r in logs:
            status = r["status"]
            check(
                status in STATUSES and isinstance(r["delivered"], bool),
                "Unknown planner status",
            )
            check(
                (status == "busy") == (r["latency_ms"] is None),
                "Missing or unexpected request timer",
            )
            if status != "busy":
                ns = r["elapsed_ns"]
                check(
                    isinstance(ns, int) and ns >= 0 and r["latency_ms"] == ns / 1e6,
                    "Inconsistent timer",
                )
                check(
                    isinstance(r["solved_lps"], int) and r["solved_lps"] >= 0,
                    "Missing solver count",
                )
                if status == "accepted":
                    check(ns <= episode["budget_ms"] * 1_000_000, "Late plan credited")
                if status == "late":
                    check(
                        ns > episode["budget_ms"] * 1_000_000,
                        "Timely plan discarded as late",
                    )
            check(
                not r["delivered"] or status == "accepted",
                "Non-accepted plan installed",
            )
        act = episode["actuator_violations"]
        dispatch = episode["dispatch_audit"]
        check(
            all(isinstance(act[k], int) and act[k] >= 0 for k in SIGNALS),
            "Invalid constraint event count",
        )
        check(
            all(
                isinstance(dispatch[k], int) and dispatch[k] >= 0
                for k in DISPATCH_COUNTS
            ),
            "Invalid dispatch count",
        )
        check(
            all(finite(dispatch[k]) and dispatch[k] >= 0 for k in DISPATCH_PEAKS),
            "Invalid dispatch peak",
        )
        check(
            dispatch["installs"] == sum(r["delivered"] for r in logs),
            "Dispatch and release records disagree",
        )
        check(
            dispatch["anchor_events"] == act["raw"],
            "Applied-policy raw count disagrees with dispatch audit",
        )
    return nslots


def summarize(episodes, slots):
    rows = []
    for order in ORDERS:
        for task in ("all", "altitude_hold", "moving_capture"):
            for budget in BUDGETS:
                for method in METHODS:
                    group = [
                        e
                        for e in episodes
                        if e["method"] == method
                        and e["order"] == order
                        and e["budget_ms"] == budget
                        and (task == "all" or task == e["task"])
                    ]
                    row = stats(group, task, order, budget, method, slots)
                    logs = [r for e in group for r in e["logs"]]
                    branches = Counter(r.get("branch") for r in logs if "thrusts" in r)
                    row.update(
                        restarts=branches["restart"],
                        installed_restarts=sum(
                            r.get("branch") == "restart" and r["delivered"]
                            for r in logs
                        ),
                        failed_returns=sum(r["status"] == "failed" for r in logs),
                    )
                    for k in DISPATCH_COUNTS:
                        row["dispatch_" + k] = sum(
                            e["dispatch_audit"][k] for e in group
                        )
                    for k in DISPATCH_PEAKS:
                        row["dispatch_" + k] = max(
                            e["dispatch_audit"][k] for e in group
                        )
                    for k in SIGNALS:
                        row["max_" + k + "_excess"] = max(
                            e["violation_peaks"][k] for e in group
                        )
                    rows.append(row)
    return rows


def paired_changes(rows, episodes):
    groups = {(r["order"], r["task"], r["budget_ms"], r["method"]): r for r in rows}
    per_case = {
        (e["order"], e["budget_ms"], e["method"], e["case_id"]): e for e in episodes
    }
    case_tasks = {e["case_id"]: e["task"] for e in episodes}
    changes = []
    comparisons = (
        ("atcs", "paces"),
        ("paces", "screen"),
        ("screen", "recover"),
        ("recover", "reanchored"),
        ("paces", "reanchored"),
    )
    for order in ORDERS:
        for task in ("all", "altitude_hold", "moving_capture"):
            cases = [
                case for case, t in case_tasks.items() if task == "all" or t == task
            ]
            for budget in BUDGETS:
                for before, after in comparisons:
                    old, new = (groups[order, task, budget, m] for m in (before, after))
                    outcomes = [
                        tuple(
                            per_case[order, budget, m, case]["success"]
                            for m in (before, after)
                        )
                        for case in cases
                    ]
                    difference = (
                        old["p95_ms"] - new["p95_ms"]
                        if None not in (old["p95_ms"], new["p95_ms"])
                        else None
                    )
                    changes.append(
                        dict(
                            order=order,
                            task=task,
                            budget_ms=budget,
                            before=before,
                            after=after,
                            p95_ms_saved=difference,
                            timely_percentage_point_gain=100
                            * (new["on_time_rate"] - old["on_time_rate"]),
                            success_gain=new["success"] - old["success"],
                            success_gained=outcomes.count((False, True)),
                            success_lost=outcomes.count((True, False)),
                            paired_trials=len(outcomes),
                            raw_events_removed=old["raw_events"] - new["raw_events"],
                            infeasible_returns_removed=old["failed"] - new["failed"],
                        )
                    )
    return changes


def table(rows, out):
    data = {
        (r["order"], r["budget_ms"], r["method"]): r for r in rows if r["task"] == "all"
    }
    lines = [
        r"\begin{table}[t]\centering\footnotesize",
        r"\caption{Reserved-workstation vertical flight. Each pair compares previous and revised PACES. P95 (ms) is reported for both orders. Counts at right are primary timely queues per 480 releases, successes per 12 trials, and pre-limiter excursions.}",
        r"\label{tab:atcs-recovery}\setlength{\tabcolsep}{2.7pt}",
        r"\begin{tabular}{@{}rrrrrr@{}}\toprule",
        r"ms & P95 primary & P95 reverse & Timely & Success & Raw\\\midrule",
    ]
    for budget in BUDGETS:
        cells = [str(budget)]
        for order, key, precision in (
            ("primary", "p95_ms", 2),
            ("reverse", "p95_ms", 2),
            ("primary", "on_time", 0),
            ("primary", "success", 0),
            ("primary", "raw_events", 0),
        ):
            values = [data[order, budget, m][key] for m in ("paces", "reanchored")]
            cells.append(
                "$"
                + r"\to".join(
                    f"{v:.{precision}f}" if v is not None else r"\text{--}"
                    for v in values
                )
                + "$"
            )
        lines.append(" & ".join(cells) + r"\\")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    (out / "paper_table.tex").write_text("\n".join(lines) + "\n")


def draw(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "figure_source/publication")
    )
    from palette import COLORS
    from type_style import set_type

    set_type()
    ink, blue, indigo, guide = (
        COLORS[k] for k in ("ink", "primary", "accent", "guide")
    )
    data = {
        (r["order"], r["budget_ms"], r["method"]): r for r in rows if r["task"] == "all"
    }
    invariant_capture = all(r["success"] == r["runs"] for r in data.values())
    layout = [
        (budget, method, j * 6.5 + i)
        for j, budget in enumerate(BUDGETS)
        for i, method in enumerate(METHODS)
    ]
    metrics = (
        ("p95_ms", "(a)  Planning latency", "P95 (ms)", 1),
        ("on_time_rate", "(b)  On time", "Releases (%)", 100),
        ("success", "(c)  Capture", "Trials of 12", 1),
        ("raw_events", "(d)  Raw violations", "Events", 1),
    )
    if invariant_capture:
        metrics = (*metrics[:2], ("raw_events", "(c)  Raw violations", "Events", 1))
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.05, 3.15), sharey=True)
    for ax, (metric, title, xlabel, scale) in zip(axes, metrics):
        ax.set_title(title, loc="left", fontsize=8.3, fontweight="bold", pad=8)
        for budget, method, y in layout:
            vals = [data[o, budget, method][metric] for o in ORDERS]
            if any(v is None for v in vals):
                continue
            x1, x2 = [v * scale for v in vals]
            ax.plot([x1, x2], [y - 0.14, y + 0.14], color=guide, lw=0.65, zorder=1)
            ax.plot(
                x1,
                y - 0.14,
                "o",
                ms=3.8,
                mfc="white",
                mec=blue,
                mew=0.85,
                zorder=3,
                clip_on=False,
            )
            ax.plot(
                x2,
                y + 0.14,
                "D",
                ms=3.2,
                mfc=indigo,
                mec=indigo,
                mew=0.55,
                zorder=2,
                clip_on=False,
            )
        if metric == "on_time_rate":
            if all(
                r["on_time_rate"] is not None and r["on_time_rate"] >= 0.9
                for r in data.values()
            ):
                ax.set(xlim=(89.6, 100.5), xticks=[90, 95, 100])
            else:
                ax.set(xlim=(-3, 103), xticks=[0, 50, 100])
        elif metric == "success":
            ax.set(xlim=(-0.4, 12.4), xticks=[0, 6, 12])
        else:
            upper = max((r[metric] or 0) * scale for r in data.values())
            ax.set_xlim(-0.025 * max(upper, 1), max(upper * 1.05, 1.05))
            ax.xaxis.set_major_locator(
                MaxNLocator(nbins=3, integer=metric == "raw_events")
            )
        ax.set_ylim(11.2, -1.25)
        ax.set_yticks([y for _, _, y in layout], list(NAMES) * 2)
        ax.set_xlabel(xlabel, fontsize=7.5)
        ax.tick_params(axis="y", length=0, pad=3, labelsize=7.0)
        ax.tick_params(axis="x", length=2.1, width=0.6, pad=2, labelsize=7.0)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(guide)
        ax.grid(axis="x", color=COLORS["grid"], lw=0.5)
        ax.set_axisbelow(True)
    for y, budget in ((-1.04, 50), (5.43, 100)):
        axes[0].text(
            -0.03,
            y,
            f"{budget} ms budget",
            transform=axes[0].get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.4,
            weight="bold",
            color=ink,
            clip_on=False,
        )
    handles = [
        Line2D([], [], ls="none", marker=marker, ms=4, mfc=face, mec=edge, label=name)
        for marker, face, edge, name in (
            ("o", "white", blue, "Primary order"),
            ("D", indigo, indigo, "Reversed order"),
        )
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.37 if invariant_capture else 0.56, 0),
        ncol=2,
        frameon=False,
        fontsize=7.6,
        handlelength=1,
        handletextpad=0.45,
        columnspacing=1.6,
    )
    if invariant_capture:
        totals = {r["runs"] for r in data.values()}
        check(len(totals) == 1, "Unequal capture denominators")
        n = totals.pop()
        fig.text(
            0.69,
            0.045,
            f"Every arm captured {n}/{n} trials",
            fontsize=7.6,
            ha="left",
            va="center",
            color=ink,
        )
    fig.subplots_adjust(left=0.202, right=0.982, bottom=0.214, top=0.89, wspace=0.34)
    fig.savefig(
        out / "atcs_recovery.pdf",
        metadata={
            "Title": "Vertical-flight deadline and command-envelope ablations",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    fig.savefig(out / "atcs_recovery.png", dpi=270, facecolor="white")
    plt.close(fig)


def residual_events(episodes):
    """Replay the installed control law to locate each remaining pre-limiter event."""
    from .run import Feedback, flight, frozen_cases
    from ..atcs_quad import run as baseline
    from ..atcs_quad.plant import COMMAND_MIN_N, COMMAND_MAX_N

    output = []
    case_map = {c.case_id: c for c in frozen_cases()}
    for ep in episodes:
        if ep["method"] != "reanchored":
            continue
        policy = Feedback(True)
        active = None
        rows = []

        def observe(queue, tick, state):
            nonlocal active
            force = policy(queue, tick, state)
            per_motor = force / 4
            excess = max(0.0, per_motor - COMMAND_MAX_N, COMMAND_MIN_N - per_motor)
            if excess > baseline.FORCE_TOL:
                if active is None:
                    age = tick - queue["slot"] * baseline.PERIOD
                    active = dict(
                        order=ep["order"],
                        budget_ms=ep["budget_ms"],
                        case_id=ep["case_id"],
                        task=ep["task"],
                        tick=tick,
                        source_slot=queue["slot"],
                        stage=age // baseline.PERIOD,
                        delivery_age_ticks=tick - queue["install_tick"],
                        side="upper" if per_motor > COMMAND_MAX_N else "lower",
                        peak_excess_N=0.0,
                        end_tick=None,
                    )
                    rows.append(active)
                active["peak_excess_N"] = max(active["peak_excess_N"], excess)
            elif active is not None:
                active["end_tick"] = tick
                active = None
            return force

        replay = baseline.episode(
            case_map[ep["case_id"]],
            ep["method"],
            ep["budget_ms"],
            ep["order"],
            archive=ep,
            dispatch=observe,
            plant_factory=flight,
        )
        if active is not None:
            active["end_tick"] = replay["steps"]
        check(
            len(rows) == ep["actuator_violations"]["raw"]
            and replay["success"] == ep["success"]
            and np.isclose(
                max((r["peak_excess_N"] for r in rows), default=0.0),
                ep["violation_peaks"]["raw"],
                atol=1e-10,
                rtol=0,
            ),
            "Replayed residual events disagree with the archived plant",
        )
        output.extend(rows)
    return output


def report(data, out):
    protocol = json.loads((data / "protocol.json").read_text())
    episodes = read_jsonl(data / "episodes.jsonl.gz")
    slots = audit(protocol, episodes)
    rows = summarize(episodes, slots)
    out.mkdir(parents=True, exist_ok=True)
    for filename, table_rows in (
        ("summary.csv", rows),
        ("paired_changes.csv", paired_changes(rows, episodes)),
    ):
        with (out / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(table_rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(table_rows)
    residuals = residual_events(episodes)
    with (out / "residual_events.csv").open("w", newline="") as stream:
        fields = (
            "order",
            "budget_ms",
            "case_id",
            "task",
            "tick",
            "source_slot",
            "stage",
            "delivery_age_ticks",
            "side",
            "peak_excess_N",
            "end_tick",
        )
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(residuals)
    table(rows, out)
    draw(rows, out)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report(args.data, args.out)
