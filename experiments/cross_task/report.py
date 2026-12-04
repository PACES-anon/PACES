"""Aggregate paired cross-task simulations, preserving task and timing-order strata."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROBOTS = ("rotor", "arm")
METHODS = ("atcs", "screen", "recovery")
ORDERS = ("primary", "reverse")
BUDGETS = (50, 100)
NAMES = {"atcs": "ATCS", "screen": "PACES screening", "recovery": "Screening + restart"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def partitions(episodes, cases):
    expected = {
        (case, mode, b, order)
        for case in cases
        for mode in METHODS
        for b in BUDGETS
        for order in ORDERS
    }
    observed = [
        (e["case_id"], e["method"], e["budget_ms"], e["order"]) for e in episodes
    ]
    check(
        len(observed) == len(expected) and set(observed) == expected,
        "Missing or duplicate episodes",
    )
    p = [k[:3] for k in observed if k[-1] == "primary"]
    q = [k[:3] for k in observed if k[-1] == "reverse"]
    check(q == p[::-1], "Reversed run does not match the frozen primary schedule")
    for e in episodes:
        case = cases[e["case_id"]]
        check(
            (case["robot"], case["task"], case["seed"])
            == (e["robot"], e["task"], e["seed"]),
            "Case pairing changed",
        )
        logs = e["logs"]
        check(
            [r["slot"] for r in logs] == list(range(len(logs))) and len(logs) <= 40,
            "Unexpected request slots",
        )
        check(type(e["success"]) is bool, "Missing success indicator")
        for r in logs:
            delay = r["latency_ms"]
            if r["status"] == "busy":
                check(
                    delay is None and not r["delivered"],
                    "Busy slot cannot deliver a plan",
                )
            else:
                check(
                    delay is not None and np.isfinite(delay) and delay >= 0,
                    "Missing monotonic request latency",
                )
            if r["status"] == "accepted":
                check(delay <= e["budget_ms"] and "inputs" in r, "Invalid timely queue")
            if r["delivered"]:
                check(r["status"] == "accepted", "Invalid installed queue")
    return expected


def maximum(values):
    return max(values, default=None)


def summarize(group):
    logs = [r for e in group for r in e["logs"]]
    times = [r["latency_ms"] for r in logs if r["latency_ms"] is not None]
    status = Counter(r["status"] for r in logs)
    with_plan = [r for r in logs if r.get("inputs") is not None]
    restarts = sum(r.get("branch") == "restart" for r in with_plan)
    summaries = dict(
        runs=len(group),
        success=sum(e["success"] for e in group),
        simulation_steps=sum(e["steps"] for e in group),
        planned=40 * len(group),
        released=len(logs),
        submitted=len(times),
        timely=status["accepted"],
        installed=sum(r["delivered"] for r in logs),
        late=status["late"],
        busy=status["busy"],
        ended=status["ended"],
        numerical_failures=sum(is_numerical(r) for r in logs),
        infeasible=sum(is_infeasible(r) for r in logs),
        lp_count=sum(r.get("solved_lps") or 0 for r in logs),
        restarts=restarts,
        p95_ms=float(np.quantile(times, 0.95)) if times else None,
        p50_ms=float(np.median(times)) if times else None,
        timely_fraction=status["accepted"] / len(logs) if logs else None,
        timely_planned_fraction=status["accepted"] / (40 * len(group)),
        success_fraction=sum(e["success"] for e in group) / len(group),
    )
    for key in (
        "raw_events",
        "applied_events",
        "actual_events",
        "torque_events",
        "state_events",
        "physical_motor_events",
    ):
        if key in group[0]:
            summaries[key] = sum(e[key] for e in group)
    exposure = [e["exposure"] for e in group]
    labels = (
        ("collective", "pitch")
        if group[0]["robot"] == "rotor"
        else ("shoulder", "elbow")
    )
    for axis, label in enumerate(labels):
        summaries[f"{label}_near_ticks"] = sum(
            e["axis_near_ticks"][axis] for e in exposure
        )
        summaries[f"{label}_peak_fraction"] = max(
            e["axis_peak_fraction"][axis] for e in exposure
        )
    summaries.update(
        both_near_ticks=sum(e["both_near_ticks"] for e in exposure),
        trials_both_near=sum(e["both_near_ticks"] > 0 for e in exposure),
        active_ticks=sum(e["active_ticks"] for e in exposure),
        peak_abs_torque=max(e["peak_abs_torque"] for e in exposure),
    )
    return summaries


def is_numerical(record):
    return record.get("error_kind") == "numerical" or record["status"] == "numerical"


def is_infeasible(record):
    return record.get("error_kind") == "infeasible" or (
        record["status"] == "failed" and not is_numerical(record)
    )


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dot_figure(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "figure_source/publication")
    )
    from palette import COLORS
    from type_style import set_type

    set_type()
    data = {
        (r["robot"], r["budget_ms"], r["method"]): r
        for r in rows
        if r["order"] == "primary" and r["task"] == "all"
    }
    y = np.array([3.4, 2.4, 0.8, -0.2])
    conditions = [(robot, budget) for robot in ROBOTS for budget in BUDGETS]
    style = (
        ("o", COLORS["primary"], "white"),
        ("s", COLORS["primary"], COLORS["flight"]),
        ("D", COLORS["accent"], COLORS["accent"]),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.40), gridspec_kw={"wspace": 0.40})
    for ax, (field, xlabel, title) in zip(
        axes,
        (
            ("p95_ms", "95th percentile (ms, log scale)", "(a)  Planning latency"),
            ("timely", "Valid queues per 480 slots", "(b)  Valid deliveries"),
            ("success", "Successful trials / 12", "(c)  Task completion"),
        ),
    ):
        for i, (robot, budget) in enumerate(conditions):
            for j, method in enumerate(METHODS):
                val = data[robot, budget, method][field]
                if val is None:
                    continue
                marker, edge, face = style[j]
                ax.plot(
                    100 * val if field == "timely_fraction" else val,
                    y[i] + (1 - j) * 0.18,
                    linestyle="none",
                    marker=marker,
                    ms=4.4,
                    markerfacecolor=face,
                    markeredgecolor=edge,
                    markeredgewidth=0.85,
                    clip_on=False,
                )
        ax.set_ylim(-0.65, 3.9)
        ax.set_yticks(
            y,
            [
                f"{'Quadrotor' if r == 'rotor' else 'Arm'} · {b} ms"
                for r, b in conditions
            ]
            if ax is axes[0]
            else [],
        )
        ax.set_title(title, loc="left", fontsize=8.4, fontweight="bold", pad=5)
        ax.set_xlabel(xlabel, fontsize=7.5, labelpad=3)
        ax.tick_params(axis="y", length=0, pad=3.2, labelsize=7)
        ax.tick_params(axis="x", length=2.2, width=0.6, labelsize=7)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(COLORS["guide"])
        ax.grid(axis="x", color=COLORS["grid"], lw=0.55)
        ax.set_axisbelow(True)
        if field == "p95_ms":
            from matplotlib.ticker import NullLocator, ScalarFormatter

            positive = [
                r["p95_ms"]
                for r in data.values()
                if r["p95_ms"] is not None and r["p95_ms"] > 0
            ]
            low, high = min(positive) / 1.16, max(positive) * 1.15
            ax.set_xscale("log")
            ticks = [
                t
                for exp in range(-3, 6)
                for t in (10.0**exp, 3.0 * 10.0**exp)
                if low <= t <= high
            ]
            if high > 100 and low <= 5 <= high:
                ticks = sorted(set(ticks + [5.0]))
            if len(ticks) < 2:
                ticks = np.geomspace(low, high, 3)
            ax.set_xlim(low, high)
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_locator(NullLocator())
        elif field == "timely":
            ax.set_xlim(-10, 490)
            ax.set_xticks([0, 240, 480])
        else:
            ax.set_xlim(-0.3, 12.3)
            ax.set_xticks([0, 6, 12])
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=m,
            ms=4.4,
            mec=edge,
            mfc=face,
            label=NAMES[key],
        )
        for key, (m, edge, face) in zip(METHODS, style)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.005),
        ncol=3,
        frameon=False,
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=1.6,
        fontsize=7.2,
    )
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.30, top=0.87)
    fig.savefig(
        out / "cross_task.pdf",
        metadata={
            "Title": "Deadline-coupled planning across two robots",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    fig.savefig(out / "cross_task.png", dpi=270, facecolor="white")
    plt.close(fig)


def table(rows, out):
    selected = {
        (r["robot"], r["budget_ms"], r["method"]): r
        for r in rows
        if r["order"] == "primary" and r["task"] == "all"
    }
    lines = [
        r"\begin{table}[t]\centering\footnotesize",
        r"\caption{Held-out simulations on the reserved workstation. Pairs give ATCS $\to$ PACES with restart. Timely counts valid returns out of 480 planned releases, including opportunities lost to early exits. Capture counts successful trials out of 12.}",
        r"\label{tab:cross-task}\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrr@{}}\toprule",
        r"Robot & ms & P95 (ms) & Timely & Capture\\\midrule",
    ]
    for robot in ROBOTS:
        for budget in BUDGETS:
            cells = [
                ("Quadrotor" if robot == "rotor" else "Arm") if budget == 50 else "",
                str(budget),
            ]
            for key, scale, dec in (
                ("p95_ms", 1, 1),
                ("timely", 1, 0),
                ("success", 1, 0),
            ):
                pair = [selected[robot, budget, m][key] for m in ("atcs", "recovery")]
                cells.append(
                    "$"
                    + r"\to".join(
                        f"{v * scale:.{dec}f}" if v is not None else r"\text{--}"
                        for v in pair
                    )
                    + "$"
                )
            lines.append(" & ".join(cells) + r"\\")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    (out / "paper_table.tex").write_text("\n".join(lines) + "\n")


def exits(data, episodes):
    """Identify every state component crossing its envelope at the first exit tick."""
    from .design import digest, frozen_model
    from .tasks import physical_output, PHYSICS_DT

    names = {
        "rotor": ("x", "z", "pitch", "vx", "vz", "pitch_rate"),
        "arm": ("shoulder", "elbow", "shoulder_speed", "elbow_speed"),
    }
    result = []
    with np.load(data / "waveforms.npz", allow_pickle=False) as traces:
        for ep in episodes:
            if ep["terminal"] == "finished":
                continue
            robot = ep["robot"]
            nx = len(names[robot])
            nu = 2
            m = frozen_model(robot)
            w = traces[ep["trace_sha256"]]
            check(digest(w) == ep["trace_sha256"], "Exit waveform digest differs")
            check(w.shape[0] == ep["steps"], "Exit waveform has wrong duration")
            states = w[:, :nx]
            bounds = m["state_bounds"]
            crossed = (states < bounds[:, 0]) | (states > bounds[:, 1])
            hit = np.flatnonzero(np.any(crossed, axis=1))
            if ep["terminal"] == "envelope":
                check(
                    len(hit) > 0 and int(hit[0]) + 1 == ep["steps"],
                    "First bound crossing disagrees with termination",
                )
            final = states[-1]
            physical = physical_output(robot, w[-1, nx + 2 * nu : nx + 3 * nu])
            installed = [z for z in ep["logs"] if z["delivered"]]
            result.append(
                dict(
                    robot=robot,
                    task=ep["task"],
                    case_id=ep["case_id"],
                    method=ep["method"],
                    order=ep["order"],
                    budget_ms=ep["budget_ms"],
                    terminal=ep["terminal"],
                    exit_tick=ep["steps"],
                    exit_s=ep["steps"] * PHYSICS_DT,
                    first_components="|".join(
                        names[robot][j] for j in np.flatnonzero(crossed[-1])
                    ),
                    sides="|".join(
                        "lower" if final[j] < bounds[j, 0] else "upper"
                        for j in np.flatnonzero(crossed[-1])
                    ),
                    at_exit_values="|".join(
                        f"{final[j]:.12g}" for j in np.flatnonzero(crossed[-1])
                    ),
                    crossed_limits="|".join(
                        f"{bounds[j, 0] if final[j] < bounds[j, 0] else bounds[j, 1]:.12g}"
                        for j in np.flatnonzero(crossed[-1])
                    ),
                    elapsed_releases=len(ep["logs"]),
                    valid_queues=len(installed),
                    latest_install_tick=installed[-1]["install_tick"]
                    if installed
                    else None,
                    actual_collective_N=float(physical[-2])
                    if robot == "rotor"
                    else None,
                    actual_pitch_Nm=float(physical[-1]) if robot == "rotor" else None,
                    actual_shoulder_Nm=float(physical[0]) if robot == "arm" else None,
                    actual_elbow_Nm=float(physical[1]) if robot == "arm" else None,
                    cumulative_both_near_ticks=ep["exposure"]["both_near_ticks"],
                )
            )
    return result


def report(data, out):
    archive = data / "episodes.jsonl.gz"
    protocol = json.loads((data / "protocol.json").read_text())
    cases = {c["case_id"]: c for c in protocol["cases"]}
    with gzip.open(archive, "rt") as stream:
        episodes = list(map(json.loads, stream))
    partitions(episodes, cases)
    rows = []
    for robot in ROBOTS:
        family = [e for e in episodes if e["robot"] == robot]
        for task in ["all", *sorted({e["task"] for e in family})]:
            for order in ORDERS:
                for budget in BUDGETS:
                    groups = []
                    for method in METHODS:
                        group = [
                            e
                            for e in family
                            if (e["order"], e["budget_ms"], e["method"])
                            == (order, budget, method)
                            and (task == "all" or e["task"] == task)
                        ]
                        groups.append(group)
                        s = summarize(group)
                        rows.append(
                            dict(
                                robot=robot,
                                task=task,
                                order=order,
                                budget_ms=budget,
                                method=method,
                                **s,
                            )
                        )
                    baseline = rows[-3]

                    def case_times(group):
                        samples = {
                            e["case_id"]: [
                                r["latency_ms"]
                                for r in e["logs"]
                                if r["latency_ms"] is not None
                            ]
                            for e in group
                        }
                        return {
                            case: float(np.quantile(times, 0.95))
                            for case, times in samples.items()
                            if times
                        }

                    reference_times = case_times(groups[0])
                    ref = {e["case_id"]: e["success"] for e in groups[0]}
                    for row, group in zip(rows[-3:], groups):
                        row["atcs_p95_ratio"] = (
                            baseline["p95_ms"] / row["p95_ms"]
                            if row["p95_ms"]
                            else None
                        )
                        method_times = case_times(group)
                        paired_ratios = [
                            reference_times[c] / t
                            for c, t in method_times.items()
                            if t and c in reference_times
                        ]
                        row["paired_timed_cases"] = len(paired_ratios)
                        row["paired_faster_cases"] = sum(r > 1 for r in paired_ratios)
                        row["median_case_p95_ratio"] = (
                            float(np.median(paired_ratios)) if paired_ratios else None
                        )
                        row["paired_gains_vs_atcs"] = sum(
                            e["success"] and not ref[e["case_id"]] for e in group
                        )
                        row["paired_losses_vs_atcs"] = sum(
                            not e["success"] and ref[e["case_id"]] for e in group
                        )
    out.mkdir(parents=True, exist_ok=True)
    exit_rows = exits(data, episodes)
    if exit_rows:
        write_csv(out / "exit_reasons.csv", exit_rows)
    write_csv(out / "summary.csv", rows)
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                episodes=len(episodes),
                groups=rows,
                first_exit_components=dict(
                    Counter(r["first_components"] for r in exit_rows)
                ),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    dot_figure(rows, out)
    table(rows, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    report(a.data, a.out)
