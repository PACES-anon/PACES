"""Summarize the matched simulated quadrotor experiments and redraw the paper artifacts."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PLOT_SOURCE = ROOT / "figure_source" / "publication"


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw(rows, methods, labels, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    sys.path.insert(0, str(PLOT_SOURCE))
    from palette import COLORS
    from type_style import set_type

    set_type()
    conditions = list(dict.fromkeys((r["task"], r["budget_ms"]) for r in rows))
    by_row = {(r["task"], r["budget_ms"], r["method"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.15 + 0.35 * len(conditions)))
    colors = (COLORS["primary"], COLORS["accent"], COLORS["guide"])
    markers = ("o", "D", "s")
    offset = np.linspace(-0.13, 0.13, len(methods))
    metrics = (
        ("p95_ms", "(a)  Planning latency", "95th percentile (ms)"),
        ("on_time_rate", "(b)  On-time delivery", "Elapsed releases (%)"),
        ("success_rate", "(c)  Task success", "Starts (%)"),
    )
    ylabels = [
        f"{TASKS[task]} · {budget} ms"
        if len({t for t, _ in conditions}) > 1
        else f"{budget} ms"
        for task, budget in conditions
    ]
    for ax, (metric, title, xlabel) in zip(axes, metrics):
        ax.set_title(title, loc="left", pad=5, fontsize=8.3, fontweight="bold")
        for i, (task, budget) in enumerate(conditions):
            for j, method in enumerate(methods):
                value = by_row[task, budget, method][metric]
                if value is None:
                    continue
                ax.plot(
                    value if metric == "p95_ms" else 100 * value,
                    i + offset[j],
                    ls="none",
                    marker=markers[j],
                    ms=4.6,
                    mew=0.95,
                    mec=colors[j],
                    mfc="white" if j == 0 else colors[j],
                    zorder=3,
                )
        ax.set_yticks(np.arange(len(conditions)), ylabels if ax is axes[0] else [])
        ax.set_ylim(len(conditions) - 0.58, -0.58)
        if metric == "p95_ms":
            ax.set_xlim(left=0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        else:
            ax.set_xlim(-3, 103)
            ax.set_xticks([0, 50, 100])
        ax.set_xlabel(xlabel, labelpad=3)
        ax.tick_params(length=2, width=0.6, pad=2)
        ax.tick_params(axis="y", length=0)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color(COLORS["guide"])
        ax.grid(axis="x", color=COLORS["grid"], lw=0.55)
        ax.set_axisbelow(True)
    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker=markers[j],
            ms=4.5,
            mew=0.95,
            mec=colors[j],
            mfc="white" if j == 0 else colors[j],
            label=labels[m],
        )
        for j, m in enumerate(methods)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(methods),
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
        handletextpad=0.3,
        columnspacing=2,
    )
    fig.subplots_adjust(left=0.192, right=0.984, top=0.82, bottom=0.34, wspace=0.36)
    fig.savefig(
        out / "atcs_quad.pdf",
        metadata={
            "Title": "Simulated quadrotor feedback with measured planning delay",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    fig.savefig(out / "atcs_quad.png", dpi=270)
    plt.close(fig)


METHODS = ("atcs", "paces")
LABELS = {"atcs": "ATCS", "paces": "ATCS + PACES"}
TASKS = {"altitude_hold": "Altitude hold", "moving_capture": "Moving capture"}
SIGNALS = ("raw", "applied", "actual", "torque")
STATUSES = ("accepted", "late", "failed", "busy", "ended")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def finite(value):
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and np.isfinite(value)
    )


def count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def quantile(values, q):
    return float(np.quantile(values, q)) if values else None


def audit(proto, episodes):
    check(
        proto["source"] == "desktop_simulation",
        "Expected the simulated quadrotor campaign",
    )
    tasks, budgets = proto["tasks"], proto["budgets_ms"]
    check(set(tasks) == set(TASKS) and len(tasks) == len(TASKS), "Unexpected tasks")
    check(
        set(proto["methods"]) == set(METHODS) and len(proto["methods"]) == len(METHODS),
        "Unexpected methods",
    )
    check(sorted(budgets) == [50, 100], "Both deadlines are required")
    cases = {row["case_id"]: row for row in proto["cases"]}
    check(
        len(cases) == len(proto["cases"])
        and set(row["task"] for row in cases.values()) == set(tasks),
        "Missing or duplicate study cases",
    )
    slots = int(np.ceil(proto["duration_s"] / proto["period_s"] - 1e-10))
    check(
        slots > 0 and proto["duration_s"] > 0 and proto["period_s"] > 0,
        "Invalid release grid",
    )
    expected = {
        (case, mode, ms, order)
        for case in cases
        for mode in METHODS
        for ms in budgets
        for order in ("primary", "reverse")
    }
    actual = [(e["case_id"], e["method"], e["budget_ms"], e["order"]) for e in episodes]
    check(
        set(actual) == expected and len(actual) == len(expected),
        "Incomplete or duplicated paired episodes",
    )
    forward = [
        (e["case_id"], e["method"], e["budget_ms"])
        for e in episodes
        if e["order"] == "primary"
    ]
    reverse = [
        (e["case_id"], e["method"], e["budget_ms"])
        for e in episodes
        if e["order"] == "reverse"
    ]
    check(
        reverse == forward[::-1],
        "Repeat order is not the exact reverse of the primary order",
    )
    seeds = {}
    for e in episodes:
        case = e["case_id"]
        check(e["task"] == cases[case]["task"], "Task/case mismatch")
        seed = seeds.setdefault(case, cases[case].get("seed", e["seed"]))
        check(
            e["seed"] == seed, f"{case}: disturbance seed changed between paired trials"
        )
        check(
            type(e["success"]) is bool
            and e["terminal"] in {"finished", "ground", "envelope"},
            "Missing terminal outcome",
        )
        check(
            not e["success"] or e["terminal"] == "finished",
            "Prematurely terminated episode marked successful",
        )
        check(
            count(e["steps"])
            and all(
                finite(e[k]) and e[k] >= 0
                for k in ("terminal_position_m", "terminal_speed_mps")
            ),
            "Invalid plant metrics",
        )
        check(
            all(count(e["actuator_violations"][signal]) for signal in SIGNALS),
            "Invalid number of observed violation events",
        )
        if "hold_max_position_m" in e:
            captured = (
                e["terminal"] == "finished"
                and e["hold_max_position_m"] <= proto["terminal_position_m"]
                and e["hold_max_speed_mps"] <= proto["terminal_speed_mps"]
            )
            check(
                captured == e["success"],
                f"{case}: capture differs from recorded terminal dwell",
            )
        logs = e["logs"]
        check(
            len(logs) <= slots and [r["slot"] for r in logs] == list(range(len(logs))),
            f"{case}: discontinuous or excessive release log",
        )
        if "physics_step_s" in proto:
            ticks_per_release = round(proto["period_s"] / proto["physics_step_s"])
            check(
                ticks_per_release >= 1
                and len(logs)
                == (e["steps"] + ticks_per_release - 1) // ticks_per_release,
                "Release count differs from elapsed simulated clock ticks",
            )
        if e["terminal"] == "finished":
            check(len(logs) == slots, f"{case}: missing releases in a complete episode")
        for r in logs:
            status, delay = r["status"], r["latency_ms"]
            check(
                status in STATUSES and type(r["delivered"]) is bool,
                "Invalid request record",
            )
            check(
                delay is None or (finite(delay) and delay >= 0),
                "Invalid wall-clock latency",
            )
            check(r["solved_lps"] is None or count(r["solved_lps"]), "Invalid LP count")
            if status == "busy":
                check(
                    delay is None and not r["delivered"], "Busy solver returned a plan"
                )
            if status in {"accepted", "late", "failed"}:
                check(delay is not None, "Missing timer for completed attempt")
            if status == "accepted":
                check(delay <= e["budget_ms"], "Late queue recorded as on time")
            if status == "late":
                check(
                    delay > e["budget_ms"], "Queue recorded as late before its deadline"
                )
            check(
                not r["delivered"] or status == "accepted",
                "Discarded queue reported as installed",
            )
    return slots


def stats(members, task, order, budget, method, slots):
    logs = [r for e in members for r in e["logs"]]
    times = [r["latency_ms"] for r in logs if r["latency_ms"] is not None]
    counts = {k: sum(r["status"] == k for r in logs) for k in STATUSES}
    violations = {
        f"{signal}_events": sum(e["actuator_violations"][signal] for e in members)
        for signal in SIGNALS
    }
    n = len(members)
    elapsed_slots = len(logs)
    opportunities = n * slots
    successful = sum(e["success"] for e in members)
    installed = sum(r["delivered"] for r in logs)
    costs = [r["solved_lps"] for r in logs if r["solved_lps"] is not None]
    skips = {}
    for field in ("time_skips", "prefix_skips"):
        measured = [r[field] for r in logs if r.get(field) is not None]
        skips[field] = sum(measured) if measured else None
    return dict(
        order=order,
        task=task,
        budget_ms=budget,
        method=method,
        runs=n,
        success=successful,
        success_rate=successful / n,
        ground=sum(e["terminal"] == "ground" for e in members),
        envelope=sum(e["terminal"] == "envelope" for e in members),
        elapsed_releases=elapsed_slots,
        planned_releases=opportunities,
        submitted=elapsed_slots - counts["busy"],
        timed=len(times),
        on_time=counts["accepted"],
        installed=installed,
        late=counts["late"],
        failed=counts["failed"],
        infeasible_returns=sum(
            r.get("reason") == "No feasible altitude plan" and r["status"] == "failed"
            for r in logs
        ),
        busy=counts["busy"],
        ended=counts["ended"],
        on_time_rate=counts["accepted"] / elapsed_slots if elapsed_slots else None,
        on_time_planned_rate=counts["accepted"] / opportunities,
        installed_rate=installed / elapsed_slots if elapsed_slots else None,
        installed_planned_rate=installed / opportunities,
        release_coverage=elapsed_slots / opportunities,
        p50_ms=quantile(times, 0.5),
        p95_ms=quantile(times, 0.95),
        lp_count=sum(costs),
        lp_requests=len(costs),
        **skips,
        sim_steps=sum(e["steps"] for e in members),
        median_terminal_position_m=quantile(
            [e["terminal_position_m"] for e in members], 0.5
        ),
        median_terminal_speed_mps=quantile(
            [e["terminal_speed_mps"] for e in members], 0.5
        ),
        **violations,
    )


def fixed_summary(records):
    check(records, "Missing same-input decisions")
    for r in records:
        check(
            r["task"] in TASKS and type(r["match"]) is bool,
            "Invalid fixed decision outcome",
        )
        check(
            all(count(r[k]) for k in ("atcs_lps", "paces_lps", "exhaustive_lps")),
            "Invalid candidate LP count",
        )
        for k in ("objective_error", "control_error"):
            check(r[k] is None or (finite(r[k]) and r[k] >= 0), f"Invalid {k}")
    groups = {}
    for task in [*TASKS, "all"]:
        data = [r for r in records if r["task"] == task or task == "all"]
        check(data, f"Missing fixed decisions for {task}")
        groups[task] = dict(
            decisions=len(data),
            match=sum(r["match"] for r in data),
            max_objective_error=max(
                (
                    r["objective_error"]
                    for r in data
                    if r["objective_error"] is not None
                ),
                default=None,
            ),
            max_control_error=max(
                (r["control_error"] for r in data if r["control_error"] is not None),
                default=None,
            ),
            **{
                k: sum(r[k] for r in data)
                for k in ("atcs_lps", "paces_lps", "exhaustive_lps")
            },
        )
    return groups


def table(rows, out):
    lines = [
        r"\begin{table}[t]\centering\footnotesize",
        r"\caption{Simulated quadrotor on a desktop processor, primary order. "
        r"P95 is measured planning latency (ms). On time counts timely returns over elapsed releases. "
        r"Success is per start. Viol. counts raw/applied command-envelope and actual motor/torque limit events.}",
        r"\label{tab:atcs-quad}\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}rlrrrr@{}}\toprule",
        r"Budget & Search & P95 & On time & Success & Viol.\\\midrule",
    ]
    for task, label in TASKS.items():
        lines.append(r"\multicolumn{6}{@{}l}{\textit{" + label + r"}}\\")
        for r in rows:
            if r["task"] != task or r["order"] != "primary":
                continue
            p95 = "--" if r["p95_ms"] is None else f"{r['p95_ms']:.2f}"
            lines.append(
                f"{r['budget_ms']} & {LABELS[r['method']]} & {p95} & "
                f"{r['on_time']}/{r['elapsed_releases']} & {r['success']}/{r['runs']} & "
                + "/".join(str(r[f"{signal}_events"]) for signal in SIGNALS)
                + r"\\"
            )
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    (out / "table.tex").write_text("\n".join(lines) + "\n")


def paper_table(rows, out):
    """Pair the two searches in each cell at the manuscript's fixed print width."""
    primary = {
        (r["budget_ms"], r["method"]): r
        for r in rows
        if r["task"] == "all" and r["order"] == "primary"
    }
    applied, measured, torques = (
        sum(r[f"{s}_events"] for r in primary.values())
        for s in ("applied", "actual", "torque")
    )
    lines = [
        r"\begin{table}[t]\centering\footnotesize",
        r"\caption{Vertical flight in simulation. Each pair gives ATCS $\to$ ATCS with PACES on the same desktop. "
        r"On time uses all elapsed releases. Capture counts successful trials. Raw counts command-limit events. "
        + f"Applied, motor and torque violations total {applied}, {measured} and {torques}.}}",
        r"\label{tab:atcs-flight}\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}rrrrr@{}}\toprule",
        r"Budget (ms) & P95 (ms) & On time (\%) & Capture / 12 & Raw\\\midrule",
    ]
    for budget in sorted(set(k[0] for k in primary)):
        pair = [primary[budget, m] for m in METHODS]
        fields = [str(budget)]
        for key, factor, digits in (
            ("p95_ms", 1, 1),
            ("on_time_rate", 100, 1),
            ("success", 1, 0),
            ("raw_events", 1, 0),
        ):
            values = [
                f"{r[key] * factor:.{digits}f}" if r[key] is not None else r"\text{--}"
                for r in pair
            ]
            fields.append("$" + r"\to".join(values) + "$")
        lines.append(" & ".join(fields) + r"\\")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    (out / "main_table.tex").write_text("\n".join(lines) + "\n")


def report(data, out):
    proto = json.loads((data / "protocol.json").read_text())
    episodes = read_jsonl(data / "episodes.jsonl.gz")
    fixed = json.loads((data / "fixed.json").read_text())
    slots = audit(proto, episodes)
    oracle = fixed_summary(fixed["decisions"])
    n_fixed = fixed["protocol"]["slots_per_case"]
    fixed_keys = [(r["case_id"], r["task"], r["slot"]) for r in fixed["decisions"]]
    expected_fixed = {
        (c["case_id"], c["task"], slot)
        for c in proto["cases"]
        for slot in range(n_fixed)
    }
    check(
        set(fixed_keys) == expected_fixed and len(fixed_keys) == len(expected_fixed),
        "The matched-input oracle has missing or duplicate decisions",
    )
    fixture = fixed["terminal_switch_fixture"]
    check(
        len(fixture) == 2
        and all(r["case_id"] == "terminal-switch-fixture" for r in fixture)
        and any(r["branch"] == "C2" for r in fixture),
        "Missing terminal-switch check",
    )
    rows = []
    for order in ("primary", "reverse"):
        for task in [*proto["tasks"], "all"]:
            for budget in sorted(proto["budgets_ms"]):
                for mode in METHODS:
                    members = [
                        e
                        for e in episodes
                        if e["order"] == order
                        and e["budget_ms"] == budget
                        and e["method"] == mode
                        and (task == "all" or e["task"] == task)
                    ]
                    rows.append(stats(members, task, order, budget, mode, slots))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", rows)
    summary = {
        "environment": "level vertical quadrotor simulation with measured desktop planning latency",
        "failed_returns_by_reason": dict(
            Counter(
                r.get("reason", "unspecified")
                for e in episodes
                for r in e["logs"]
                if r["status"] == "failed"
            )
        ),
        "violation_definitions": {
            "raw_events": "Contiguous excursions of any requested motor thrust outside the study command envelope, before saturation.",
            "applied_events": "Contiguous excursions of the saturated per-motor command outside the same study envelope.",
            "actual_events": "Contiguous excursions of any simulated, lagged motor thrust outside its physical force box.",
            "torque_events": "Contiguous excursions of the torque mixed from simulated motor forces beyond any roll, pitch or yaw axis limit. Equal nominal forces give zero torque in level vertical motion.",
            "study_command_bounds_per_motor_N": [
                v / 4 for v in proto["model"]["thrust_bounds"]
            ],
            "tolerance": proto["actuator_tolerance"],
        },
        "fixed": oracle,
        "terminal_switch_fixture": {
            "decisions": len(fixture),
            "match": sum(r["match"] for r in fixture),
            "branches": [r["branch"] for r in fixture],
        },
        "closed_loop": rows,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    draw(
        [r for r in rows if r["order"] == "primary" and r["task"] != "all"],
        METHODS,
        LABELS,
        out,
    )
    table(rows, out)
    paper_table(rows, out)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report(args.data, args.out)
