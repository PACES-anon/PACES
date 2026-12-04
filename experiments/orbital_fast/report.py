"""Rebuild orbital optimization comparisons from real measured/replayed records.

The reference model, constraints and strict success rule are unchanged. Every
latency statistic includes all submitted requests unless explicitly labelled
valid-only or first-request. Candidate, auxiliary and canonical LP calls are
reported separately; no outcome is inferred from timing alone.
"""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from . import design
from .run import BUDGETS, CONSTRAINT_TOL, METHODS, ORDERS, command

LABELS = {
    "legacy_atcs": "ATCS",
    "legacy_screen": "ATCS + envelope bounds",
    "atcs": "Native ATCS",
    "screen": "PACES + prefix LP",
}
COLORS = {
    "legacy_atcs": "#AEB8C0",
    "legacy_screen": "#677785",
    "atcs": "#7D98AC",
    "screen": "#313B5A",
}
COMPARISONS = (
    ("same_backend", "atcs", "screen"),
    ("previous_screen", "legacy_screen", "screen"),
    ("backend_only", "legacy_atcs", "atcs"),
)
DISPATCH_METHODS = ("atcs", "screen")


def read(folder):
    protocol = json.loads((folder / "protocol.json").read_text())
    optimized = any("/orbital_fast/" in key for key in protocol["sources_sha256"])
    with gzip.open(folder / "episodes.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if not optimized:
        for row in rows:
            row["method"] = "legacy_" + row["method"]
            row["cohort"] = "original"
            row["seed"] = next(
                c.seed for c in design.cases("original") if c.case_id == row["case_id"]
            )
    return rows


def lp_counts(record):
    total = int(record.get("solved_lps", 0))
    diag = record.get("diagnostics") or {}
    if not diag:
        return total, 0, 0
    counts = tuple(
        int(diag.get(key, 0))
        for key in ("candidate_lps", "auxiliary_lps", "canonical_lps")
    )
    if min(counts) < 0 or sum(counts) != total:
        raise ValueError(
            f"LP accounting does not match recorded total: {counts} vs {total}"
        )
    return counts


def validate(rows, immediate=False, allow_partial=False, methods=METHODS):
    cases = {c.case_id: c for c in design.cases()}
    expected = {
        (c.case_id, m, b, o)
        for c in cases.values()
        for m in methods
        for b, o in (
            [(0, "immediate")] if immediate else itertools.product(BUDGETS, ORDERS)
        )
    }
    actual = [(r["case_id"], r["method"], r["budget_ms"], r["order"]) for r in rows]
    if len(set(actual)) != len(actual) or set(actual) - expected:
        raise ValueError("Duplicate or unknown campaign records")
    complete = set(actual) == expected
    if not complete and not allow_partial:
        raise ValueError(f"Incomplete campaign: {len(actual)}/{len(expected)} episodes")
    if not immediate:
        primary = [item[:3] for item in actual if item[3] == "primary"]
        reverse = [item[:3] for item in actual if item[3] == "reverse"]
        if reverse and primary[::-1] != reverse:
            raise ValueError("Repeat is not the exact reverse timing order")
    for row in rows:
        c = cases[row["case_id"]]
        if (row["cohort"], row["seed"]) != (c.cohort, c.seed):
            raise ValueError("Case/seed/cohort pairing changed")
        if row["immediate"] != immediate:
            raise ValueError("Immediate and measured conventions mixed")
        strict = bool(
            row["terminal"] == "completed"
            and row["terminal_set_member"]
            and row["state_violating_samples"] == 0
            and row["input_violating_segments"] == 0
        )
        if bool(row["success"]) != strict:
            raise ValueError("Recorded strict success differs from its frozen rule")
        for q in row["logs"]:
            if q.get("elapsed_ns") is not None:
                lp_counts(q)
            if q["delivered"] and (
                "inputs" not in q
                or (not immediate and q["elapsed_ns"] > row["budget_ms"] * 1e6)
            ):
                raise ValueError("Non-timely or invalid queue was installed")
    return {
        "complete": complete,
        "episodes": len(actual),
        "expected_episodes": len(expected),
    }


def dispatch_records(folder, allow_partial=False):
    protocol = json.loads((folder / "protocol.json").read_text())
    if protocol.get("execution_policy") != "fresh_nominal":
        raise ValueError("Dispatch validation requires declared fresh_nominal execution")
    if set(protocol.get("methods", [])) != set(DISPATCH_METHODS):
        raise ValueError("Dispatch validation requires the same native ATCS/PACES backend")
    rows = read(folder)
    coverage = validate(rows, allow_partial=allow_partial, methods=DISPATCH_METHODS)
    coverage.update(
        {
            "execution_policy": "fresh_nominal",
            "scope": "Execution-policy validation reuses the same original/new disturbance streams; not an independent holdout",
            "data_sha256": hashlib.sha256(
                (folder / "episodes.jsonl.gz").read_bytes()
            ).hexdigest(),
        }
    )
    return rows, coverage


def quantile(values, q):
    return float(np.quantile(values, q)) if values else None


def cone_events(row):
    states = np.asarray(row["sample_states"])
    violations = []
    for slot in range(1, len(states)):
        h, b = design.cone(slot)
        violations.append(
            float(np.max(h @ states[slot] - b, initial=0)) > CONSTRAINT_TOL
        )
    if sum(violations) != row["state_violating_samples"]:
        raise ValueError("Recomputed sampled cone counts differ")
    terminal = int(
        row["terminal"] == "completed" and bool(violations) and violations[-1]
    )
    return terminal, sum(violations) - terminal


def raw_input_events(row):
    segments = np.asarray(row["raw_segments"]).reshape(-1, 5)
    excess = np.maximum(abs(segments[:, -3:]).max(axis=1) - 1.0, 0.0)
    violating = excess > CONSTRAINT_TOL
    if int(violating.sum()) != row["input_violating_segments"]:
        raise ValueError("Recomputed raw-input violation counts differ")
    if abs(float(excess.max(initial=0.0)) - row["peak_input_violation"]) > 1e-12:
        raise ValueError("Recomputed peak raw-input violation differs")
    return float(segments[violating, 1].sum()), float(excess.max(initial=0.0))


def aggregate(rows):
    result = []
    keys = sorted(
        {(r["cohort"], r["order"], r["budget_ms"], r["method"]) for r in rows}
    )
    for cohort, order, budget, method in keys:
        group = [
            r
            for r in rows
            if (r["cohort"], r["order"], r["budget_ms"], r["method"])
            == (cohort, order, budget, method)
        ]
        logs = [q for r in group for q in r["logs"]]
        submitted = [q for q in logs if q.get("elapsed_ns") is not None]
        latency = [q["elapsed_ns"] / 1e6 for q in submitted]
        valid = [q for q in submitted if "inputs" in q]
        first = [r["logs"][0] for r in group]
        first_times = [
            q["elapsed_ns"] / 1e6 for q in first if q.get("elapsed_ns") is not None
        ]
        counts = np.asarray([lp_counts(q) for q in submitted], dtype=int).sum(axis=0)
        first_counts = np.asarray([lp_counts(q) for q in first], dtype=int).sum(axis=0)
        installed = sum(q["delivered"] for q in logs)
        statuses = [q["status"] for q in logs]
        cone = [cone_events(r) for r in group]
        raw = [raw_input_events(r) for r in group]
        result.append(
            {
                "cohort": cohort,
                "order": order,
                "budget_ms": budget,
                "method": method,
                "episodes": len(group),
                "success": sum(r["success"] for r in group),
                "success_fraction": sum(r["success"] for r in group) / len(group),
                "completed": sum(r["terminal"] == "completed" for r in group),
                "completion_fraction": sum(r["terminal"] == "completed" for r in group)
                / len(group),
                "terminal_members": sum(r["terminal_set_member"] for r in group),
                "released": len(logs),
                "submitted": len(submitted),
                "valid": len(valid),
                "installed": installed,
                "useful_fraction": installed / len(logs),
                "mean_episode_useful_fraction": float(
                    np.mean(
                        [
                            sum(q["delivered"] for q in r["logs"]) / len(r["logs"])
                            for r in group
                        ]
                    )
                ),
                "clock_timely": None
                if budget == 0
                else sum(q["elapsed_ns"] <= budget * 1e6 for q in submitted),
                "p50_ms": quantile(latency, 0.5),
                "p95_ms": quantile(latency, 0.95),
                "p99_ms": quantile(latency, 0.99),
                "max_ms": max(latency),
                "valid_p95_ms": quantile([q["elapsed_ns"] / 1e6 for q in valid], 0.95),
                "first_p50_ms": quantile(first_times, 0.5),
                "first_p95_ms": quantile(first_times, 0.95),
                "first_max_ms": max(first_times),
                "first_valid": sum("inputs" in q for q in first),
                "first_installed": sum(q["delivered"] for q in first),
                "candidate_lps": int(counts[0]),
                "auxiliary_lps": int(counts[1]),
                "canonical_lps": int(counts[2]),
                "total_lps": int(counts.sum()),
                "first_candidate_lps": int(first_counts[0]),
                "first_auxiliary_lps": int(first_counts[1]),
                "first_canonical_lps": int(first_counts[2]),
                "late": statuses.count("late"),
                "infeasible": statuses.count("infeasible"),
                "search_limit": statuses.count("search_limit"),
                "busy": statuses.count("busy"),
                "c1": sum(q.get("branch") == "C1" for q in valid),
                "c2": sum(q.get("branch") == "C2" for q in valid),
                "state_violations": sum(r["state_violating_samples"] for r in group),
                "terminal_cone_violating_episodes": sum(v[0] for v in cone),
                "nonterminal_cone_violating_samples": sum(v[1] for v in cone),
                "raw_input_violations": sum(
                    r["input_violating_segments"] for r in group
                ),
                "raw_input_violating_episodes": sum(
                    r["input_violating_segments"] > 0 for r in group
                ),
                "raw_input_violation_duration_s": sum(v[0] for v in raw),
                "peak_raw_input_excess_normalized": max(v[1] for v in raw),
                "peak_raw_acceleration_excess_m_s2": max(v[1] for v in raw)
                * design.model()["acceleration_scale_m_s2"],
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


def comparisons(summary):
    table = {(r["cohort"], r["order"], r["budget_ms"], r["method"]): r for r in summary}
    rows = []
    for cohort, order, budget in sorted({key[:3] for key in table}):
        for label, baseline, selected in COMPARISONS:
            if (cohort, order, budget, baseline) not in table or (
                cohort,
                order,
                budget,
                selected,
            ) not in table:
                continue
            a, b = (table[cohort, order, budget, m] for m in (baseline, selected))
            rows.append(
                {
                    "comparison": label,
                    "cohort": cohort,
                    "order": order,
                    "budget_ms": budget,
                    "baseline": baseline,
                    "selected": selected,
                    "baseline_p95_ms": a["p95_ms"],
                    "selected_p95_ms": b["p95_ms"],
                    "p95_reduction_percent": 100 * (1 - b["p95_ms"] / a["p95_ms"]),
                    "first_p95_reduction_percent": 100
                    * (1 - b["first_p95_ms"] / a["first_p95_ms"]),
                    "effective_delivery_gain_points": 100
                    * (b["useful_fraction"] - a["useful_fraction"]),
                    "success_gain_count": b["success"] - a["success"],
                    "completion_gain_count": b["completed"] - a["completed"],
                    "baseline_released": a["released"],
                    "selected_released": b["released"],
                    "baseline_installed": a["installed"],
                    "selected_installed": b["installed"],
                    "baseline_success": a["success"],
                    "selected_success": b["success"],
                    "baseline_completed": a["completed"],
                    "selected_completed": b["completed"],
                    "baseline_raw_violations": a["raw_input_violations"],
                    "selected_raw_violations": b["raw_input_violations"],
                    "episodes_per_method": a["episodes"],
                    "scope": "Closed-loop measurements: independently delayed trajectories can visit different inputs",
                }
            )
    return rows


def raw_diagnosis(rows):
    """Reconstruct actual dispatched feedback, without resolving any plan."""
    model = design.model()
    events = []
    for row in rows:
        delivered = [q for q in row["logs"] if q["delivered"]]
        count = 0
        if len(row["segments"]) != len(row["raw_segments"]):
            raise ValueError("Raw and applied segment traces differ in length")
        for applied, raw in zip(row["segments"], row["raw_segments"]):
            t, duration = raw[:2]
            if np.max(abs(np.asarray(raw[:2]) - applied[:2]), initial=0) > 1e-10:
                raise ValueError("Raw and applied segment clocks differ")
            slot = int(np.floor(t / model["dt_s"] + 1e-9))
            offset = t - slot * model["dt_s"]
            queue = next(
                (q for q in reversed(delivered) if q["install_s"] <= t + 1e-9),
                None,
            )
            reconstructed, kind = command(
                model, queue, slot, np.asarray(applied[2:8]), offset
            )
            requested = np.asarray(raw[-3:])
            if np.max(abs(reconstructed - requested)) > 1e-9:
                raise ValueError("Dispatched feedback reconstruction differs")
            if np.max(abs(np.clip(requested, -1, 1) - applied[-3:])) > 1e-12:
                raise ValueError("Logged applied input differs from the frozen limiter")
            excess = max(0.0, float(np.max(abs(requested))) - 1.0)
            if excess <= CONSTRAINT_TOL:
                continue
            count += 1
            index = slot - queue["slot"] if queue is not None else None
            nominal = (
                np.asarray(queue["inputs"][index])
                if kind == "active"
                else np.zeros(3)
            )
            feedback = requested - nominal
            axis = int(np.argmax(abs(requested)))
            events.append(
                {
                    "case_id": row["case_id"],
                    "cohort": row["cohort"],
                    "method": row["method"],
                    "budget_ms": row["budget_ms"],
                    "order": row["order"],
                    "slot": slot,
                    "segment_start_s": t,
                    "segment_duration_s": duration,
                    "offset_within_slot_ms": 1000 * offset,
                    "queue_age_samples": index,
                    "queue_horizon": queue["horizon"] if queue is not None else None,
                    "peak_axis": axis,
                    "nominal_on_peak_axis": float(nominal[axis]),
                    "feedback_on_peak_axis": float(feedback[axis]),
                    "requested_on_peak_axis": float(requested[axis]),
                    "peak_excess_normalized": excess,
                    "peak_excess_m_s2": excess * model["acceleration_scale_m_s2"],
                    "applied_input_inf_norm": float(np.max(abs(np.asarray(applied[-3:])))),
                }
            )
        if count != row["input_violating_segments"]:
            raise ValueError("Feedback diagnosis omitted a raw violation")
    return events


def write_csv(path, rows):
    if not rows:
        path.unlink(missing_ok=True)
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paper_table(
    summary, out, baseline="atcs", selected="screen", filename="paper_table.tex",
    fresh_dispatch=False,
):
    lookup = {
        (r["cohort"], r["budget_ms"], r["method"]): r
        for r in summary
        if r["order"] == "primary"
    }
    desc = (
        "Same native backend: ATCS $\\to$ PACES with prefix LP bounds"
        if baseline == "atcs"
        else (
            "Envelope screening $\\to$ native PACES with prefix LP bounds"
            if baseline == "legacy_screen"
            else "ATCS: standard $\\to$ native solver interface"
        )
    )
    if fresh_dispatch:
        desc += ". Shared fresh-nominal dispatch"
    label = "orbital-dispatch" if fresh_dispatch else "orbital-fast"
    lines = [
        r"\begin{table}[t]\centering\scriptsize",
        r"\caption{"
        + desc
        + r". Primary order, 12 streams per set. Del.: installed/released; Comp./Strict: completed/strictly successful episodes; Raw: pre-limit input-violating segments.}",
        r"\label{tab:" + label
        + ("" if filename in ("paper_table.tex", "dispatch_paper_table.tex") else "-" + baseline.replace("_", "-"))
        + r"}\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
        r"Set & ms & P95 (ms) & Del. (\%) & Comp. & Strict & Raw\\\midrule",
    ]
    for co, budget in itertools.product(design.COHORTS, BUDGETS):
        if (co, budget, baseline) not in lookup or (co, budget, selected) not in lookup:
            continue
        a, b = (lookup[co, budget, m] for m in (baseline, selected))
        lines.append(
            f"{co.capitalize()} & {budget} & ${a['p95_ms']:.1f}\\to{b['p95_ms']:.1f}$ & ${100 * a['useful_fraction']:.1f}\\to{100 * b['useful_fraction']:.1f}$ & ${a['completed']}\\to{b['completed']}$ & ${a['success']}\\to{b['success']}$ & ${a['raw_input_violations']}\\to{b['raw_input_violations']}$"
            + r"\\"
        )
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    (out / filename).write_text("\n".join(lines) + "\n")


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


def metric_axis(ax, summary, field, ylabel, title, methods, factor=1):
    table = {(r["cohort"], r["budget_ms"], r["order"], r["method"]): r for r in summary}
    groups = [
        (co, b)
        for co, b in itertools.product(design.COHORTS, BUDGETS)
        if any((co, b, "primary", m) in table for m in methods)
    ]
    if not groups:
        ax.set_visible(False)
        return
    offsets = np.linspace(-0.22, 0.22, len(methods)) if len(methods) > 1 else [0.0]
    values = []
    for i, (co, budget) in enumerate(groups):
        for order, marker, dx in (("primary", "o", -0.018), ("reverse", "|", 0.018)):
            xx, yy = [], []
            for offset, method in zip(offsets, methods):
                record = table.get((co, budget, order, method))
                if record is None or record[field] is None:
                    continue
                x, y = i + offset + dx, record[field] * factor
                xx.append(x)
                yy.append(y)
                values.append(y)
                ax.plot(
                    x,
                    y,
                    marker=marker,
                    ls="",
                    ms=4.4 if order == "primary" else 5,
                    mew=1.0,
                    c=COLORS[method],
                    zorder=3,
                )
            ax.plot(
                xx,
                yy,
                color="#C3CCD3",
                lw=0.6,
                ls="-" if order == "primary" else ":",
                zorder=1,
            )
    ax.set(
        xticks=range(len(groups)),
        xticklabels=[f"{co.capitalize()}\n{budget}" for co, budget in groups],
        xlabel="Disturbance set / budget (ms)",
        ylabel=ylabel,
        xlim=(-0.5, len(groups) - 0.5),
    )
    ax.set_title(title, loc="left")
    if field.endswith("fraction"):
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 50, 100])
    else:
        positive = [x for x in values if x > 0]
        if positive and max(positive) / min(positive) >= 6:
            from matplotlib.ticker import ScalarFormatter

            ax.set_yscale("log")
            ticks = [
                v
                for v in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
                if min(positive) * 0.7 <= v <= max(positive) * 1.3
            ]
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.set_ylabel(ylabel + ", log scale")
        else:
            ax.set_ylim(0, max(values, default=1) * 1.15 + 1)
    ax.grid(axis="y", c="#E8EDF0", lw=0.6)
    ax.set_axisbelow(True)


def figures(summary, rows, out, prefix="orbital_fast", show_certificate=True):
    style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    methods = tuple(
        m
        for m in ("legacy_screen", "atcs", "screen")
        if any(r["method"] == m for r in summary)
    )
    handles = [
        Line2D([], [], marker="o", c=COLORS[m], label=LABELS[m], lw=1, ms=4)
        for m in methods
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.05), layout="constrained")
    for ax, field, ylabel, title, factor in (
        (axes[0], "p95_ms", "Planning P95 (ms)", "(a) Planning latency", 1),
        (
            axes[1],
            "useful_fraction",
            "Installed / released (%)",
            "(b) Useful delivery",
            100,
        ),
        (axes[2], "success_fraction", "Strict success (%)", "(c) Rendezvous", 100),
    ):
        metric_axis(ax, summary, field, ylabel, title, methods, factor)
    fig.legend(
        handles=handles, loc="outside upper center", ncols=3, frameon=False, fontsize=7
    )
    for ext in ("pdf", "png"):
        fig.savefig(
            out / f"{prefix}_compact.{ext}",
            dpi=250,
            metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)
    methods = tuple(m for m in METHODS if any(r["method"] == m for r in summary))
    handles = [
        Line2D([], [], marker="o", c=COLORS[m], label=LABELS[m], lw=1, ms=4)
        for m in methods
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.55), layout="constrained")
    for ax, field, ylabel, title, factor in (
        (
            axes[0, 0],
            "first_p95_ms",
            "First-request P95 (ms)",
            "(a) Empty-queue initialization",
            1,
        ),
        (axes[0, 1], "p95_ms", "Planning P95 (ms)", "(b) Every submitted request", 1),
        (
            axes[1, 0],
            "useful_fraction",
            "Installed / released (%)",
            "(c) Useful delivery",
            100,
        ),
        (axes[1, 1], "success_fraction", "Strict success (%)", "(d) Rendezvous", 100),
    ):
        metric_axis(ax, summary, field, ylabel, title, methods, factor)
    fig.legend(
        handles=handles, loc="outside upper center", ncols=2, frameon=False, fontsize=7
    )
    for ext in ("pdf", "png"):
        fig.savefig(
            out / f"{prefix}.{ext}",
            dpi=250,
            metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)
    paper_figure(summary, out, prefix)
    first = next(
        (
            q
            for r in rows
            if r["method"] == "screen"
            for q in r["logs"]
            if q["slot"] == 0
            and "inputs" in q
            and any(
                b.get("usable") for b in q.get("diagnostics", {}).get("prefixes", [])
            )
        ),
        None,
    )
    if first is not None and show_certificate:
        certificate_figure(first, out)


def paper_figure(summary, out, prefix="orbital_fast"):
    """One-column R-AL panel; exact delivery fractions remain in the CSV/table."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    methods = ("atcs", "screen")
    if any(not any(r["method"] == m for r in summary) for m in methods):
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.8), layout="constrained")
    for ax, field, ylabel, title, factor in (
        (axes[0], "p95_ms", "P95 (ms)", "(a)", 1),
        (axes[1], "useful_fraction", "Delivered (%)", "(b)", 100),
    ):
        metric_axis(ax, summary, field, ylabel, title, methods, factor)
        labels = [
            tick.get_text().replace("Original\n", "O·").replace("New\n", "N·")
            for tick in ax.get_xticklabels()
        ]
        ax.set_xticks(ax.get_xticks(), labels)
        ax.set_xlabel("Set / budget (ms)", fontsize=7)
        ax.set_ylabel(ax.get_ylabel().replace(", log scale", ", log"), fontsize=7)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            c=COLORS[m],
            lw=1,
            ms=3,
            label="Native ATCS" if m == "atcs" else "PACES + prefix LP",
        )
        for m in methods
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncols=2,
        frameon=False,
        fontsize=6.5,
        handlelength=1.4,
        columnspacing=1.0,
    )
    for ext in ("pdf", "png"):
        fig.savefig(
            out / f"{prefix}_paper.{ext}",
            dpi=250,
            metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


def certificate_figure(first, out):
    import matplotlib.pyplot as plt

    upper = first["objective"]
    state = np.asarray(first["observation"])
    initial = float(abs(state - design.reference(0)) @ design.model()["q"])
    horizon = np.arange(
        1, min(design.model()["cap"], int(np.ceil(upper - initial)) + 1) + 1
    )
    prefix = np.full(horizon.shape, np.nan)
    for bound in first["diagnostics"]["prefixes"]:
        if bound["usable"]:
            value = horizon + bound["lower_cost"]
            valid = horizon >= bound["horizon"]
            prefix[valid] = np.fmax(prefix[valid], value[valid])
    fig, ax = plt.subplots(figsize=(3.45, 2.0), layout="constrained")
    ax.plot(horizon, horizon + initial, c="#9AA9B5", lw=1, label="Time + initial cost")
    ax.plot(horizon, prefix, c=COLORS["screen"], lw=1.3, label="Prefix LP certificate")
    ax.axhline(upper, c="#7B6256", lw=0.9, ls="--", label="Feasible incumbent")
    ax.set(
        xlabel="Candidate horizon",
        ylabel="Objective lower bound",
        xlim=(1, horizon[-1]),
    )
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.grid(axis="y", c="#E8EDF0", lw=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(
            out / f"prefix_certificate.{ext}",
            dpi=250,
            metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


def audit_counts(folder, allow_partial=False):
    protocol = json.loads((folder / "audit_summary.json").read_text())
    if protocol["failures"] or (not protocol["complete"] and not allow_partial):
        raise ValueError("Same-input report requires a complete, passing audit")
    counts = {
        m: {
            "method": m,
            "unique_inputs": 0,
            "valid": 0,
            "candidate_lps": 0,
            "auxiliary_lps": 0,
            "canonical_lps": 0,
            "total_lps": 0,
        }
        for m in (*METHODS, "exhaustive")
    }
    with gzip.open(folder / "audit.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if not row["match"]:
                raise ValueError(
                    "Cannot report an unsuccessful complete-sequence audit as agreement"
                )
            for method, result in row["results"].items():
                c = counts[method]
                c["unique_inputs"] += 1
                c["valid"] += result["status"] == "valid"
                native, auxiliary, canonical = lp_counts(result)
                for key, value in (
                    ("candidate_lps", native),
                    ("auxiliary_lps", auxiliary),
                    ("canonical_lps", canonical),
                    ("total_lps", native + auxiliary + canonical),
                ):
                    c[key] += value
    return list(counts.values())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--immediate", type=Path)
    cli.add_argument("--audit", type=Path)
    cli.add_argument("--dispatch", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--allow-partial", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read(args.data)
    coverage = validate(rows, allow_partial=args.allow_partial)
    summary = aggregate(rows)
    write_csv(args.out / "summary.csv", summary)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    write_csv(args.out / "comparisons.csv", comparisons(summary))
    write_csv(args.out / "raw_input_diagnosis.csv", raw_diagnosis(rows))
    if args.immediate:
        immediate = read(args.immediate)
        coverage["immediate"] = validate(
            immediate, immediate=True, allow_partial=args.allow_partial
        )
        write_csv(args.out / "immediate_summary.csv", aggregate(immediate))
    if args.audit:
        write_csv(
            args.out / "same_input_summary.csv",
            audit_counts(args.audit, args.allow_partial),
        )
    for baseline, filename in (
        ("atcs", "paper_table.tex"),
        ("legacy_screen", "previous_screen_table.tex"),
        ("legacy_atcs", "backend_table.tex"),
    ):
        paper_table(
            summary,
            args.out,
            baseline,
            "atcs" if baseline == "legacy_atcs" else "screen",
            filename,
        )
    figures(summary, rows, args.out)
    if args.dispatch:
        dispatch, coverage["dispatch"] = dispatch_records(
            args.dispatch, args.allow_partial
        )
        dispatch_summary = aggregate(dispatch)
        write_csv(args.out / "dispatch_summary.csv", dispatch_summary)
        (args.out / "dispatch_summary.json").write_text(
            json.dumps(dispatch_summary, indent=2, allow_nan=False) + "\n"
        )
        write_csv(args.out / "dispatch_comparisons.csv", comparisons(dispatch_summary))
        paper_table(
            dispatch_summary, args.out, filename="dispatch_paper_table.tex",
            fresh_dispatch=True,
        )
        figures(
            dispatch_summary, dispatch, args.out, prefix="orbital_dispatch",
            show_certificate=False,
        )
    coverage.update(
        {
            "data_sha256": hashlib.sha256(
                (args.data / "episodes.jsonl.gz").read_bytes()
            ).hexdigest(),
            "p95_scope": "All submitted requests, including infeasible or search-limit returns",
            "first_request_scope": "One unchanged initial state, repeated empty-queue requests; not different initial states",
            "figure_markers": "Circle: primary order. Vertical tick: reverse order.",
            "comparison_scope": "Closed-loop comparisons can use different feedback inputs due to actual dispatch delay; same-input LP savings belong to the separate audit",
            "raw_input_diagnosis": "Every raw and applied command reconstructed from the installed queue, recorded state, frozen feedback gain and limiter; only violating segments exported",
            "certificate_figure": "Recorded dual lower bounds extended only to horizons at or beyond each valid prefix; not candidate primal costs",
        }
    )
    (args.out / "report_protocol.json").write_text(
        json.dumps(coverage, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
