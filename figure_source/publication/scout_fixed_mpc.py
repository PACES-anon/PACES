"""Post-hoc Scout figures from complete, independently checked study archives.

This file is outside the frozen controller registry. It never calls a solver,
changes a controller, selects a horizon, or manufactures plotting values.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METHODS = ("full", "paces", "fixed")
LABELS = {"full": "Full scan", "paces": "PACES", "fixed": "Fixed MPC"}
COLORS = {"full": "#8DA9CA", "paces": "#39376B", "fixed": "#A26345"}
MARKERS = {"full": "s", "paces": "o", "fixed": "D"}
LINES = {"full": ":", "paces": "-", "fixed": "--"}
GROUPS = (("primary", 50), ("primary", 100), ("reverse", 50), ("reverse", 100))
STEM = "scout_fixed_mpc"
COMPACT_STEM = "scout_fixed_mpc_compact"
COURSE = ROOT/"figures/scout_return_course.pdf"


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Expected finite {label}")
    return float(value)


def rows_from_report(report, phase="measured"):
    """Copy all report cells and reject reduced or duplicate populations."""
    groups = report["groups"]
    expected = {(phase, order, budget, method) for order, budget in GROUPS for method in METHODS}
    if phase == "immediate":
        expected = {(phase, "primary", 0, method) for method in METHODS}
    keyed = {(g["phase"], g["order"], g["budget_ms"], g["method"]): g for g in groups}
    if len(keyed) != len(groups) or set(keyed) != expected:
        raise ValueError("Keep all methods, budgets, and measured orders")
    per_episode = report["per_episode"]
    if len(per_episode) != (576 if phase == "measured" else 144):
        raise ValueError("The frozen episode census is incomplete")
    rows = []
    order = GROUPS if phase == "measured" else (("primary", 0),)
    for timing_order, budget in order:
        for method in METHODS:
            g = keyed[phase, timing_order, budget, method]
            if g["episodes"] != 48 or g["scheduled_releases"] != 1920:
                raise ValueError("Every group must retain 48 starts and 1,920 releases")
            if (type(g["successes"]) is not int or not 0 <= g["successes"] <= 48
                    or g["success_rate"] != g["successes"]/48):
                raise ValueError("Invalid success numerator")
            if (type(g["useful_deliveries"]) is not int or not 0 <= g["useful_deliveries"] <= 1920
                    or g["effective_delivery_rate"] != g["useful_deliveries"]/1920):
                raise ValueError("Invalid scheduled-release delivery statistic")
            if sum(g[k] for k in ("useful_deliveries", "late", "busy", "error", "unreleased")) != 1920:
                raise ValueError("Every scheduled release must have an outcome")
            row = dict(phase=phase, order=timing_order, budget_ms=budget, method=method,
                       label=LABELS[method], episodes=48, successes=g["successes"],
                       success_rate=g["success_rate"], completed=g["completed"],
                       incomplete=g["incomplete"], scheduled_releases=1920,
                       useful_deliveries=g["useful_deliveries"],
                       effective_delivery_rate=g["effective_delivery_rate"],
                       attempted_requests=g["attempted_requests"],
                       **{key: g[key] for key in ("late", "busy", "error", "unreleased")})
            for key in ("mean_restricted_settle_s", "latency_p50_ms", "latency_p95_ms",
                        "latency_max_ms", "cpu_p95_ms", "mean_recorded_execution_cost",
                        "mean_position_m", "mean_heading_rad", "applied_command_excess",
                        "max_wheel_speed_excess", "max_wheel_acceleration_excess"):
                row[key] = _finite(g[key], key)
            if not 0 <= row["mean_restricted_settle_s"] <= 8:
                raise ValueError("Restricted settling must retain failures at the 8 s cap")
            if not 0 <= row["latency_p50_ms"] <= row["latency_p95_ms"] <= row["latency_max_ms"]:
                raise ValueError("Latency quantiles are inconsistent")
            row["execution_cost_penalized"] = bool(g["execution_cost_penalized"])
            row["mean_execution_cost"] = g["mean_execution_cost"]
            if row["execution_cost_penalized"]:
                if row["mean_execution_cost"] is not None or not row["incomplete"]:
                    raise ValueError("Incomplete execution must retain its penalty")
            else:
                row["mean_execution_cost"] = _finite(row["mean_execution_cost"], "executed cost")
                if row["incomplete"]:
                    raise ValueError("Incomplete episodes cannot be silently dropped from cost")
            rows.append(row)
    return rows


def load_phase(study, phase, design_path, registration_path):
    """Rebuild report statistics and require both independent audit gates."""
    from experiments.scout_fixed_mpc.run import load_archive
    from experiments.scout_fixed_mpc.report import summarize

    archive = study/phase
    _, meta, raw = load_archive(archive, design_path, registration_path, study/"development")
    if meta["phase"] != phase:
        raise ValueError("Wrong phase in requested archive")
    physical = read(archive/"verification.json")
    identity = read(archive/"same_input_check.json")
    if (physical.get("passed") is not True or physical["archive_sha256"] != meta["archive_sha256"]
            or identity.get("passed") is not True or identity["archive_sha256"] != meta["archive_sha256"]
            or identity["audit_sha256"] != digest(archive/"same_input.jsonl.gz")):
        raise ValueError("Publication requires passing, raw-bound physics and same-input audits")
    rebuilt = summarize(raw)
    stored = read(archive/"report/report.json")
    if rebuilt != stored:
        raise ValueError("Stored report does not reproduce from all raw episodes")
    rows = rows_from_report(rebuilt, phase)
    return rebuilt, rows, meta, physical, identity


def resource_description(meta):
    """Use the measured declaration, never infer exclusivity from affinity."""
    scope = meta.get("resource_scope")
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("A publication needs the recorded resource scope")
    shared = meta.get("shared_host_declaration", False)
    idle = meta.get("idle_declaration", False)
    if type(shared) is not bool or type(idle) is not bool or shared == idle:
        raise ValueError("Expected exactly one recorded shared/idle declaration")
    if shared:
        if "shared host" not in scope.lower():
            raise ValueError("Shared-host declaration and scope disagree")
        note = "Shared host; competing tasks present; single CPU affinity."
    else:
        if "idle" not in scope.lower():
            raise ValueError("Idle declaration and scope disagree")
        note = "Operator-declared idle host; single CPU affinity; OS isolation not established."
    return dict(scope=scope.strip(), plot_note=note, shared=shared, idle=idle)


def _csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _style():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"paces-scout-fixed-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    from figure_source.publication.type_style import set_type
    set_type()
    matplotlib.rcParams.update({"axes.edgecolor": "#A9B2BF", "axes.labelcolor": "#272E3B",
        "text.color": "#272E3B", "xtick.color": "#525D6C", "ytick.color": "#525D6C",
        "axes.linewidth": .55, "xtick.major.width": .55, "ytick.major.width": .55,
        "savefig.facecolor": "white", "figure.facecolor": "white"})


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E1E5EB", lw=.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, pad=3)


def render_main(rows, out, formats=("pdf", "svg", "png"), resource_note=None):
    _style()
    import matplotlib.pyplot as plt
    import numpy as np
    keyed = {(r["order"], r["budget_ms"], r["method"]): r for r in rows}
    metrics = (("successes", "Successful starts / 48", "(a) Docking success"),
               ("mean_restricted_settle_s", "Restricted settling (s)", "(b) Time to settle"),
               ("mean_execution_cost", "Physical execution cost", "(c) Executed cost"),
               ("latency_p95_ms", "Request P95 (ms)", "(d) Planning latency"))
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.5 if resource_note else 2.35))
    xs = np.arange(4)
    handles = []
    for ax, (metric, ylabel, title) in zip(axes, metrics, strict=True):
        for i, method in enumerate(METHODS):
            values = [keyed[*group, method][metric] for group in GROUPS]
            ys = [np.nan if value is None else value for value in values]
            line, = ax.plot(xs+(i-1)*.055, ys, color=COLORS[method], marker=MARKERS[method],
                            linestyle=LINES[method], lw=1.1, ms=3.8,
                            mfc=COLORS[method] if method == "paces" else "white", mew=.85,
                            label=LABELS[method])
            if ax is axes[0]:
                handles.append(line)
        ax.set(ylabel=ylabel, xticks=xs, xticklabels=("P50", "P100", "R50", "R100"))
        ax.set_xlim(-.25, 3.25)
        ax.set_title(title, loc="left", pad=8, fontsize=8)
        finite_values = [r[metric] for r in rows if r[metric] is not None]
        ax.set_ylim(0, max(finite_values, default=1.)*1.13 or 1.)
        _clean(ax)
    axes[0].set_ylim(-1.5, 50)
    axes[0].set_yticks((0, 12, 24, 36, 48))
    axes[1].set_ylim(0, 8.35)
    # Resolve the millisecond-scale baselines without hiding the full scan.
    from matplotlib.ticker import ScalarFormatter
    maximum_latency = max(r["latency_p95_ms"] for r in rows)
    axes[3].set_yscale("log")
    axes[3].set_yticks([v for v in (1, 3, 10, 30, 100, 300) if v <= maximum_latency*1.3])
    axes[3].set_ylim(min(r["latency_p95_ms"] for r in rows)*.8, maximum_latency*1.3)
    axes[3].yaxis.set_major_formatter(ScalarFormatter())
    axes[3].minorticks_off()
    axes[3].set_ylabel("Request P95 (ms, log scale)")
    if any(r["execution_cost_penalized"] for r in rows):
        axes[2].text(.5, .98, "Incomplete execution marked ×", transform=axes[2].transAxes,
                     ha="center", va="top", fontsize=6.1, color="#525D6C")
        ymax = axes[2].get_ylim()[1]
        for i, method in enumerate(METHODS):
            for j, group in enumerate(GROUPS):
                if keyed[*group, method]["execution_cost_penalized"]:
                    axes[2].plot(j+(i-1)*.055, .9*ymax, "x", color=COLORS[method], ms=5)
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, 1.02), columnspacing=2, handlelength=2)
    fig.text(.5, .055 if resource_note else .015, "P/R: primary/reverse order · 50/100: compute budget (ms) · same 48 starts in each group",
             ha="center", fontsize=6.7, color="#525D6C")
    if resource_note:
        fig.text(.5, .009, resource_note, ha="center", fontsize=6.3, color="#525D6C")
    fig.subplots_adjust(left=.065, right=.995, top=.79, bottom=.25 if resource_note else .225, wspace=.55)
    for suffix in formats:
        if suffix not in ("pdf", "svg", "png"):
            raise ValueError("Unsupported publication export format")
        fig.savefig(out/f"{STEM}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


def compact_cells(rows):
    """Keep every measured order/budget in the main-text numeric matrix."""
    keyed = {(r["order"], r["budget_ms"], r["method"]): r for r in rows}
    expected = {(*group, method) for group in GROUPS for method in METHODS}
    if len(rows) != 12 or len(keyed) != 12 or set(keyed) != expected:
        raise ValueError("The compact figure requires all 12 measured groups")
    blocks = []
    for metric in ("latency_p95_ms", "successes"):
        matrix = []
        for method in METHODS:
            cells = []
            for group in GROUPS:
                row = keyed[*group, method]
                if row["phase"] != "measured" or row["episodes"] != 48:
                    raise ValueError("Only the full held-out measured population belongs in the matrix")
                if metric == "successes":
                    value = row[metric]
                    if type(value) is not int or not 0 <= value <= 48:
                        raise ValueError("Invalid compact success numerator")
                    cells.append(str(value))
                else:
                    value = _finite(row[metric], metric)
                    if value < 0:
                        raise ValueError("Negative measured latency")
                    cells.append(f"{value:.2f}")
            matrix.append(cells)
        blocks.append(matrix)
    return blocks


def render_compact(rows, out, formats=("pdf", "svg", "png")):
    """Right-hand Fig. 5 panel; the TeX fragment retains the original model PDF."""
    cells = compact_cells(rows)
    _style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.35, 1.72))
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    columns = (.46, .63, .80, .97)
    ax.text(0, .985, "(b) Shared-backend docking", ha="left", va="top", fontsize=8.2)
    for x, label in zip(columns, ("P50", "P100", "R50", "R100"), strict=True):
        ax.text(x, .84, label, ha="center", va="center", fontsize=8)
    ax.plot((0, 1), (.785, .785), color="#A9B2BF", lw=.6, clip_on=False)
    for block, title, heading_y, row_ys in zip(cells,
            ("Request P95 (ms)", "Successful starts / 48"),
            (.725, .345), ((.635, .545, .455), (.255, .165, .075)), strict=True):
        ax.text(0, heading_y, title, ha="left", va="center", fontsize=7.6, color="#525D6C")
        for method, values, y in zip(METHODS, block, row_ys, strict=True):
            ax.plot(.012, y, marker=MARKERS[method], color=COLORS[method], ms=3.6,
                    mfc=COLORS[method] if method == "paces" else "white", mew=.85,
                    clip_on=False)
            ax.text(.045, y, LABELS[method], ha="left", va="center", fontsize=8)
            for x, value in zip(columns, values, strict=True):
                ax.text(x, y, value, ha="center", va="center", fontsize=8)
    ax.plot((0, 1), (.395, .395), color="#E1E5EB", lw=.5, clip_on=False)
    fig.subplots_adjust(left=.012, right=.98, top=.99, bottom=.01)
    for suffix in formats:
        if suffix not in ("pdf", "svg", "png"):
            raise ValueError("Unsupported publication export format")
        fig.savefig(out/f"{COMPACT_STEM}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def write_compact_figure(out, selected_horizon, resource_note):
    """Compose the existing official-model illustration with verified results."""
    if not COURSE.is_file():
        raise FileNotFoundError("The recorded official-model return-course figure is required")
    matrix_path = (Path(out)/f"{COMPACT_STEM}.pdf").resolve()
    try:
        matrix_path = matrix_path.relative_to(ROOT)
    except ValueError:
        pass
    caption = ("Scout Mini. (a) Earlier return course with official meshes: PACES in blue-gray, full scan in copper. "
        "(b) Measured-delay docking, 48 held-out starts per group; fixed "
        f"$N={selected_horizon}$ selected on development data. "
        "P/R: timing order; 50/100: budget [ms]. All starts and attempted requests are retained. " + resource_note)
    lines = [r"\begin{figure*}[t]", r"\centering",
        r"\begin{minipage}[t]{.36\textwidth}\vspace{0pt}",
        r"{\sffamily\fontsize{8}{9.5}\selectfont (a) Official Scout Mini model\par}",
        r"\vspace{12pt}",
        r"\includegraphics[width=\linewidth]{figures/scout_return_course.pdf}",
        r"\end{minipage}\hfill",
        r"\begin{minipage}[t]{.61\textwidth}\vspace{0pt}",
        r"\includegraphics[width=\linewidth]{\detokenize{" + str(matrix_path) + "}}",
        r"\end{minipage}", r"\caption{" + caption + "}",
        r"\label{fig:scout}", r"\end{figure*}"]
    (out/"paper_compact_figure.tex").write_text("\n".join(lines)+"\n")
    (out/"compact_caption.txt").write_text(caption+"\n")


def summarize_identity(archive, identity):
    """Stream every audit row; unresolved diagnostics never become equal plans."""
    audit_path = Path(archive)/"same_input.jsonl.gz"
    audit_digest = digest(audit_path)
    if identity.get("passed") is not True or identity.get("failures") != []:
        raise ValueError("Candidate-work reporting requires a passing complete audit")
    if identity.get("audit_sha256") != audit_digest:
        raise ValueError("Same-input audit bytes differ from their checked digest")
    totals = dict(audited_requests=0, matched_plans=0, matching_unresolved=0,
        status_counts={}, source_method_counts={m: 0 for m in METHODS},
        candidate_solves={m: 0 for m in (*METHODS, "fixed_reference")},
        lower_scores_checked=0, evaluated_candidates=0, skipped_candidates=0,
        full_paces_queue_max_error=None, fixed_reference_queue_max_error=None,
        checks={}, maximum_positive_scaled_bound_excess=None)
    with gzip.open(audit_path, "rt") as stream:
        for line_number, line in enumerate(stream, start=1):
            row = json.loads(line)
            status = row.get("status")
            if status not in ("matched_plans", "matching_unresolved"):
                raise ValueError(f"Unexpected audit status at line {line_number}")
            if row.get("passed") is not True or row.get("archive_return_equal") is not True:
                raise ValueError(f"Nonmatching archived return at line {line_number}")
            if row.get("method") not in METHODS:
                raise ValueError("Every audited input must retain its trajectory source method")
            totals["audited_requests"] += 1
            totals[status] += 1
            totals["status_counts"][status] = totals["status_counts"].get(status, 0)+1
            totals["source_method_counts"][row["method"]] += 1
            if not row.get("checks") or any(value is not True for value in row["checks"].values()):
                raise ValueError("A passing identity row must retain successful checks")
            for key in row["checks"]:
                totals["checks"][key] = totals["checks"].get(key, 0)+1
            if status == "matching_unresolved":
                calls = [row[name] for name in (*METHODS, "fixed_reference")]
                if (any("queue" in call or "error" not in call or "error_type" not in call for call in calls)
                        or len({(call["error_type"], call["error"]) for call in calls}) != 1):
                    raise ValueError("Unresolved diagnostics must not contain a recovered-plan claim")
                continue

            screen = row["screen_audit"]
            horizons = screen["horizons"]
            visited = [h["visited"] for h in horizons]
            if not horizons or any(type(value) is not bool for value in visited):
                raise ValueError("Missing or malformed exhaustive screening checks")
            if any(h[key] is not True for h in horizons
                   for key in ("bound_valid", "exclusion_valid", "candidate_matches")):
                raise ValueError("Unsuccessful lower-bound or exclusion diagnostic")
            expected = dict(lower_scores_checked=len(horizons), evaluated_candidates=sum(visited),
                            skipped_candidates=sum(not value for value in visited))
            if any(type(screen[key]) is not int or screen[key] != value for key, value in expected.items()):
                raise ValueError("Screening totals do not agree with all horizon rows")
            for name in (*METHODS, "fixed_reference"):
                count = row[name]["qps"]
                if type(count) is not int or count < 1:
                    raise ValueError("Recovered candidate solve counts must be positive integers")
                totals["candidate_solves"][name] += count
            if (row["full"]["qps"] != expected["lower_scores_checked"]
                    or row["paces"]["qps"] != expected["evaluated_candidates"]
                    or row["fixed"]["qps"] != 1 or row["fixed_reference"]["qps"] != 1
                    or len(row["full_candidate_costs"]) != expected["lower_scores_checked"]):
                raise ValueError("Candidate solve counts and screening work disagree")
            for key, value in expected.items():
                totals[key] += value
            for a, b, key in (("full", "paces", "full_paces_queue_max_error"),
                              ("fixed", "fixed_reference", "fixed_reference_queue_max_error")):
                first, second = row[a], row[b]
                if (first["T"] != second["T"] or first["J"] != second["J"]
                        or first["queue"] != second["queue"]):
                    raise ValueError("Matched-plan record differs in horizon, objective, or complete queue")
                error = _finite(row[key], key)
                if error != 0.:
                    raise ValueError("Exact complete-queue identity must report zero discrepancy")
                totals[key] = max(totals[key] or 0., error)
            bound_excess = _finite(screen["maximum_positive_scaled_bound_excess"], "scaled bound excess")
            if bound_excess < 0:
                raise ValueError("Positive bound excess cannot be negative")
            totals["maximum_positive_scaled_bound_excess"] = max(
                totals["maximum_positive_scaled_bound_excess"] or 0., bound_excess)

    if (totals["audited_requests"] != identity.get("audited_requests")
            or totals["status_counts"] != identity.get("status_counts")
            or totals["audited_requests"] == 0):
        raise ValueError("Streamed audit census differs from same_input_check.json")
    full, paces = (totals["candidate_solves"][method] for method in ("full", "paces"))
    if full-paces != totals["skipped_candidates"]:
        raise ValueError("Saved candidate count differs from audited exclusions")
    totals.update(candidate_solves_saved=full-paces,
        candidate_solve_saving_percent=100*(full-paces)/full if full else None,
        unresolved_requests_with_unrecorded_solve_work=totals["matching_unresolved"],
        candidate_count_scope="Recovered matched_plans only; solve work before unresolved errors was not recorded",
        audit_scope="Every attempted archived input, including repetitions across independent trajectories; no deduplication",
        screen_scope="Recovered-score numerical screening diagnostic; not strict interval certification",
        archive_sha256=identity["archive_sha256"], audit_sha256=audit_digest)
    return totals


def paired_rows(report, initial_cases):
    """Pair by physical start; retain all failures and both orders separately."""
    keyed = {(r["order"], r["budget_ms"], r["case_id"], r["method"]): r for r in report["per_episode"]}
    rows = []
    for order, budget in GROUPS:
        ids = sorted(k[2] for k in keyed if k[:2] == (order, budget) and k[3] == "paces")
        if len(ids) != 48:
            raise ValueError("Paired task contrasts require all 48 starts")
        for case_id in ids:
            p = keyed[order, budget, case_id, "paces"]
            initial = initial_cases[case_id]
            for reference in ("full", "fixed"):
                q = keyed[order, budget, case_id, reference]
                # The frozen report's speed_mps is its terminal endpoint.
                # Initial speed belongs to the registered case, not the outcome.
                if any(p[k] != initial[k] or q[k] != initial[k]
                       for k in ("stratum", "distance", "side")):
                    raise ValueError("Paired starts do not share task strata")
                complete = p["completed"] and q["completed"]
                rows.append(dict(order=order, budget_ms=budget, case_id=case_id,
                    stratum=p["stratum"], distance=p["distance"], side=p["side"],
                    initial_speed_mps=initial["speed_mps"], reference=reference,
                    paces_terminal_speed_mps=p["speed_mps"],
                    reference_terminal_speed_mps=q["speed_mps"],
                    paces_success=p["success"], reference_success=q["success"],
                    success_difference=int(p["success"])-int(q["success"]),
                    restricted_settle_difference_s=p["restricted_settle_s"]-q["restricted_settle_s"],
                    both_complete=complete,
                    execution_cost_difference=p["execution_cost"]-q["execution_cost"] if complete else None,
                    execution_cost_difference_percent=(100*(p["execution_cost"]-q["execution_cost"])/q["execution_cost"]
                        if complete and q["execution_cost"] > 0 else None)))
    return rows


def write_table(rows, out, selected_horizon, resource_note=""):
    def fmt(value, digits=2):
        return "--" if value is None else f"{value:.{digits}f}"
    lines = [r"\begin{table}[t]", r"\centering\small",
        r"\caption{Scout Mini with a shared constrained backend. Each row retains 48 starts. "
        + f"Fixed MPC uses $N={selected_horizon}$ selected on development only. "
        + r"P/R denotes timing order; settling assigns failures 8 s. " + resource_note + "}",
        r"\label{tab:scout-fixed}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrr}", r"\toprule",
        r"Order/budget & Method & Success & Settle [s] & Cost & P95 [ms]\\", r"\midrule"]
    for i, row in enumerate(rows):
        if i and i % 3 == 0:
            lines.append(r"\addlinespace[2pt]")
        order = "P" if row["order"] == "primary" else "R"
        lines.append(f"{order}/{row['budget_ms']} & {LABELS[row['method']]} & {row['successes']}/48 & "
                     f"{fmt(row['mean_restricted_settle_s'])} & {fmt(row['mean_execution_cost'])} & "
                     f"{fmt(row['latency_p95_ms'])}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out/"paper_table.tex").write_text("\n".join(lines)+"\n")


def publish(data, out, design_path=None, registration_path=None):
    study, out = Path(data), Path(out)
    package = ROOT/"experiments/scout_fixed_mpc"
    design_path = Path(design_path) if design_path else (study/"inputs.json" if (study/"inputs.json").exists() else package/"inputs.json")
    registration_path = Path(registration_path) if registration_path else (study/"registration.json" if (study/"registration.json").exists() else package/"registration.json")
    immediate, initial_rows, initial_meta, initial_replay, initial_identity = load_phase(study, "immediate", design_path, registration_path)
    measured, rows, meta, replay, identity = load_phase(study, "measured", design_path, registration_path)
    if initial_meta["selection"] != meta["selection"]:
        raise ValueError("Immediate and measured phases must share the same frozen selection")
    selected = meta["selection"]["selected_horizon"]
    measured_resource = resource_description(meta)
    immediate_resource = resource_description(initial_meta)
    identity_work = dict(schema=1, phases={
        "immediate": summarize_identity(study/"immediate", initial_identity),
        "measured": summarize_identity(study/"measured", identity)})
    out.mkdir(parents=True, exist_ok=True)
    (out/"identity_work.json").write_text(json.dumps(identity_work, indent=2, allow_nan=False)+"\n")
    _csv(out/"measured_metrics.csv", rows)
    _csv(out/"immediate_metrics.csv", initial_rows)
    initial_cases = {case["case_id"]: case for case in read(design_path)["cases"]}
    _csv(out/"paired_task_contrasts.csv", paired_rows(measured, initial_cases))
    _csv(out/"task_strata.csv", measured["stratified"])
    render_main(rows, out, resource_note=measured_resource["plot_note"])
    render_compact(rows, out)
    write_compact_figure(out, selected, measured_resource["plot_note"])
    write_table(rows, out, selected, measured_resource["plot_note"])
    caption = (f"Scout Mini: Full scan, PACES, and fixed-horizon MPC (N={selected}) share the predictor, "
        "guidance, constraints, solver settings, recovery, and execution rules. Each measured order/budget "
        "group contains the same 48 starts. Success and restricted settling include failures; the latter "
        "assigns them 8 s. Execution cost is the common physical task score, not energy or the local QP "
        "objective. P95 includes every attempted request, including late and erroneous returns. Reverse "
        "order reuses the primary starts. Closed-loop trajectories may diverge through delivery timing; "
        "these P95 values are not same-input timing contrasts. The complete immediate-delivery diagnostic "
        "and paired per-start differences are provided as CSV, without selecting favorable strata. "
        f"Measured resource scope: {measured_resource['scope']}. "
        f"Immediate-diagnostic resource scope: {immediate_resource['scope']}. "
        + ("Shared-host timings do not establish exclusive-host tail latency or hard deadlines.\n"
           if measured_resource["shared"] else "The operator declaration does not establish OS-level isolation.\n"))
    (out/"caption.txt").write_text(caption)
    provenance = dict(schema=1, selected_horizon=selected, measured_rows=len(rows),
        measured_episodes=len(measured["per_episode"]), immediate_episodes=len(immediate["per_episode"]),
        measured_archive_sha256=meta["archive_sha256"], immediate_archive_sha256=initial_meta["archive_sha256"],
        measured_physics=replay, measured_identity=identity,
        immediate_physics=initial_replay, immediate_identity=initial_identity,
        measured_resource=measured_resource, immediate_resource=immediate_resource,
        compact_illustration=dict(path=str(COURSE.relative_to(ROOT)), sha256=digest(COURSE),
            scope="Previously recorded return-course illustration; not a trajectory from the fixed-MPC held-out study"),
        registration_sha256=digest(registration_path), design_sha256=digest(design_path),
        script_sha256=digest(__file__), artifacts={name:digest(out/name) for name in (
            "identity_work.json", "measured_metrics.csv", "immediate_metrics.csv",
            "paired_task_contrasts.csv", "task_strata.csv", "paper_table.tex",
            "paper_compact_figure.tex", "compact_caption.txt", "caption.txt",
            *(f"{stem}.{suffix}" for stem in (STEM, COMPACT_STEM) for suffix in ("pdf", "svg", "png")))},
        scope="Post-hoc rendering of all verified measured groups; no fitting, filtering, solver calls, or new measurement.")
    (out/"provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False)+"\n")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Study root containing development/immediate/measured")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--registration", type=Path)
    args = parser.parse_args()
    result = publish(args.data, args.out, args.design, args.registration)
    print(json.dumps({k:result[k] for k in ("selected_horizon","measured_episodes","immediate_episodes")}))
