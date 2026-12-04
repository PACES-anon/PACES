"""Restrained scientific figures from independently audited new measurements."""
import argparse
from pathlib import Path

import numpy as np

from . import _reuse, report

_engine = _reuse.load("figure")


def rows_from_metrics(metrics):
    rows = _engine.rows_from_metrics(metrics)
    groups = {(g["phase"], g["budget_ms"]): g for g in metrics["measured_groups"]}
    components = metrics.get("component_statistics", {}).get("rows", [])
    for row in rows:
        statistics = groups[row["phase"], row["budget_ms"]]["methods"][row["mode"]]["statistics"]
        row["request_maximum_ms"] = statistics.get("requests_max_ms")
        gc = [c for c in components if c["kind"] == "measured" and c["cohort"] == "all"
              and c["component"] == "gc" and c["phase"] == row["phase"]
              and c["budget_ms"] == row["budget_ms"] and c["mode"] == row["mode"]]
        if len(gc) > 1:
            raise ValueError("Duplicate all-request GC component group")
        row["request_gc_maximum_ms"] = gc[0]["maximum_ms"] if gc else None
        for key in ("request_maximum_ms", "request_gc_maximum_ms"):
            value = row[key]
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError("Invalid retained tail statistic: "+key)
        saved_gc = statistics.get("gc_collection_ms_max")
        if saved_gc is not None and row["request_gc_maximum_ms"] is not None and not np.isclose(
                saved_gc, row["request_gc_maximum_ms"], rtol=1e-12, atol=1e-12):
            raise ValueError("GC maximum differs between complete and component summaries")
    return rows


def results_text(rows, metrics):
    """Human-readable values regenerated from exactly the plotted evidence."""
    def number(value, digits=3):
        return "unavailable" if value is None else f"{value:.{digits}f}"
    lines = ["# Strict latency optimization in delayed nonlinear hover", "",
        "These results use the same 24 previously observed starts under nominal/gust disturbances, "
        "50/100 ms planning budgets and both primary/reverse orders. They are simulation results on "
        "one pinned rented CPU; physical-host exclusivity is unverified. No formal outcome selected "
        "the implementation. Implementation admission used eight existing development starts and "
        "48 balanced cold comparisons; no controller parameter, actuator limit, solver precision "
        "or success threshold was retuned.", "",
        "Strict Full uses exhaustive search with the optimized interval implementation. Prior PACES "
        "is the preceding budgeted strict controller. Optimized PACES additionally changes certified "
        "cold candidate ordering and exact implementation costs, keeping each horizon's primal/costate "
        "initialization and objective. Fixed SQP retains N=30.", "",
        "![Audited closed-loop comparison](strict_latency_paper.png)", "",
        "[Paper figure](strict_latency_paper.pdf) · [Complete comparison](strict_latency.pdf) · "
        "[First/later components](strict_latency_components.pdf) · [Unrounded data](strict_latency.csv) · "
        "[Provenance](provenance.json)", "", "## Measured delayed execution", "",
        "P/R denotes primary/reverse execution order. Every requested group and method is retained. "
        "Complete-request timing includes certification, scheduling, candidate solves, SQP, fallback, "
        "recovery and validation. Failed attempts remain in latency statistics; every scheduled "
        "release remains in delivery denominators.", "",
        "| Order | Budget (ms) | Method | P95 (ms) | Maximum (ms) | Maximum GC (ms) | First P95 (ms) | Effective delivery (%) | Success / episodes | First ≤5 ms / episodes |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append("| "+" | ".join(("P" if row["phase"] == "primary" else "R",
            str(row["budget_ms"]), row["label"], number(row["request_p95_ms"]),
            number(row["request_maximum_ms"]), number(row["request_gc_maximum_ms"]),
            number(row["first_request_p95_ms"]), number(row["effective_delivery_percent"], 2),
            f"{row['successes']}/{row['episodes']}",
            f"{row['first_5ms_count']}/{row['episodes']}"))+" |")
    lines += ["", "The first-command statistic uses the actual complete-queue installation tick. "
        "The zero-delay validation cohort is not evidence of a 5 ms measured delivery. "
        "First and later requests are distinguished from warm/cold history: later includes resets, "
        "and an absent previous-control field is reported as unknown history. Maximum latency and "
        "maximum GC duration retain all attempted requests. Their maxima may occur on different "
        "requests; GC time is never subtracted from planning latency. The [raw tail diagnosis]"
        "(../../../experiments/strict_latency/validation/closed_loop_tail_diagnostic.md) identifies "
        "individual events and separates measured overlap from causal attribution.", "",
        "## Full-duration paired executed cost", "",
        "Cost change is 100 × (sum of complete paired method costs / sum of paired fixed-SQP costs − 1). "
        "Intervals use 1,000 paired start-cluster draws. Incomplete pairs are counted explicitly; "
        "a shortened failed trajectory is never treated as a cheaper complete episode.", "",
        "| Order | Budget (ms) | Method | Complete pairs / episodes | Excluded | Cost change (%) [95% CI] |",
        "| --- | ---: | --- | ---: | ---: | ---: |"]
    for row in rows:
        cost = "unavailable" if row["cost_change_percent_vs_fixed"] is None else (
            number(row["cost_change_percent_vs_fixed"])+" ["+
            number(row["cost_change_percent_vs_fixed_low"])+", "+
            number(row["cost_change_percent_vs_fixed_high"])+"]")
        lines.append("| "+" | ".join(("P" if row["phase"] == "primary" else "R",
            str(row["budget_ms"]), row["label"],
            f"{row['paired_complete_cost_cases']}/{row['episodes']}",
            str(row["incomplete_cost_exclusions"]), cost))+" |")
    summary = metrics["same_input"]["summary"]
    lines += ["", "## Separate same-input audit", "",
        f"The audit contains {summary['observations']} complete observations, "
        f"{summary['comparison_groups']} comparison groups and {summary['returns']} returns. "
        "It independently compares horizons, objectives, complete raw/recovered motor sequences, "
        "predicted states, residuals and refinement seeds. Source replay and cross-pass identity "
        "are checked separately from delay-dependent closed-loop trajectories.", "",
        "Every arm receives the same minimal worker payload: state, complete previous controls and "
        "elapsed stages. Full source plans remain in the parent archive. These offline timings are "
        "not pooled with the preceding source-plan-heavy audit or with closed-loop measurements."]
    aggregate = summary.get("aggregate", [])
    if aggregate:
        lines += ["", "All/cold/warm populations remain separate below; median and maximum regressions "
            "remain visible even when P95 improves. Cold means no complete previous controls; warm "
            "means that history is restored. [Paired tail diagnosis]"
            "(../../../experiments/strict_latency/validation/same_input_tail_diagnostic.md).", "",
            "| Method | Population | Requests | Median (ms) | P95 (ms) | Maximum (ms) | Candidate solves | Valid ≤50 ms | Valid ≤100 ms |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in aggregate:
            lines.append("| "+" | ".join((report.LABELS[row["arm"]], row["cohort"], str(row["count"]),
                number(row["wall_ms"]["median"]),
                number(row["wall_ms"]["p95"]), number(row["wall_ms"]["max"]),
                str(row["proposal_qps"]), f"{row['valid_by_deadline']['50']}/{row['count']}",
                f"{row['valid_by_deadline']['100']}/{row['count']}"))+" |")
    physical = metrics["physical_verification"]
    legacy = physical["legacy"]["verified"]
    lines += ["", "## Integrity and reproduction", "",
        "The original accumulated forecast verdict is **"+("passed" if legacy else "failed")+
        "** and remains separate. The predeclared supplementary route independently replays "
        "native whole queues, Python single-step dynamics and the complete executed plant with "
        "unchanged tolerances. It never relabels an original forecast disagreement. The certificate "
        "guarantee concerns frozen affine horizon decisions, not nonlinear global optimality.", "",
        "All component quantiles are descriptive and are not additive. The common SQP solve timer "
        "covers native solve calls and recorded fallback attempts; initialization and recovery are "
        "reported separately. Missing components remain missing. Full raw evidence, statistics, "
        "validation reports and source hashes are retained in the study's rental archive.", "",
        "```sh", "python -B -m experiments.strict_latency.report \\",
        "  --data CAMPAIGN/data --out REPORT --identity-audit CAMPAIGN/audit \\",
        "  --hop HOP_CHECKOUT --supplemental-validation CAMPAIGN/supplemental",
        "python -B -m experiments.strict_latency.figure --report REPORT --out FIGURES", "```", "",
        "Build reporting on the recorded native runtime with single-threaded BLAS; render verified "
        "reports on either host. Use fresh output directories. Figures are generated only after "
        "complete physical and same-input integrity checks; poor performance does not filter a result.", ""]
    return "\n".join(lines)


def draw_components(metrics, path):
    """Separate component quantiles; no stacked sum or inferred phase timing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = metrics["component_statistics"]["rows"]
    lookup = {(r["phase"], r["budget_ms"], r["mode"], r["cohort"], r["component"]): r
              for r in rows if r["kind"] == "measured"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#89939A", "axes.linewidth": .6, "pdf.fonttype": 42,
        "ps.fonttype": 42, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.5), squeeze=False)
    xs = np.arange(4, dtype=float)
    offsets = np.linspace(-.24, .24, 4)
    ticklabels = [("P" if phase == "primary" else "R")+f" · {budget}"
                  for phase, budget in report.GROUPS]
    missing = []
    for i, cohort in enumerate(("first", "later")):
        for j, component in enumerate(("complete_request", "search", "sqp_solve")):
            ax = axes[i, j]
            title = ("First request" if cohort == "first" else "Later requests")+" · "+{
                "complete_request": "complete", "search": "search", "sqp_solve": "SQP solve"}[component]
            ax.set_title(f"({chr(97+i*3+j)}) "+title, loc="left", pad=6)
            maximum = 0.
            for k, mode in enumerate(report.MODES):
                values = []
                for phase, budget in report.GROUPS:
                    row = lookup.get((phase, budget, mode, cohort, component))
                    value = None if row is None else row["p95_ms"]
                    values.append(np.nan if value is None else value)
                    if value is None:
                        missing.append({"phase": phase, "budget_ms": budget,
                                        "mode": mode, "cohort": cohort, "component": component})
                    else:
                        maximum = max(maximum, value)
                ax.plot(xs+offsets[k], values, "o", ms=3.6, color=report.COLORS[mode], zorder=3)
            ax.set_xticks(xs, ticklabels)
            ax.set_ylabel("P95 (ms)")
            ax.set_ylim(0, max(1., maximum*1.13))
            ax.set_xlim(-.48, 3.48)
            ax.tick_params(width=.6, length=2.5)
            ax.grid(axis="y", color="#E8ECEF", linewidth=.5)
    handles = [Line2D([], [], marker="o", ls="", color=report.COLORS[m],
                     markersize=4, label=report.LABELS[m]) for m in report.MODES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1),
               ncol=4, frameon=False, columnspacing=1., handletextpad=.4, fontsize=8)
    note = "Independent component quantiles; they do not sum to complete-request P95. P/R: primary/reverse."
    if missing:
        note += "\nUnrecorded component statistics have no plotted point; availability is retained in timing_components.csv."
    fig.text(.5, .015, note, ha="center", fontsize=6.5, color="#525B63")
    fig.tight_layout(rect=(0, .08, 1, .94), pad=.8, w_pad=1.3, h_pad=1.5)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(str(path)+"."+extension, dpi=240, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)
    return {"missing_components": missing, "scope": "First is cycle zero; later includes every subsequent attempt, even cold resets; SQP solve is the native call, not complete refinement"}


def build(report_path, out):
    report_path, out = Path(report_path), Path(out)
    if out.exists():
        raise FileExistsError("Use a fresh figure output directory")
    metrics, publication = _engine.load_verified_report(report_path)
    if metrics.get("study") != "strict_latency" or publication.get("study") != "strict_latency":
        raise ValueError("Require the new source-bound study, never relabel previous measurements")
    rows = rows_from_metrics(metrics)
    out.mkdir(parents=True)
    report.csv_file(out/"strict_latency.csv", rows)
    _engine.draw(rows, out/"strict_latency")
    _engine.draw(rows, out/"strict_latency_paper", paper=True)
    components = draw_components(metrics, out/"strict_latency_components")
    caption = ("Strict latency optimization in delayed nonlinear hover on one pinned rented CPU. "
        "Each primary/reverse 50/100 ms group contains all 48 retained start/condition episodes per method. "
        "Strict Full uses the same optimized interval implementation as Optimized PACES with exhaustive scan; "
        "Prior PACES is the preceding budgeted strict controller. Fixed SQP keeps its N=30 policy. "
        "Constraints, precision, per-horizon primal/costate seeds and the objective are unchanged. "
        "The cold candidate order is certified separately; approximate proxies never exclude a horizon. "
        "Implementation admission used eight existing development starts and 48 balanced cold comparison groups. "
        "Complete-request latency includes all "
        "certification, scheduling, SQP, fallback and queue validation. First-command results use actual "
        "complete-queue installation at the 5 ms control tick. Cost contrasts use full-duration paired cost "
        "sums and 1,000 paired start-cluster bootstrap draws; bars are 95% confidence intervals. "
        "Open cost markers identify incomplete-pair exclusions; ? indicates unavailable cost or raw-violation totals. "
        "All failures and missing releases remain in the report. These previously observed starts are not a new holdout. "
        "All results are simulation; timing-dependent feedback inputs may differ. Physical-host isolation is unverified.\n")
    if metrics["physical_verification"]["route"] == "supplemental_predeclared":
        caption += ("Physical integrity includes the predeclared native whole-queue, independent single-step "
                    "and complete executed-plant replay. The original accumulated forecast verdict remains "
                    "separate and is never relabeled by the supplementary checks.\n")
    (out/"strict_latency.caption.txt").write_text(caption)
    (out/"strict_latency_paper.caption.txt").write_text(
        "Panels (a,b) compare all four methods. Panel (c) shows only Optimized PACES relative to fixed SQP; "
        "the full companion figure retains all four methods' paired costs and incomplete-pair counts.\n"+caption)
    (out/"strict_latency_components.caption.txt").write_text(
        "First-request and later-request P95, with horizon search and native SQP solve measured separately. "
        "Later means every attempted cycle after zero, including history resets; it is not a warm-history label. "
        "Common SQP solve timers include recorded exact/GN fallback attempts but exclude initialization/recovery, "
        "which are available separately in the component table. Component quantiles "
        "are not additive. Missing phase timings are not zero and are not plotted. All attempted requests, "
        "including failures, remain in their timing populations; cold-after-reset requests are reported "
        "separately in the underlying tables.\n"+caption)
    (out/"RESULTS.md").write_text(results_text(rows, metrics))
    files = {p.name: report.digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    report.write(out/"provenance.json", {"schema": 1, "ready": True, "study": "strict_latency",
        "files": files, "report_publication_sha256": report.digest(report_path/"publication.json"),
        "plot_data_sha256": report.digest(report_path/"plot_data.json"),
        "figure_sources": {str(path.relative_to(report.ROOT)): report.digest(path)
            for path in (Path(__file__).resolve(), _reuse.ORIGINAL/"figure.py", Path(_reuse.__file__).resolve())},
        "report_sources": publication["report_sources"],
        "identity_audit_sha256": metrics["same_input"]["audit_sha256"],
        "physical_verification_route": metrics["physical_verification"]["route"],
        "legacy_physical_validation_sha256": publication["legacy_physical_validation_sha256"],
        "legacy_physical_validation_verified": publication["legacy_physical_validation_verified"],
        "supplemental_validation_sha256": publication["supplemental_validation_sha256"],
        "component_figure": components,
        "population": "All 16 measured order/budget/method groups; no outcome or regression filtered"})
    return {"rows": len(rows), "files": list(files)}


def __getattr__(name):
    return getattr(_engine, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.report, args.out))


if __name__ == "__main__":
    main()
