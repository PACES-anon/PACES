"""Restrained scientific figures from independently audited new measurements."""
import argparse
from pathlib import Path

import numpy as np

from . import _reuse, report

_engine = _reuse.load("figure")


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
    for i, cohort in enumerate(("first", "warm")):
        for j, component in enumerate(("complete_request", "search", "refine")):
            ax = axes[i, j]
            title = ("First request" if cohort == "first" else "Warm requests")+" · "+{
                "complete_request": "complete", "search": "search", "refine": "SQP"}[component]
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
    return {"missing_components": missing, "scope": "First is cycle zero; warm means complete previous-control input is present"}


def build(report_path, out):
    report_path, out = Path(report_path), Path(out)
    if out.exists():
        raise FileExistsError("Use a fresh figure output directory")
    metrics, publication = _engine.load_verified_report(report_path)
    if metrics.get("study") != "strict_latency" or publication.get("study") != "strict_latency":
        raise ValueError("Require the new source-bound study, never relabel previous measurements")
    rows = _engine.rows_from_metrics(metrics)
    out.mkdir(parents=True)
    report.csv_file(out/"strict_latency.csv", rows)
    _engine.draw(rows, out/"strict_latency")
    _engine.draw(rows, out/"strict_latency_paper", paper=True)
    components = draw_components(metrics, out/"strict_latency_components")
    caption = ("Strict latency optimization in delayed nonlinear hover on one pinned rented CPU. "
        "Each primary/reverse 50/100 ms group contains all 48 retained start/condition episodes per method. "
        "Strict Full uses the same optimized interval implementation as Optimized PACES with exhaustive scan; "
        "Budgeted PACES is the preceding strict controller. Fixed SQP keeps its N=30 policy. "
        "Constraints, precision, seeds and the objective are unchanged. Complete-request latency includes all "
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
        "First-request and warm-request P95, with search and SQP measured separately. Component quantiles "
        "are not additive. Missing phase timings are not zero and are not plotted. All attempted requests, "
        "including failures, remain in their timing populations; cold-after-reset requests are reported "
        "separately in the underlying tables.\n"+caption)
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
