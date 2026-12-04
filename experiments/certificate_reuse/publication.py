"""Publish only a complete, independently audited strict-reuse archive.

This module never measures a solver or substitutes synthetic data. Run the
frozen experiment's report command first. Both its summary and the additional
read-only evidence audit must pass before any publication directory is made.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[2]
ARMS = ("baseline_full", "baseline_paces", "full", "paces")
LABELS = {"baseline_full": "Full (reference)", "baseline_paces": "PACES (reference)",
          "full": "Full (reuse)", "paces": "PACES (reuse)"}
COLORS = {"baseline_full": "#A1A5AE", "baseline_paces": "#78899D",
          "full": "#7E9DB2", "paces": "#303E63"}
STEM = "certificate_reuse"
ARCHIVE_FILES = ("registration.json", "setup.json", "closed.json", "inputs.json",
    "selection.json", "candidate_manifest.json", "pairs.jsonl.gz", "summary.json",
    "comparison.jsonl.gz", "timing_rows.json", "completion.json")
REQUIRED_CHECKS = ("complete_census", "inputs_unchanged", "all_new_pairs_bitwise",
    "baseline_decisions_preserved", "baseline_full_paces_identical", "baseline_paces_preserved",
    "exhaustive_intervals_preserved", "screening_evidence_preserved", "verified_scores_identical",
    "every_exclusion_checked", "every_queue_replays", "all_returns_converged",
    "cross_pass_outputs_identical", "options_unchanged", "runtime_unchanged", "normal_gc",
    "gc_thresholds_unchanged", "affinity_unchanged", "operator_idle_declaration",
    "single_pinned_cpu", "planned_candidate_unchanged", "frozen_inputs_preserved",
    "sources_unchanged")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    def reject_constant(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(Path(path).read_text(), parse_constant=reject_constant)


def count(value, label):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer: " + label)
    return value


def finite(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative statistic: " + label)
    return value


def rows_from_summary(summary):
    """Check all 24 groups without averaging passes or dropping observations."""
    if (summary.get("verified") is not True or summary.get("protocol_complete") is not True
            or type(summary.get("observations")) is not int or summary["observations"] != 144
            or type(summary.get("pairs")) is not int or summary["pairs"] != 864):
        raise ValueError("Publication requires the complete 144-input, 864-pair protocol")
    checks = summary.get("checks", {})
    if (not isinstance(checks, dict) or any(checks.get(k) is not True for k in REQUIRED_CHECKS)
            or any(value is not True for value in checks.values())):
        raise ValueError("Every summary check must pass")
    groups = summary.get("per_pass", [])
    if not isinstance(groups, list) or len(groups) != 24:
        raise ValueError("Expected all 24 method/pass groups")
    keyed = {}
    for group in groups:
        p = count(group["pass"], "pass")
        key = p, group["arm"]
        if key in keyed:
            raise ValueError("Duplicate method/pass group")
        keyed[key] = group
    if set(keyed) != {(p, arm) for p in range(6) for arm in ARMS}:
        raise ValueError("All four methods and six passes are required")
    rows = []
    for p in range(6):
        for arm in ARMS:
            group = keyed[p, arm]
            if count(group["count"], "requests") != 144:
                raise ValueError("Keep all 144 requests in every denominator")
            row = {"pass": p + 1, "arm": arm, "method": LABELS[arm], "requests": 144}
            for component in ("wall_ms", "cpu_ms", "certificate_ms"):
                stats = group[component]
                for stat in ("median", "p95", "max"):
                    row[f"{component}_{stat}"] = finite(stats[stat], component + "." + stat)
                if not stats["median"] <= stats["p95"] <= stats["max"]:
                    raise ValueError("Inconsistent quantile ordering")
            for key in ("proposal_qps", "interval_checks", "upper_checks"):
                row[key] = count(group[key], key)
            row["proposal_qps_per_request"] = row["proposal_qps"] / 144
            for budget in (50, 100):
                valid = count(group["valid_by_deadline"][str(budget)], "offline completions")
                if valid > 144:
                    raise ValueError("Offline completion count exceeds denominator")
                row[f"valid_by_{budget}_ms"] = valid
                row[f"valid_by_{budget}_ms_percent"] = 100 * valid / 144
            if row["valid_by_50_ms"] > row["valid_by_100_ms"]:
                raise ValueError("Offline deadline counts are not nested")
            rows.append(row)
    return rows


def load_verified(data):
    """Bind raw data, report, completion and the independent read-only audit."""
    from experiments.certificate_reuse.validate import audit
    data = Path(data).resolve()
    if not data.is_dir():
        raise ValueError("Supply a complete archive directory, not a detached summary")
    bindings = {name: digest(data / name) for name in ARCHIVE_FILES}
    summary = read(data / "summary.json")
    rows = rows_from_summary(summary)
    completion = read(data / "completion.json")
    if (completion.get("verified") is not True
            or completion.get("summary_sha256") != bindings["summary.json"]):
        raise ValueError("Completion does not bind the verified summary")
    if summary.get("raw_sha256") != bindings["pairs.jsonl.gz"]:
        raise ValueError("Raw archive does not match the published summary")
    validation = audit(data)
    if (validation.get("passed") is not True or validation.get("protocol_complete") is not True
            or validation.get("raw_sha256") != bindings["pairs.jsonl.gz"]
            or validation.get("failures")):
        raise ValueError("Independent complete-archive audit failed")
    if bindings != {name: digest(data / name) for name in ARCHIVE_FILES}:
        raise ValueError("Evidence changed during publication validation")
    return summary, rows, bindings, validation


def render(rows, out):
    """Retain all four arms and all passes in each panel, including overlap."""
    cache = Path(tempfile.gettempdir()) / "paces-mpl-certificate-reuse"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = ROOT / "figure_source/publication/fonts/herosfigure-regular.ttf"
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
    style = {"font.family": family, "font.size": 7.2, "axes.labelsize": 7.2,
        "xtick.labelsize": 6.7, "ytick.labelsize": 6.7, "axes.titlesize": 7.5,
        "axes.labelcolor": "#343B48", "text.color": "#303744",
        "xtick.color": "#67717C", "ytick.color": "#67717C",
        "axes.edgecolor": "#AAB2BB", "axes.linewidth": .55,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white"}
    keyed = {(r["pass"], r["arm"]): r for r in rows}
    passes = range(1, 7)
    panels = (("wall_ms_p95", "(a)  Complete request", "Wall P95 (ms)"),
              ("certificate_ms_p95", "(b)  Certification", "Certificate P95 (ms)"),
              ("proposal_qps_per_request", "(c)  Candidate work", "QP solves / request"))
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.63))
        fig.subplots_adjust(left=.075, right=.985, bottom=.19, top=.70, wspace=.49)
        handles = []
        for ax, (key, title, label) in zip(axes, panels):
            for arm in ARMS:
                original = arm.startswith("baseline_")
                line, = ax.plot(passes, [keyed[p, arm][key] for p in passes],
                    color=COLORS[arm], linewidth=1.35, linestyle="--" if original else "-",
                    marker="s" if original else "o", markersize=4.0 if original else 2.7,
                    markeredgewidth=.65, markerfacecolor="white", label=LABELS[arm])
                if ax is axes[0]:
                    handles.append(line)
            ax.set_title(title, loc="left", pad=7., fontweight="normal")
            ax.set_xlabel("Pass", labelpad=3.)
            ax.set_ylabel(label, labelpad=4.)
            ax.set_xticks(list(passes))
            ax.set_xlim(.8, 6.2)
            ax.set_ylim(bottom=0.)
            ax.grid(axis="y", color="#DDE2E7", linewidth=.5, alpha=.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(direction="out", length=2.3, width=.55, pad=2.5)
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .99),
            ncol=2, frameon=False, columnspacing=2.2, handlelength=2.3,
            handletextpad=.65, labelspacing=.55, fontsize=7.)
        paths = []
        for extension in ("pdf", "png", "svg"):
            path = Path(out) / f"{STEM}.{extension}"
            fig.savefig(path, dpi=300, metadata={"Creator": "PACES strict certificate reuse"})
            paths.append(path)
        plt.close(fig)
    return paths, {"matplotlib": matplotlib.__version__, "font": str(font.relative_to(ROOT)),
                   "font_sha256": digest(font)}


def generate(data, out):
    data, out = Path(data).resolve(), Path(out).resolve()
    if out == data or data in out.parents or out in data.parents:
        raise ValueError("Publication output must be separate from the evidence archive")
    summary, rows, bindings, validation = load_verified(data)
    if out.exists():
        raise FileExistsError("Use a fresh publication directory")
    # Validation precedes writes. A failed rendering leaves only a temporary
    # directory; no partial publication is promoted to the requested output.
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".certificate-reuse-", dir=out.parent) as temp:
        staging = Path(temp)
        csv_path = staging / f"{STEM}.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        images, rendering = render(rows, staging)
        table = ["% All four strictly certified arms; every retained pass is shown.",
            r"\begin{tabular}{llrrrrr}", r"\hline",
            r"Pass & Method & Request P95 [ms] & Cert. P95 [ms] & QPs & 50 ms & 100 ms \\",
            r"\hline"]
        for row in rows:
            table.append(f"{row['pass']} & {row['method']} & {row['wall_ms_p95']:.3f} & "
                f"{row['certificate_ms_p95']:.3f} & {row['proposal_qps']} & "
                f"{row['valid_by_50_ms']}/144 & {row['valid_by_100_ms']}/144 " + r"\\")
        table.extend([r"\hline", r"\end{tabular}"])
        table_path = staging / f"{STEM}.table.tex"
        table_path.write_text("\n".join(table) + "\n")
        caption = ("Strict numerical certification on 144 retained planning observations in six balanced passes. "
            "All four arms use verified scores and outward-rounded bounds. "
            "(a) Complete-request wall-time P95, including online preparation, model binding, certification, "
            "candidate solves, refinement, recovery and full-queue validation. "
            "(b) Certificate P95; component quantiles are not additive. "
            "(c) Mean candidate QP solves per request; coincident curves retain all methods. "
            "Passes repeat the same inputs and are not independent task populations. "
            "Single-CPU affinity and operator-declared idle resources do not establish OS isolation. "
            "The 50/100 ms table entries are valid offline completions, not closed-loop success rates "
            "or 5-ms command-installation measurements. All tails are included; no run is omitted.\n")
        caption_path = staging / f"{STEM}.caption.txt"
        caption_path.write_text(caption)
        if bindings != {name: digest(data / name) for name in ARCHIVE_FILES}:
            raise ValueError("Evidence changed while publication artifacts were rendered")
        files = {p.name: digest(p) for p in (csv_path, table_path, *images, caption_path)}
        provenance = {"schema": 1, "data": str(data), "archive_sha256": bindings,
            "summary_sha256": bindings["summary.json"], "raw_sha256": bindings["pairs.jsonl.gz"],
            "figure_script_sha256": digest(__file__),
            "validator_source_sha256": digest(Path(__file__).with_name("validate.py")),
            "verified": True, "protocol_complete": True, "checks": summary["checks"],
            "independent_audit": validation, "scope": summary.get("scope"),
            "statistics": "Exact summary statistics in CSV; display table rounds milliseconds to three decimals. "
                          "Every arm and pass is retained; no across-pass pooling or confidence claim.",
            "panels": {"a": "wall_ms.p95", "b": "certificate_ms.p95", "c": "proposal_qps/count"},
            "rendering": rendering, "files": files}
        (staging / f"{STEM}.provenance.json").write_text(
            json.dumps(provenance, indent=2, allow_nan=False) + "\n")
        staging.rename(out)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.data, args.out)
    print(json.dumps({"summary_sha256": result["summary_sha256"], "files": result["files"]}))


if __name__ == "__main__":
    main()
