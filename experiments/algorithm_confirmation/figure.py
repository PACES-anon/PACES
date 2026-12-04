"""Figures and a compact table copied from the verified formal report.

No controller or measured source is changed. Validation rebuilds the original
report in scratch; plotting copies its statistics and confidence intervals.
Missing identity proof permits data export only, never a publication rendering.
"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import report, selection
from experiments.algorithm_latency.engineering import figure as rendering

ROOT = selection.ROOT
MODES, GROUPS, LABELS = rendering.MODES, rendering.GROUPS, rendering.LABELS
PASSES = tuple(rendering.publication.PASSES)
POINT, LOW, HIGH = rendering.POINT, rendering.LOW, rendering.HIGH
digest, read, finite = rendering.digest, rendering.read, rendering.finite


def rows_from_metrics(metrics):
    groups = metrics["measured_groups"]
    keyed = {(g["phase"], g["budget_ms"]): g for g in groups}
    if len(groups) != 4 or len(keyed) != 4 or set(keyed) != set(GROUPS):
        raise ValueError("Keep all four measured order/budget groups")
    result = []
    for phase, budget in GROUPS:
        methods = keyed[phase, budget]["methods"]
        if set(methods) != set(MODES):
            raise ValueError("All four arms must be present")
        for mode in MODES:
            method = methods[mode]
            stats, checks, cost = (method[k] for k in ("statistics", "physical_checks", "cost_vs_fixed"))
            n = stats["first_requests"]
            if type(n) is not int or n != 48 or stats["episodes"] != checks["episodes"] or n != checks["episodes"]:
                raise ValueError("Retained first-request denominator must include all 48 episodes")
            if stats["first_request_known_count"] != n or stats["first_request_unknown_count"] != 0:
                raise ValueError("Unknown first-request times cannot be omitted from a figure")
            for key in ("first_requests_above_5_ms", "first_valid_requests", "first_on_time_requests", "first_installed_requests"):
                if type(stats[key]) is not int or not 0 <= stats[key] <= n:
                    raise ValueError("Invalid complete first-request count")
            actual = checks["first_tick"]
            if (type(actual) is not int or not 0 <= actual <= n or stats["first_install_delay_ticks"].get("1", 0) != actual
                    or sum(stats["first_install_delay_ticks"].values()) != stats["first_installed_requests"]):
                raise ValueError("Actual installed tick counts differ from the physical replay")
            complete, excluded = cost["paired_complete_cost_cases"], cost["incomplete_cost_exclusions"]
            if type(complete) is not int or type(excluded) is not int or complete <= 0 or excluded < 0 or complete + excluded != n:
                raise ValueError("Every paired cost case must be accounted for")
            point, low, high = (finite(cost[k], k) for k in (POINT, LOW, HIGH))
            if low > high or cost["cost_bootstrap_valid_draws"] <= 0 or cost["cost_bootstrap_valid_draws"] + cost["cost_bootstrap_empty_draws"] != report.COUNT:
                raise ValueError("Invalid original start-cluster interval")
            if mode == "fixed_refined" and (point, low, high) != (0., 0., 0.):
                raise ValueError("Fixed SQP must remain the zero self-contrast")
            first = finite(stats["first_request_p95_ms"], "first-request P95")
            p95 = finite(stats["requests_p95_ms"], "complete-request P95")
            if min(first, p95) < 0:
                raise ValueError("Negative planning latency")
            if checks["requests"] != stats["submitted"] or stats["scheduled"] != 960:
                raise ValueError("All scheduled request outcomes must remain visible")
            result.append({"phase": phase, "budget_ms": budget, "mode": mode, "label": LABELS[mode],
                "first_requests": n, "first_request_p95_ms": first,
                **{k: stats[k] for k in ("first_requests_above_5_ms", "first_valid_requests", "first_on_time_requests", "first_installed_requests")},
                "actual_first_tick_count": actual, "actual_first_tick_percent": 100. * actual / n,
                "paired_complete_cost_cases": complete, "incomplete_cost_exclusions": excluded,
                "cost_change_percent_vs_fixed": point, "cost_change_percent_vs_fixed_low": low,
                "cost_change_percent_vs_fixed_high": high, "cost_bootstrap_valid_draws": cost["cost_bootstrap_valid_draws"],
                "cost_bootstrap_empty_draws": cost["cost_bootstrap_empty_draws"],
                "request_p95_ms": p95, "effective_delivery_percent": finite(stats["effective_delivery_percent"], "effective delivery"),
                "successes": checks["successes"], "episodes": checks["episodes"]})
    rendering.indexed(result)
    return result


def identity_complete(identity):
    if not identity:
        return False
    counts = identity.get("current_identity_counts", {})
    initializations = counts.get("current_initialization_bitwise_matches", {})
    required = ("new_full_paces_bitwise", "new_source_replay_bitwise", "every_arm_cross_pass_identity",
                "current_full_paces_initialization_and_residuals", "current_source_replay_initialization_and_residuals")
    return bool(identity.get("current_identity_complete") is True
                and selection.all_true(identity.get("verification_gates"))
                and all(identity["verification_gates"].get(k) is True for k in required)
                and identity.get("validation_pi_summary", {}).get("verified") is True
                and all(counts.get(k) == 864 for k in ("pairs", "expected_pairs", "bitwise_matches", "source_replay_bitwise_matches"))
                and initializations and all(v == 864 for v in initializations.values())
                and counts.get("excluded_candidate_failures") == 0)


def same_input_rows(identity):
    if identity is None:
        return []
    timed = {(g["pass"], g["mode"]): g for g in identity["timing"]}
    expected = {(p, m) for p in PASSES for m in ("full", "paces", "previous_paces")}
    if len(timed) != len(identity["timing"]) or set(timed) != expected:
        raise ValueError("All six balanced passes and three same-input arms are required")
    # The report retains wall, thread-CPU and certificate components. Select
    # the declared wall statistic for this panel, not the last component in
    # each pass. The complete component archive remains in the report/provenance.
    prior_rows = [g for g in identity["previous_vs_current"]["per_pass"] if g["component"] == "wall_ns"]
    full_rows = [g for g in identity["full_vs_current"]["per_pass"] if g["component"] == "wall_ns"]
    prior = {g["pass"]: g for g in prior_rows}
    full = {g["pass"]: g for g in full_rows}
    if (len(prior) != len(prior_rows) or len(full) != len(full_rows)
            or len(prior) != 6 or len(full) != 6 or set(prior) != set(PASSES) or set(full) != set(PASSES)):
        raise ValueError("A same-input comparison pass is missing or duplicated")
    result = []
    for p in PASSES:
        old, scan = prior[p], full[p]
        if old["component"] != scan["component"] or old["component"] != "wall_ns":
            raise ValueError("Plot complete request wall P95, not a selected component")
        modes = {m: timed[p, m] for m in ("full", "paces", "previous_paces")}
        if any(v["requests"] != 144 or v["wall_ms"]["count"] != 144 for v in modes.values()) or old["inputs"] != scan["inputs"] or old["inputs"] != 144:
            raise ValueError("Incomplete 144-observation same-input population")
        if (old["previous_paces_p95_ms"] != modes["previous_paces"]["wall_ms"]["p95"]
                or old["paces_p95_ms"] != modes["paces"]["wall_ms"]["p95"]
                or scan["full_p95_ms"] != modes["full"]["wall_ms"]["p95"]
                or scan["paces_p95_ms"] != modes["paces"]["wall_ms"]["p95"]):
            raise ValueError("Same-input P95 views disagree")
        row = {"pass": p, "inputs": old["inputs"], "starts": old["starts"],
               **{m + "_p95_ms": finite(v["wall_ms"]["p95"], "same-input P95") for m, v in modes.items()},
               "paces_minus_previous_p95_ms": finite(old["paces_minus_previous_p95_ms"], "paired P95 difference"),
               "delta_low_ms": finite(old["paired_start_cluster_delta_low_ms"], "paired interval low"),
               "delta_high_ms": finite(old["paired_start_cluster_delta_high_ms"], "paired interval high"),
               "change_percent": finite(old["p95_change_percent"], "P95 change"),
               "p95_regresses": old["p95_regresses"], "bootstrap_draws": old["bootstrap_draws"]}
        if row["starts"] != 24 or row["bootstrap_draws"] != report.COUNT or row["delta_low_ms"] > row["delta_high_ms"]:
            raise ValueError("Original same-input interval population changed")
        result.append(row)
    return result


def load_verified(report_dir, data, selection_path, audit_path=None, *, require_ready=True):
    """Rebuild the existing report; never substitute fitted or provisional data."""
    report_dir, data = Path(report_dir).resolve(), Path(data).resolve()
    for name in ("completion.json", "all.json", "plot_data.json", "publication_metrics.json"):
        if not (report_dir / name).is_file():
            raise FileNotFoundError("Complete report required; no figure written: " + str(report_dir / name))
    done = read(report_dir / "completion.json")
    if done["report_sources"] != report.source_hashes():
        raise ValueError("Formal reporting source changed")
    for name, expected in done["files"].items():
        if digest(selection.child(report_dir, name)) != expected:
            raise ValueError("Report artifact changed: " + name)
    before = selection.census(report_dir)
    with TemporaryDirectory(prefix="formal-figure-check-") as temporary:
        scratch = Path(temporary) / "report"
        report.report(data, scratch, selection_path, audit_path)
        for name in ("all.json", "plot_data.json", "publication_metrics.json"):
            if (scratch / name).read_bytes() != (report_dir / name).read_bytes():
                raise ValueError("Archived report differs from source reconstruction: " + name)
    if selection.census(report_dir) != before:
        raise ValueError("Original report changed during validation")
    metrics, all_rows, visual = (read(report_dir / n) for n in ("publication_metrics.json", "all.json", "plot_data.json"))
    if metrics["measured_groups"] != visual["measured_groups"] or metrics["same_input"] != visual["same_input"] or metrics["confirmation"] != visual["confirmation"]:
        raise ValueError("Publication metric and plotting views disagree")
    ready = metrics.get("ready") is True and all_rows.get("publication_ready") is True and done.get("publication_ready") is True and identity_complete(metrics["same_input"])
    if require_ready and not ready:
        raise ValueError("Independent current Full/PACES audit must pass before publication rendering; data-only export remains available")
    points, repeated = rows_from_metrics(metrics), same_input_rows(metrics["same_input"])
    provenance = {"schema": 1, "role": "selected_algorithm_figure", "publication_ready": ready,
                  "candidate_id": metrics["candidate_id"], "confirmation": metrics["confirmation"],
                  "selection_changed": False, "registration_sha256": metrics["registration_sha256"],
                  "report_files": before, "report_source_hashes": done["report_sources"],
                  "figure_source_sha256": digest(__file__), "inherited_renderer_source_sha256": digest(rendering.__file__),
                  "physical_reconstruction": metrics["physical_reconstruction"],
                  "identity_reconstruction": metrics["identity_reconstruction"],
                  "same_input_plot_rows": repeated, "same_input_verification": metrics["same_input"],
                  "statistics": "Exact copied report P95s and paired start-cluster intervals; actual tick percentage is 100 times the validated count divided by all 48 first requests",
                  "timing_scope": "Same AVX runtime and documented current-user affinity reservation; system tasks remain unconstrained",
                  "exclusive_timing_proven": False, "physical_data": str(data), "report_directory": str(report_dir)}
    return points, provenance


def compact_table_rows(points):
    indexed = rendering.indexed(points)
    rows = []
    for budget in (50, 100):
        for mode in MODES:
            p, r = (indexed[phase, budget, mode] for phase in ("primary", "reverse"))
            rows.append({"budget_ms": budget, "mode": mode, "label": LABELS[mode],
                         "primary_p95_ms": p["request_p95_ms"], "reverse_p95_ms": r["request_p95_ms"],
                         "primary_delivery_percent": p["effective_delivery_percent"], "reverse_delivery_percent": r["effective_delivery_percent"],
                         "primary_successes": p["successes"], "reverse_successes": r["successes"],
                         "primary_episodes": p["episodes"], "reverse_episodes": r["episodes"]})
    return rows


def compact_table(rows):
    lines = [r"\begin{tabular}{@{}clrrr@{}}", r"\toprule",
             r"Budget & Method & P95 [ms] & Delivery [\%] & Success \\", r"\midrule"]
    for row in rows:
        p95 = f"{row['primary_p95_ms']:.2f}/{row['reverse_p95_ms']:.2f}"
        delivery = "/".join(f"{row[key]:.1f}".rstrip("0").rstrip(".") for key in ("primary_delivery_percent", "reverse_delivery_percent"))
        success = f"{row['primary_successes']}/{row['reverse_successes']}"
        lines.append(f"{row['budget_ms']} & {row['label']} & {p95} & {delivery} & {success}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              "% Every cell reports primary/reverse order; no favorable order selected.",
              "% Success is a count out of 48 episodes per order (24 starts x nominal/gust). Denominators are in the companion CSV."]
    return "\n".join(lines) + "\n"


def data_artifacts(points, provenance, data, report_dir, out):
    data, report_dir, out = Path(data).resolve(), Path(report_dir).resolve(), Path(out).resolve()
    if out.is_relative_to(data) or out.is_relative_to(report_dir):
        raise ValueError("Write figure data outside original physical/report evidence")
    rendering.indexed(points)
    out.parent.mkdir(parents=True, exist_ok=True)
    tables = compact_table_rows(points)
    values = [(points, out.with_suffix(".csv")), (tables, out.with_name(out.name + "_table").with_suffix(".csv"))]
    if provenance["same_input_plot_rows"]:
        values.append((provenance["same_input_plot_rows"], out.with_name(out.name + "_same_input").with_suffix(".csv")))
    paths = []
    for rows, path in values:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        paths.append(path)
    if provenance["publication_ready"]:
        path = out.with_name(out.name + "_table").with_suffix(".tex")
        path.write_text(compact_table(tables))
        paths.append(path)
    path = out.with_suffix(".data_provenance.json")
    selection.write(path, provenance | {"rendered": False, "artifacts": {p.name: digest(p) for p in paths}})
    return paths + [path]


def draw(points, provenance, data, report_dir, out):
    if not provenance.get("publication_ready"):
        raise ValueError("Unverified publication data cannot render a formal figure")
    if not provenance.get("same_input_plot_rows"):
        raise ValueError("Complete six-pass figure evidence required")
    paths = data_artifacts(points, provenance, data, report_dir, out)
    paths += rendering.draw(points, provenance, data, out, svg=True, paper=True)
    paths += rendering.draw_same_input(provenance["same_input_plot_rows"], provenance, data,
                                      Path(out).with_name(Path(out).name + "_same_input"))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "data", "selection", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--identity-audit", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    points, provenance = load_verified(args.report, args.data, args.selection, args.identity_audit,
                                       require_ready=not args.data_only)
    if args.check_only:
        print(json.dumps({"verified": True, "publication_ready": provenance["publication_ready"], "rows": len(points)}))
    else:
        files = data_artifacts(points, provenance, args.data, args.report, args.out) if args.data_only else draw(points, provenance, args.data, args.report, args.out)
        for path in files:
            print(path)


if __name__ == "__main__":
    main()
