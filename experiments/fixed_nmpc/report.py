"""Summarize complete fixed-N campaigns without re-solving or filtering failures."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import design
from .run import digest, load_episodes

LABELS = {"paces":"PACES", "fixed_affine":"Fixed affine MPC", "nmpc_rti":"NMPC (RTI)", "nmpc_sqp":"NMPC (SQP)"}
COLORS = {"paces":"#303457", "fixed_affine":"#8CA6B6", "nmpc_rti":"#7A8B89", "nmpc_sqp":"#A08B81"}


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def compact(episode):
    plans = episode["plans"]
    submitted = [p for p in plans if p["delivery_status"] != "busy"]
    valid = [p for p in submitted if "error" not in p]
    raw = [p.get("raw_box_violation", 0.) or 0. for p in submitted]
    all_raw = [np.asarray(p["raw_queue"]) for p in submitted if "raw_queue" in p]
    raw_count = sum(int(np.count_nonzero((q < 0.) | (q > 4.905))) for q in all_raw)
    material_count = sum(int(np.count_nonzero((q < -1e-6) | (q > 4.905+1e-6))) for q in all_raw)
    return {key:episode[key] for key in ("phase", "cohort", "condition", "case_id", "start_id", "mode", "horizon", "budget_ms")} | {
        "success":episode["success"], "completed":episode["completed"], "capture":episode["endpoint_capture"],
        "ground":episode["exit"] is not None and episode["exit"]["reason"] == "ground",
        "exit":episode["exit"] is not None, "elapsed_ticks":episode["elapsed_ticks"],
        "observed_cost":episode["observed_cost"], "selection_cost":episode["selection_cost"],
        "errors":episode["endpoint_errors"], "censored":episode["endpoint_errors_censored"],
        "scheduled":design.RELEASES, "observed_releases":len(plans), "submitted":len(submitted), "valid":len(valid),
        "on_time":sum(p["delivery_status"] == "on_time" for p in plans),
        "late":sum(p["delivery_status"] == "late" for p in plans),
        "busy":sum(p["delivery_status"] == "busy" for p in plans),
        "invalid":sum(p["delivery_status"] == "error" for p in plans),
        "installed":len(episode["installed"]),
        "latencies_ms":[p["wall_ns"]*1e-6 for p in submitted],
        "first_ms":submitted[0]["wall_ns"]*1e-6 if submitted else None,
        "raw_requests":sum(v > 0. for v in raw), "material_raw_requests":sum(v > 1e-6 for v in raw),
        "raw_samples":raw_count, "material_raw_samples":material_count, "peak_raw_N":max(raw, default=0.),
        "raw_queue_available_requests":len(all_raw), "raw_queue_missing_requests":len(submitted)-len(all_raw),
        "raw_box_diagnostic_available_requests":sum(p.get("raw_box_violation") is not None for p in submitted),
        "raw_box_diagnostic_missing_requests":sum(p.get("raw_box_violation") is None for p in submitted),
        "applied_samples":episode["applied_violating_motor_samples"],
        "iteration_limit_requests":sum(p.get("iteration_limit", False) for p in submitted),
        "converged_requests":sum(p.get("converged", False) for p in submitted),
        "qps":sum(p.get("qps", 0) for p in submitted),
        "nominal_defects":[p["trajectory_defect"] for p in submitted if p.get("trajectory_defect") is not None]}


def aggregate(rows):
    latency = [v for row in rows for v in row["latencies_ms"]]
    error = np.array([r["errors"] for r in rows])
    scheduled = sum(r["scheduled"] for r in rows)
    result = {"episodes":len(rows), "unique_starts":len({r["start_id"] for r in rows}),
              "requests_p50_ms":percentile(latency, 50), "requests_p95_ms":percentile(latency, 95),
              "first_request_p95_ms":percentile([r["first_ms"] for r in rows if r["first_ms"] is not None], 95)}
    for key in ("success", "completed", "capture", "ground", "exit", "scheduled", "observed_releases", "submitted",
                "valid", "on_time", "late", "busy", "invalid", "installed", "raw_requests", "material_raw_requests",
                "raw_samples", "material_raw_samples", "applied_samples", "iteration_limit_requests", "converged_requests", "qps",
                "raw_queue_available_requests", "raw_queue_missing_requests", "raw_box_diagnostic_available_requests", "raw_box_diagnostic_missing_requests"):
        result[key] = sum(r[key] for r in rows)
    result.update(success_percent=100*result["success"]/len(rows), effective_delivery_percent=100*result["on_time"]/scheduled,
                  installed_percent=100*result["installed"]/scheduled,
                  on_time_among_valid_submitted_percent=100*result["on_time"]/result["valid"] if result["valid"] else None,
                  unobserved_after_exit_percent=100*(scheduled-result["observed_releases"])/scheduled,
                  unobserved_after_exit_releases=scheduled-result["observed_releases"],
                  peak_raw_N=max(r["peak_raw_N"] for r in rows),
                  full_duration_cost_median=percentile([r["observed_cost"] for r in rows if r["completed"]], 50),
                  full_duration_cost_cases=sum(r["completed"] for r in rows),
                  full_duration_cost_sum=sum(r["observed_cost"] for r in rows if r["completed"]),
                  selection_total_cost=sum(r["observed_cost"] for r in rows) if all(r["completed"] for r in rows) else None,
                  censored_terminal_cases=sum(r["censored"] for r in rows),
                  nominal_defect_p95=percentile([d for r in rows for d in r["nominal_defects"]], 95))
    for index, name in enumerate(("position_m", "speed_m_s", "attitude_rad", "omega_rad_s")):
        result[f"terminal_{name}_median_including_censored"] = float(np.median(error[:, index]))
        result[f"terminal_{name}_max_including_censored"] = float(np.max(error[:, index]))
    starts = defaultdict(list)
    for row in rows:
        starts[row["start_id"]].append(row)
    robust = sum(all(r["success"] for r in group) for group in starts.values())
    low, high = wilson(robust, len(starts))
    result.update(all_observed_trials_successful_starts=robust,
                  all_observed_trials_successful_start_percent=100*robust/len(starts),
                  all_observed_trials_successful_start_wilson_low=low,
                  all_observed_trials_successful_start_wilson_high=high)
    return result



def wilson(successes, trials):
    """A per-start binary summary, distinct from repeated episode success."""
    if not trials:
        return None, None
    z = 1.959963984540054
    rate = successes/trials
    denominator = 1+z*z/trials
    centre = (rate+z*z/(2*trials))/denominator
    radius = z*np.sqrt(rate*(1-rate)/trials+z*z/(4*trials*trials))/denominator
    return 100*max(0., centre-radius), 100*min(1., centre+radius)


def metrics(rows):
    latency = [v for row in rows for v in row["latencies_ms"]]
    return np.array([np.percentile(latency, 95) if latency else np.nan,
                     100*sum(r["on_time"] for r in rows)/sum(r["scheduled"] for r in rows),
                     100*sum(r["success"] for r in rows)/len(rows)], dtype=float)


def cluster_draws(rows, seed_key, draws=1000):
    """Resample starts within cohort, retaining all conditions/orders/requests."""
    blocks = defaultdict(list)
    for row in rows:
        blocks[(row["cohort"], row["start_id"])].append(row)
    strata = defaultdict(list)
    for key in sorted(blocks):
        strata[key[0]].append(key)
    seed = int.from_bytes(hashlib.sha256(str(seed_key).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        chosen = [keys[int(i)] for keys in strata.values() for i in rng.integers(0, len(keys), len(keys))]
        yield [row for key in chosen for row in blocks[key]]


def bootstrap_interval(rows, seed_key, draws=1000):
    values = np.array([metrics(sample) for sample in cluster_draws(rows, seed_key, draws)])
    lower, upper = np.nanpercentile(values, [2.5, 97.5], axis=0)
    result = {"bootstrap_draws":draws, "bootstrap_unit":"start within cohort; conditions/orders kept together"}
    for k, name in enumerate(("p95_ms", "delivery_percent", "success_percent")):
        result[f"{name}_cluster_low"] = float(lower[k])
        result[f"{name}_cluster_high"] = float(upper[k])
        result[f"{name}_cluster_degenerate"] = bool(lower[k] == upper[k])
    return result


def paired_comparisons(rows, draws=1000):
    """PACES minus each comparator; pair inputs, not their diverging states."""
    result = []
    phases = list(dict.fromkeys(r["phase"] for r in rows))
    if len(phases) > 1:
        phases.append("pooled")
    cohorts = list(dict.fromkeys(r["cohort"] for r in rows))
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    scopes = [(cohort, condition) for cohort in cohorts for condition in conditions]+[("all", "all")]
    for phase in phases:
        for cohort, condition in scopes:
            for budget in sorted({r["budget_ms"] for r in rows}):
                selected = [r for r in rows if r["budget_ms"] == budget
                            and (phase == "pooled" or r["phase"] == phase)
                            and (cohort == "all" or r["cohort"] == cohort)
                            and (condition == "all" or r["condition"] == condition)]
                for comparator in design.FIXED_ARMS:
                    group = [r for r in selected if r["mode"] in ("paces", comparator)]
                    a = [r for r in group if r["mode"] == "paces"]
                    b = [r for r in group if r["mode"] == comparator]
                    def identity(row):
                        return tuple(row[key] for key in ("phase", "case_id", "start_id", "budget_ms"))
                    if len(a) != len(b) or {identity(r) for r in a} != {identity(r) for r in b}:
                        raise ValueError("Paired comparison has missing or duplicate inputs")
                    if len({identity(r) for r in a}) != len(a):
                        raise ValueError("Repeated episode identity in paired comparison")
                    key = (phase, cohort, condition, budget, comparator)
                    point_a, point_b = metrics(a), metrics(b)
                    by_a, by_b = {identity(r):r for r in a}, {identity(r):r for r in b}
                    complete_keys = [key for key in by_a if by_a[key]["completed"] and by_b[key]["completed"]]
                    cost_delta = [by_a[key]["observed_cost"]-by_b[key]["observed_cost"] for key in complete_keys]
                    relative_cost = [100*(by_a[key]["observed_cost"]/by_b[key]["observed_cost"]-1) for key in complete_keys]
                    samples = []
                    for draw in cluster_draws(group, key, draws):
                        ma = metrics([r for r in draw if r["mode"] == "paces"])
                        mb = metrics([r for r in draw if r["mode"] == comparator])
                        samples.append(np.r_[ma-mb, 100*(1-ma[0]/mb[0]) if mb[0] > 0 else np.nan])
                    low, high = np.nanpercentile(samples, [2.5, 97.5], axis=0)
                    point = np.r_[point_a-point_b, 100*(1-point_a[0]/point_b[0]) if point_b[0] > 0 else np.nan]
                    record = {"phase":phase, "cohort":cohort, "condition":condition, "budget_ms":budget,
                              "comparator":comparator, "pairs":len(a), "unique_starts":len({r["start_id"] for r in a}),
                              "bootstrap_draws":draws,
                              "paired_complete_cases":len(complete_keys),
                              "paired_complete_starts":len({by_a[key]["start_id"] for key in complete_keys}),
                              "pairs_excluded_for_incomplete_cost":len(a)-len(complete_keys),
                              "paired_complete_mean_cost_paces_minus_comparator":float(np.mean(cost_delta)) if cost_delta else None,
                              "paired_complete_median_cost_paces_minus_comparator":float(np.median(cost_delta)) if cost_delta else None,
                              "paired_complete_median_cost_change_percent":float(np.median(relative_cost)) if relative_cost else None}
                    for i, name in enumerate(("paces_minus_p95_ms", "paces_minus_delivery_pp", "paces_minus_success_pp",
                                              "paces_latency_reduction_percent")):
                        record[name] = float(point[i])
                        record[name+"_cluster_low"] = float(low[i])
                        record[name+"_cluster_high"] = float(high[i])
                        record[name+"_cluster_degenerate"] = bool(low[i] == high[i])
                    result.append(record)
    return result

def grouped(rows, phase_pooled=False, condition_pooled=False, cohort_pooled=False):
    groups = defaultdict(list)
    for row in rows:
        key = ("pooled" if phase_pooled else row["phase"], "all" if cohort_pooled else row["cohort"],
               "all" if condition_pooled else row["condition"], row["budget_ms"], row["mode"], row["horizon"])
        groups[key].append(row)
    return [dict(zip(("phase", "cohort", "condition", "budget_ms", "mode", "horizon"), key, strict=True)) | aggregate(group)
            for key, group in groups.items()]


def write_csv(path, rows):
    if not rows:
        raise ValueError("No observations to report")
    with Path(path).open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":7, "axes.labelsize":7,
                         "axes.spines.top":False, "axes.spines.right":False, "pdf.fonttype":42})
    budgets = sorted({r["budget_ms"] for r in rows})
    phases = list(dict.fromkeys(r["phase"] for r in rows))
    groups = grouped(rows, condition_pooled=True, cohort_pooled=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.42))
    fig.subplots_adjust(left=.07, right=.99, bottom=.30, top=.78, wspace=.40)
    width = .19
    metric_names = ("requests_p95_ms", "success_percent", "terminal_position_m_median_including_censored")
    for j, mode in enumerate(design.ARMS):
        for i, budget in enumerate(budgets):
            x = i+(j-1.5)*width
            records = [next(r for r in groups if r["mode"] == mode and r["budget_ms"] == budget and r["phase"] == phase)
                       for phase in phases]
            for ax, metric in zip(axes, metric_names, strict=True):
                values = [r[metric]*(100. if metric.startswith("terminal_position") else 1.) for r in records]
                if len(phases) > 1:
                    ax.plot([x-.025, x+.025], values, color=COLORS[mode], lw=.8, alpha=.7)
                for index, value in enumerate(values):
                    offset = (index-.5)*.05 if len(phases) > 1 else 0.
                    ax.plot(x+offset, value, marker="o" if index == 0 else "s", ms=4.2,
                            markerfacecolor=COLORS[mode] if index == 0 else "white",
                            markeredgecolor=COLORS[mode], markeredgewidth=1., linestyle="none")
    for ax, title in zip(axes, ("(a) All-request P95", "(b) Strict success", "(c) Last-valid position"), strict=True):
        ax.set_title(title, loc="left", fontsize=8, pad=7)
        ax.set_xticks(range(len(budgets)), [str(b) for b in budgets])
        ax.set_xlim(-.52, max(len(budgets)-1, 0)+.52)
        ax.set_xlabel("Planning budget (ms)" if budgets != [0] else "Zero delivery delay")
        ax.grid(axis="y", color="#E5E8EA", linewidth=.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_ylim(0, 1.14*max(r["requests_p95_ms"] for r in groups))
    axes[1].set_ylim(-3, 105)
    axes[1].set_yticks((0, 50, 100))
    axes[1].set_ylabel("Fraction (%)")
    axes[2].set_ylim(0, 115*max(r["terminal_position_m_median_including_censored"] for r in groups))
    axes[2].set_ylabel("Median error (cm)")
    method_legend = [Line2D([], [], color=COLORS[mode], marker="o", linestyle="none", label=LABELS[mode], markersize=4)
                     for mode in design.ARMS]
    fig.legend(handles=method_legend, loc="upper center", bbox_to_anchor=(.52, 1.015), ncol=4,
               frameon=False, fontsize=7, handletextpad=.35, columnspacing=1.4)
    unique = len({r["start_id"] for r in rows})
    conditions = len({r["condition"] for r in rows})
    order_note = "; filled: primary, open: reverse" if len(phases) > 1 else "; zero delivery delay"
    fig.text(.5, .085, f"{unique} starts × {conditions} conditions"+order_note, ha="center", fontsize=6.5, color="#59616A")
    position_note = ("Incomplete episodes use censored last-valid positions." if any(r["censored"] for r in rows)
                     else "All episodes completed; position errors are measured at 4 s.")
    fig.text(.5, .015, position_note, ha="center", fontsize=6.5, color="#59616A")
    fig.savefig(out/"fixed_nmpc_comparison.pdf")
    fig.savefig(out/"fixed_nmpc_comparison.png", dpi=300)
    plt.close(fig)
    lines = [r"\begin{tabular}{lllrrrrr}", r"\toprule",
             r"Budget & Order & Controller & P95 & Delivery & Complete & Strict & Raw$^{\dagger}$ \\", r"\midrule"]
    for budget in budgets:
        for phase in phases:
            for mode in design.ARMS:
                row = next(r for r in groups if r["mode"] == mode and r["budget_ms"] == budget and r["phase"] == phase)
                lines.append(f"{budget} & {phase.capitalize()} & {LABELS[mode]} & {row['requests_p95_ms']:.1f} & "
                             f"{row['effective_delivery_percent']:.1f}\\% & {row['completed']}/{row['episodes']} & "
                             f"{row['success']}/{row['episodes']} & {row['material_raw_requests']} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  f"% {unique} unique starts, {conditions} conditions. Both timing orders are shown separately.",
                  "% Raw dagger counts submitted queues with >1e-6 N raw excursion; numerical repair is reported separately.",
                  "% Repeated episodes/requests are not independent starts. Different models/horizons need not yield equal controls."])
    (out/"paper_table.tex").write_text("\n".join(lines)+"\n")


def compact_paper_table(rows, out):
    groups = grouped(rows, condition_pooled=True, cohort_pooled=True)
    phases = list(dict.fromkeys(r["phase"] for r in rows))
    budgets = sorted({r["budget_ms"] for r in rows})
    labels = {"paces":"PACES", "fixed_affine":"Affine", "nmpc_rti":"RTI", "nmpc_sqp":"SQP"}
    lines = [r"\begingroup", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\renewcommand{\arraystretch}{1.02}", r"\begin{tabular}{@{}clrrr@{}}", r"\toprule",
             r"Budget & Controller & P95 [ms] & Delivery [\%] & Success \\", r"\midrule"]
    for budget in budgets:
        for mode in design.ARMS:
            records = [next(r for r in groups if r["phase"] == phase and r["mode"] == mode and r["budget_ms"] == budget)
                       for phase in phases]
            latency = "/".join(f"{r['requests_p95_ms']:.1f}" for r in records)
            delivery = "/".join(f"{r['effective_delivery_percent']:.1f}".rstrip("0").rstrip(".") for r in records)
            successes = "/".join(str(r["success"]) for r in records)
            lines.append(f"{budget} & {labels[mode]} & {latency} & {delivery} & {successes} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup",
                  "% Entries are primary/reverse; success entries are counts, each out of 48 case-condition trials.",
                  "% Complete/raw breakdown is retained in paper_table.tex and the stratified CSV files."])
    (out/"compact_paper_table.tex").write_text("\n".join(lines)+"\n")

def report(data, out):
    data, out = Path(data), Path(out)
    manifest = json.loads((data/"manifest.json").read_text())
    for archive in manifest["archives"]:
        if digest(data/archive["file"]) != archive["sha256"]:
            raise ValueError("Archive hash mismatch")
    verification = json.loads((data/"audit/verification.json").read_text())
    if not verification["verified"] or verification["manifest_sha256"] != digest(data/"manifest.json"):
        raise ValueError("Official reports require a matching successful replay audit")
    rows = [compact(r) for r in load_episodes(data)]
    if len(rows) != manifest["expected_episodes"]:
        raise ValueError("Do not report an incomplete campaign as complete")
    out.mkdir(parents=True, exist_ok=True)
    detailed = grouped(rows)
    pooled = grouped(rows, phase_pooled=True)
    write_csv(out/"summary.csv", detailed)
    write_csv(out/"pooled_orders.csv", pooled)
    flatten = []
    for row in rows:
        row = row.copy()
        for key in ("errors", "latencies_ms", "nominal_defects"):
            row[key] = json.dumps(row[key], separators=(",", ":"))
        flatten.append(row)
    write_csv(out/"episodes.csv", flatten)
    if manifest["kind"] == "development":
        write_csv(out/"development_frontier.csv", grouped(rows, condition_pooled=True))
    else:
        render(rows, out)
        compact_paper_table(rows, out)
        write_csv(out/"paired_comparisons.csv", paired_comparisons(rows))
        cost_keys = ("phase", "cohort", "condition", "budget_ms", "mode", "horizon", "episodes", "unique_starts", "completed",
                     "exit", "full_duration_cost_cases", "full_duration_cost_median", "full_duration_cost_sum", "selection_total_cost")
        write_csv(out/"cost_summary.csv", [{key:r[key] for key in cost_keys} for r in detailed])
        order_groups = defaultdict(list)
        for row in rows:
            order_groups[(row["phase"], row["budget_ms"], row["mode"])].append(row)
        intervals = []
        for key, group in order_groups.items():
            intervals.append({"phase":key[0], "budget_ms":key[1], "mode":key[2]} | aggregate(group)
                             | bootstrap_interval(group, key))
        write_csv(out/"order_summary_intervals.csv", intervals)
    provenance = {"input_manifest_sha256":digest(data/"manifest.json"), "episodes":len(rows),
                  "report_source_sha256":digest(Path(__file__)), "bootstrap_applied":manifest["kind"] != "development",
                  "latency_population":"All submitted requests, including invalid and late returns; busy releases have no solve latency",
                  "effective_delivery_denominator":"20 scheduled releases per episode, including releases after physical exit; separate valid-submitted on-time rate distinguishes exits from deadline misses",
                  "cost_comparisons":"Full-duration costs only. Paired cost differences use the intersection of completed cases and report every exclusion; not an unconditional cost ranking",
                  "raw_command_coverage":"Raw command array availability and diagnostic availability are counted separately; missing arrays do not imply zero raw violation",
                  "terminal_errors":"Last valid physical state; failed endpoints remain included and censored explicitly",
                  "claim_scope":"Four controller arms, not four independent external method families; no cross-model control identity claim",
                  "statistical_unit":"Unique start; conditions, orders and all requests retained in each bootstrap cluster; cohort-stratified sampling",
                  "bootstrap":"1000 deterministic resamples; 2.5/97.5 percentiles. Descriptive uncertainty across frozen starts, not a population guarantee",
                  "degenerate_intervals":"Flagged explicitly; all-success/all-failure bootstrap degeneracy is not evidence of certainty",
                  "start_level_wilson":"Supplementary binary outcome: every observed trial for a start must succeed; Wilson reference interval assumes independent Bernoulli starts; finite-suite evidence only",
                  "paired_latency_scope":"Same initial cases, but controller trajectories/request populations may diverge; this is not a same-input solver speedup",
                  "timing_uncertainty":"Start resampling does not estimate shared-host scheduling uncertainty; both observed timing orders are retained separately"}
    (out/"report_manifest.json").write_text(json.dumps(provenance, indent=2)+"\n")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.data, args.out), indent=2))
