"""Post-hoc paired task contrasts from fully admitted Scout study archives.

The 48 physical starts, not individual planner requests or repeated orders,
are the resampling units. These intervals are descriptive and unadjusted;
they neither tune a controller nor constitute a preregistered hypothesis test.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from figure_source.publication import scout_fixed_mpc as publication

SEED = 20261114
REPLICATES = 20000
METRICS = ("restricted_settle_s", "execution_cost")
EXCESSES = ("applied_command_excess", "max_wheel_speed_excess",
            "max_wheel_acceleration_excess")


def _finite_nonnegative(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"Expected finite nonnegative {name}")
    return float(value)


def paired_group(rows, phase, order, budget, initial_cases):
    """Retain all 48 starts and reject duplicate, unpaired or partial costs."""
    selected = [r for r in rows if (r["phase"], r["order"], r["budget_ms"])
                == (phase, order, budget)]
    maps = {method: {} for method in publication.METHODS}
    for row in selected:
        method, case = row["method"], row["case_id"]
        if method not in maps or not isinstance(case, str) or case in maps[method]:
            raise ValueError("Unknown method or duplicate physical start")
        if (row.get("completed") is not True or row.get("execution_cost_penalized") is not False):
            raise ValueError("Paired cost analysis requires complete execution; partial costs are not comparable")
        if type(row.get("success")) is not bool:
            raise ValueError("Expected a Boolean task outcome")
        for name in METRICS:
            _finite_nonnegative(row[name], name)
        if row["restricted_settle_s"] > 8 or (not row["success"] and row["restricted_settle_s"] != 8):
            raise ValueError("Settling must retain unsuccessful starts at the 8 s cap")
        maps[method][case] = row
    ids = sorted(maps["paces"])
    if len(ids) != 48 or any(set(group) != set(ids) for group in maps.values()):
        raise ValueError("Every method requires the same 48 unique physical starts")
    for case in ids:
        if case not in initial_cases or initial_cases[case]["case_id"] != case:
            raise ValueError("Paired physical start is absent from the registered design")
        reference = initial_cases[case]
        _finite_nonnegative(reference["speed_mps"], "registered initial speed")
        for group in maps.values():
            # The frozen report uses speed_mps for terminal body speed. It is
            # an outcome and can differ by method; initial speed comes only
            # from the registered input design, whose hash is admitted above.
            if any(group[case][name] != reference[name]
                   for name in ("stratum", "distance", "side")):
                raise ValueError("Paired start strata or task factors disagree")
    strata = sorted({maps["paces"][case]["stratum"] for case in ids})
    indices = [np.array([j for j, case in enumerate(ids)
                         if maps["paces"][case]["stratum"] == stratum]) for stratum in strata]
    if len(strata) != 12 or any(len(index) != 4 for index in indices):
        raise ValueError("The paired cohort must retain 12 strata with four starts each")
    if any(len({initial_cases[ids[j]]["speed_mps"] for j in index}) != 1 for index in indices):
        raise ValueError("Each registered task stratum must have one initial-speed level")

    rng = np.random.default_rng(SEED)
    draws = np.concatenate([rng.choice(index, size=(REPLICATES, 4), replace=True)
                            for index in indices], axis=1)
    result = dict(phase=phase, order=order, budget_ms=budget, independent_starts=48, strata=12,
                  paces_successes=sum(row["success"] for row in maps["paces"].values()),
                  fixed_successes=sum(row["success"] for row in maps["fixed"].values()),
                  initial_speed_counts=[dict(initial_speed_mps=speed,
                      starts=sum(initial_cases[case]["speed_mps"] == speed for case in ids))
                      for speed in sorted({initial_cases[case]["speed_mps"] for case in ids})], metrics={})
    for metric in METRICS:
        paces = np.array([maps["paces"][case][metric] for case in ids], dtype=float)
        fixed = np.array([maps["fixed"][case][metric] for case in ids], dtype=float)
        delta = paces-fixed
        bootstrap_delta = delta[draws].mean(axis=1)
        bootstrap_reference = fixed[draws].mean(axis=1)
        percent_ci = (np.quantile(100*bootstrap_delta/bootstrap_reference, [.025, .975]).tolist()
                      if np.all(bootstrap_reference > 0) else None)
        by_stratum = []
        for stratum, index in zip(strata, indices, strict=True):
            difference = float(delta[index].mean())
            fixed_mean = float(fixed[index].mean())
            by_stratum.append(dict(stratum=stratum, starts=len(index),
                initial_speed_mps=initial_cases[ids[index[0]]]["speed_mps"],
                paces_mean=float(paces[index].mean()), fixed_mean=fixed_mean,
                paces_minus_fixed=difference,
                mean_ratio_percent=100*difference/fixed_mean if fixed_mean > 0 else None,
                paces_better=int((delta[index] < 0).sum()), tied=int((delta[index] == 0).sum()),
                paces_worse=int((delta[index] > 0).sum())))
        by_distance = []
        for distance in sorted({maps["paces"][case]["distance"] for case in ids}):
            index = np.array([j for j, case in enumerate(ids)
                              if maps["paces"][case]["distance"] == distance])
            difference, reference = float(delta[index].mean()), float(fixed[index].mean())
            by_distance.append(dict(distance=distance, starts=len(index),
                paces_mean=float(paces[index].mean()), fixed_mean=reference,
                paces_minus_fixed=difference,
                mean_ratio_percent=100*difference/reference if reference > 0 else None,
                paces_better=int((delta[index] < 0).sum()), tied=int((delta[index] == 0).sum()),
                paces_worse=int((delta[index] > 0).sum())))
        mean_difference, fixed_mean = float(delta.mean()), float(fixed.mean())
        result["metrics"][metric] = dict(paces_mean=float(paces.mean()), fixed_mean=fixed_mean,
            paces_minus_fixed=mean_difference,
            mean_ratio_percent=100*mean_difference/fixed_mean if fixed_mean > 0 else None,
            posthoc_95_percentile_ci_delta=np.quantile(bootstrap_delta, [.025, .975]).tolist(),
            posthoc_95_percentile_ci_percent=percent_ci,
            paces_better=int((delta < 0).sum()), tied=int((delta == 0).sum()),
            paces_worse=int((delta > 0).sum()),
            strata_better=sum(row["paces_minus_fixed"] < 0 for row in by_stratum),
            strata_worse=sum(row["paces_minus_fixed"] > 0 for row in by_stratum),
            stratified=by_stratum, distance_groups=by_distance)
    return result


def analyze_report(report, phase, initial_cases):
    """Add violation episode counts without treating them as event counts."""
    # This gate preserves every group, method, order, release and failed task.
    publication.rows_from_report(report, phase)
    rows = report["per_episode"]
    groups, paired = [], []
    axes = publication.GROUPS if phase == "measured" else (("primary", 0),)
    for order, budget in axes:
        paired.append(paired_group(rows, phase, order, budget, initial_cases))
    for original in report["groups"]:
        group = dict(original)
        members = [row for row in rows if all(row[name] == group[name]
                   for name in ("phase", "order", "budget_ms", "method"))]
        for name in EXCESSES:
            group[name+"_episode_count"] = sum(_finite_nonnegative(row[name], name) > 0
                                               for row in members)
        groups.append(group)
    return groups, paired


def tradeoff_points(output):
    """Use all four measured comparisons without suppressing an adverse cell."""
    selected = output["phases"]["measured"]["selected_horizon"]
    if (type(selected) is not int or selected < 1
            or output["phases"]["immediate"]["selected_horizon"] != selected):
        raise ValueError("Plot requires one metadata-bound development-selected horizon")
    measured = [row for row in output["paired"] if row["phase"] == "measured"]
    keyed = {(row["order"], row["budget_ms"]): row for row in measured}
    if len(measured) != 4 or set(keyed) != set(publication.GROUPS):
        raise ValueError("The tradeoff plot retains all four budget/order comparisons")
    values = {}
    for metric in METRICS:
        cells = []
        for group in publication.GROUPS:
            row = keyed[group]
            if row["independent_starts"] != 48 or row["strata"] != 12:
                raise ValueError("Expected all 48 paired starts in 12 strata")
            item = row["metrics"][metric]
            point, interval = item["mean_ratio_percent"], item["posthoc_95_percentile_ci_percent"]
            if (isinstance(point, bool) or not isinstance(point, (int, float))
                    or not math.isfinite(point) or not isinstance(interval, list) or len(interval) != 2
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(value) for value in interval)
                    or interval[0] > interval[1]):
                raise ValueError("A finite percentage contrast and interval are required for this plot")
            cells.append(dict(estimate=point, lower=interval[0], upper=interval[1]))
        values[metric] = cells
    return selected, values


def render_tradeoff(output, out):
    """Render admitted task averages; negative values favor PACES."""
    selected, values = tradeoff_points(output)
    publication._style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65))
    panels = (("restricted_settle_s", "(a) Settling time", "#39376B"),
              ("execution_cost", "(b) Execution cost", "#8DA9CA"))
    for ax, (metric, title, color) in zip(axes, panels, strict=True):
        cells = values[metric]
        x = np.arange(4)
        lower = np.array([cell["lower"] for cell in cells])
        upper = np.array([cell["upper"] for cell in cells])
        estimates = np.array([cell["estimate"] for cell in cells])
        ax.axhline(0, color="#697585", lw=.8, zorder=2)
        # Drawing intervals independently also supports a percentile interval
        # that does not contain its point estimate, without distorting it.
        ax.vlines(x, lower, upper, color=color, lw=1.35, zorder=3)
        ax.hlines(lower, x-.055, x+.055, color=color, lw=1.1, zorder=3)
        ax.hlines(upper, x-.055, x+.055, color=color, lw=1.1, zorder=3)
        ax.plot(x, estimates, "o", ms=4.3, mfc=color, mec="#39376B", mew=.65, zorder=4)
        low = min(0., float(lower.min()), float(estimates.min()))
        high = max(0., float(upper.max()), float(estimates.max()))
        span = high-low or 1.
        ax.set(xticks=x, xticklabels=("P50", "P100", "R50", "R100"),
               xlim=(-.35, 3.35), ylim=(low-.12*span, high+.12*span),
               ylabel="Mean change (%)")
        ax.set_title(title, loc="left", fontsize=8.5, pad=8)
        publication._clean(ax)
    fig.suptitle(f"PACES vs. development-selected Fixed MPC (N={selected})", fontsize=9, y=.98)
    fig.text(.5, .075, "48 paired starts · 12 strata · Unadjusted post-hoc 95% intervals",
             ha="center", fontsize=7, color="#525D6C")
    fig.text(.5, .015, "P/R: primary/reverse order · 50/100: budget (ms) · Negative values favor PACES",
             ha="center", fontsize=6.7, color="#525D6C")
    fig.subplots_adjust(left=.085, right=.985, bottom=.25, top=.77, wspace=.32)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(out/f"task_tradeoff.{suffix}", dpi=300, bbox_inches="tight", pad_inches=.045)
    plt.close(fig)
    distance_details = []
    for distance in ("near", "far"):
        changes = [cell["mean_ratio_percent"] for row in output["paired"] if row["phase"] == "measured"
                   for cell in row["metrics"]["restricted_settle_s"]["distance_groups"]
                   if cell["distance"] == distance]
        if len(changes) == 4 and all(value is not None for value in changes):
            distance_details.append(f"{distance}-goal mean settling changes span "
                                    f"{min(changes):+.2f}% to {max(changes):+.2f}%")
    distance_note = ("Across the four measured groups, " + "; ".join(distance_details) + ". "
                     if distance_details else "")
    caption = (f"PACES relative to development-selected fixed-horizon MPC (N={selected}). "
        "Points show the percentage change in paired means for all 48 starts; negative values favor PACES. "
        f"Intervals are unadjusted post-hoc 95% percentile intervals from {REPLICATES:,} resamples, "
        "drawing four paired starts within each of the 12 fixed strata. Budget/order groups are analyzed "
        "separately; reversed order does not add independent starts. P/R means primary/reverse order, "
        "and 50/100 denotes the compute budget in ms. Average changes do not imply improvement for every "
        "start or stratum. Near/far contrasts and all per-stratum means are retained in task_analysis.json; "
        "they must not be replaced by a claim that every task group improves. "
        + distance_note + output["phases"]["measured"]["resource"]["scope"] + ".\n")
    (out/"task_tradeoff_caption.txt").write_text(caption)
    return {name: publication.digest(out/name) for name in (
        "task_tradeoff.pdf", "task_tradeoff.svg", "task_tradeoff.png", "task_tradeoff_caption.txt")}


def publish(data, out):
    study, out = Path(data), Path(out)
    package = ROOT/"experiments/scout_fixed_mpc"
    design = study/"inputs.json" if (study/"inputs.json").exists() else package/"inputs.json"
    registration = study/"registration.json" if (study/"registration.json").exists() else package/"registration.json"
    # Both complete source/raw/replay/identity/report gates run before analysis
    # or output creation; this script is not an alternative admission route.
    loaded = {phase: publication.load_phase(study, phase, design, registration)
              for phase in ("immediate", "measured")}
    if loaded["immediate"][2]["selection"] != loaded["measured"][2]["selection"]:
        raise ValueError("Both phases must use the same frozen development selection")
    registered_cases = publication.read(design)["cases"]
    initial_cases = {case["case_id"]: case for case in registered_cases}
    if len(initial_cases) != len(registered_cases):
        raise ValueError("Duplicate physical start in the registered design")
    output = dict(schema=1,
        scope="Post-hoc paired task analysis after complete publication admission; no tuning, exclusions or solver calls.",
        bootstrap=dict(seed=SEED, replicates=REPLICATES, unit="paired physical start",
            resampling="48 starts, 12 fixed strata, four draws with replacement per stratum; each budget/order analyzed separately",
            interval="Unadjusted post-hoc percentile 95% interval; not preregistered confirmatory testing",
            percentage="Ratio of paired mean difference to fixed mean; not mean individual percentage change",
            undefined_percentage="Null if the reference mean or a bootstrap reference mean is zero"),
        groups=[], paired=[], phases={},
        design_sha256=publication.digest(design), registration_sha256=publication.digest(registration),
        script_sha256=publication.digest(__file__), admission_script_sha256=publication.digest(publication.__file__),
        numpy_version=np.__version__)
    for phase, (report, _, meta, replay, identity) in loaded.items():
        groups, paired = analyze_report(report, phase, initial_cases)
        output["groups"].extend(groups)
        output["paired"].extend(paired)
        output["phases"][phase] = dict(raw_archive_sha256=meta["archive_sha256"],
            same_input_sha256=identity["audit_sha256"], physics=replay, identity=identity,
            resource=publication.resource_description(meta), selected_horizon=meta["selection"]["selected_horizon"])
    # Validate all display cells before creating any new output artifact.
    tradeoff_points(output)
    out.mkdir(parents=True, exist_ok=True)
    output["artifacts"] = render_tradeoff(output, out)
    (out/"task_analysis.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = publish(args.data, args.out)
    print(json.dumps(dict(groups=len(result["groups"]), paired_groups=len(result["paired"]),
                         bootstrap=result["bootstrap"])))
