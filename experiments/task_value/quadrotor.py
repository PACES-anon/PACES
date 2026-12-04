"""Extract the registered quadrotor hover cohorts without pooling hosts or orders."""

import csv
import hashlib
import json
from collections import Counter
from itertools import product
from math import fsum, isclose
from pathlib import Path


WORKSTATION = "Threadripper PRO 7965WX"
CAMPAIGNS = {
    "Gold 6430": Path("experiments/gc_lifetime_confirmation/rental"),
    "Platinum 8358": Path("experiments/rental_hover_repeat/rental"),
    WORKSTATION: Path("experiments/rental_hover_repeat/workstation/campaign"),
}
REPORT_INPUTS = ("plot_data.json", "measured/episodes.csv", "immediate/relative_cost.csv")
MODES = {"full": "full", "paces": "paces", "fixed": "fixed_refined"}


def cost_effect(row):
    if int(row["paired_complete_cost_cases"]) != 48 or int(row["incomplete_cost_exclusions"]):
        raise ValueError("The hover execution-cost comparison requires all 48 pairs")
    return [float(row[key]) for key in (
        "paired_sum_cost_change_percent",
        "paired_sum_cost_change_percent_low",
        "paired_sum_cost_change_percent_high",
    )]


def motion_choices(episodes, phase, budget, expected_effect):
    paired = {}
    horizons = Counter()
    for ep in episodes:
        if ep["phase"] != phase or int(ep["budget_ms"]) != budget or ep["mode"] not in ("paces", "fixed_refined"):
            continue
        key = (ep["start_id"], ep["condition"])
        pair = paired.setdefault(key, {})
        if ep["completed"] != "True" or ep["mode"] in pair:
            raise ValueError(f"Incomplete or duplicate hover trajectory at {key}")
        pair[ep["mode"]] = float(ep["observed_cost"])
        if ep["mode"] == "paces":
            horizons.update(json.loads(ep["selected_horizons"]))
    conditions = ("nominal", "gust")
    starts = {key[0] for key in paired}
    if len(starts) != 24 or paired.keys() != set(product(starts, conditions)):
        raise ValueError("Hover requires 24 paired starts under both disturbances")
    ratios = {}
    for condition in (*conditions, "all"):
        cases = [pair for (_, c), pair in paired.items() if condition == "all" or condition == c]
        ratios[condition] = 100 * (fsum(p["paces"] for p in cases) / fsum(p["fixed_refined"] for p in cases) - 1)
    if sum(horizons.values()) != 960 or not isclose(ratios.pop("all"), expected_effect, abs_tol=1e-9):
        raise ValueError("Hover horizon census or reconstructed cost disagrees with the source report")
    return dict(sorted(horizons.items())), ratios


def verify_campaign(campaign, host, publication):
    """Bind the named CPU to the same validated run that produced the table inputs."""
    launch = json.loads((campaign / "launch_status.json").read_bytes())
    if launch["exit_code"] != 0 or not publication["ready"] or publication["study"] != "gc_lifetime_confirmation":
        raise ValueError(f"Incomplete hover campaign on {host}")
    for directory, checksums, filenames in (
        (campaign, launch["evidence_sha256"], ("resources_before_closed_loop.json", "measurement_workflow.json")),
        (campaign / "report", publication["files"], REPORT_INPUTS),
    ):
        for name in filenames:
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != checksums[name]:
                raise ValueError(f"Changed hover campaign evidence on {host}: {directory / name}")
    resource = json.loads((campaign / "resources_before_closed_loop.json").read_bytes())
    if not set(host.split()).issubset(resource["cpu_model"].split()):
        raise ValueError(f"Expected {host}, found {resource['cpu_model']}")
    workflow = json.loads((campaign / "measurement_workflow.json").read_bytes())
    if workflow["original_validation_sha256"] != publication["legacy_physical_validation_sha256"]:
        raise ValueError(f"The report and recorded measurement on {host} come from different runs")


def collect(root: Path) -> dict:
    selection_path = Path("experiments/fixed_nmpc/data/selection.json")
    selection = json.loads((root / selection_path).read_text())
    horizon = selection["selected"]["nmpc_sqp"]
    candidates = [row for row in selection["grid"] if row["mode"] == "nmpc_sqp"]
    result = {
        "fixed_horizon": horizon,
        "development_horizons": [row["horizon"] for row in candidates],
        "development_episodes_per_horizon": 16,
        "sources": [str(selection_path)],
        "hosts": {},
    }
    if [r["horizon"] for r in candidates if r["selected"]] != [horizon] or any(r["episodes"] != 16 for r in candidates):
        raise ValueError("Invalid development selection for fixed SQP")
    for host, campaign in CAMPAIGNS.items():
        report = campaign / "report"
        manifest = root / report / "publication.json"
        if host == WORKSTATION and not manifest.is_file():
            continue
        publication = json.loads(manifest.read_bytes())
        if host == WORKSTATION and not publication["ready"]:
            continue
        verify_campaign(root / campaign, host, publication)
        plot, episodes_path, immediate_path = (report / name for name in REPORT_INPUTS)
        result["sources"].extend(map(str, [plot, episodes_path, immediate_path]))
        archive = json.loads((root / plot).read_text())
        audit = archive["same_input"]["summary"]
        if not (archive["same_input"]["independently_reconstructed"] and
                archive["physical_verification"]["independently_reconstructed"] and
                audit["verified"] and audit["protocol_complete"] and all(audit["checks"].values())
                and audit["identity_counts"]["paces"] == audit["comparison_groups"]):
            raise ValueError(f"Incomplete hover verification on {host}")
        with (root / immediate_path).open(newline="") as stream:
            immediate, = (r for r in csv.DictReader(stream) if r["mode"] == "paces" and r["comparator"] == "fixed_refined")
        with (root / episodes_path).open(newline="") as stream:
            episodes = list(csv.DictReader(stream))
        groups = []
        for group in archive["measured_groups"]:
            phase, budget = group["phase"], group["budget_ms"]
            methods = group["methods"]
            if methods["fixed_refined"]["statistics"]["horizon"] != horizon:
                raise ValueError("The deployed fixed SQP differs from its development selection")
            effect = cost_effect(methods["paces"]["cost_vs_fixed"])
            counts, costs = motion_choices(episodes, phase, budget, effect[0])
            stats = {}
            for label, key in MODES.items():
                s = methods[key]["statistics"]
                stats[label] = dict(p95_ms=s["requests_p95_ms"], captures=s["capture"], successes=s["success"],
                                    episodes=s["episodes"], on_time=s["on_time"], scheduled=s["scheduled"],
                                    cost_sum=s["full_duration_cost_sum"])
            groups.append(dict(order=phase, budget_ms=budget, methods=stats, cost_vs_fixed_pct_ci95=effect,
                               paces_horizons=counts, cost_vs_fixed_pct_by_condition=costs))
        if len(groups) != 4 or {(g["order"], g["budget_ms"]) for g in groups} != set(product(("primary", "reverse"), (50, 100))):
            raise ValueError(f"Missing or duplicate measured group on {host}")
        frozen = {a["arm"]: a for a in audit["aggregate"] if a["cohort"] == "all"}
        result["hosts"][host] = dict(
            groups=groups, immediate_cost_vs_fixed_pct_ci95=cost_effect(immediate),
            frozen=dict(distinct_inputs=audit["observations"], matched_comparisons=audit["identity_counts"]["paces"],
                        full_qps=frozen["full"]["proposal_qps"], paces_qps=frozen["paces"]["proposal_qps"],
                        full_p95_ms=frozen["full"]["wall_ms"]["p95"], paces_p95_ms=frozen["paces"]["wall_ms"]["p95"]),
        )
    return result
