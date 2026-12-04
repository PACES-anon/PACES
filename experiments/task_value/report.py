"""Rebuild the measured-delay task comparison from the published simulation records."""

import argparse
import hashlib
import json
from pathlib import Path

from experiments.task_value import quadrotor, scout


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def rental_scout():
    source = ROOT / "experiments/task_value_measured/data/summary.json"
    contents = source.read_bytes()
    data = json.loads(contents)
    protocol, proof = data["protocol"], data["verification"]
    scheduled = sum(m["scheduled"] for g in data["groups"] for m in g["methods"].values())
    audited = proof["audited_requests"]
    if (protocol["phase"] != "measured" or protocol["smoke"] is not False
            or data["fixed_horizon"] != 10 or data["distinct_test_starts"] != 48
            or proof["physics_episodes"] != 576 or protocol["episodes"] != 576
            or proof["raw_sha256"] != protocol["archive_sha256"]
            or audited + proof["skipped_releases"] != scheduled or data["same_input_requests"] != audited):
        raise ValueError("Table II requires the complete audited N=10 measured campaign")
    return dict(source=str(source.relative_to(ROOT)), sha256=hashlib.sha256(contents).hexdigest(),
                cpu=protocol["runtime_before"]["cpu_model"], fixed_horizon=data["fixed_horizon"],
                distinct_test_starts=data["distinct_test_starts"], same_input_requests=audited,
                timing_scope=data["timing_scope"], uncertainty=data["uncertainty"], groups=data["groups"])


def measured_rows(hover, docking):
    panels = [(host.split()[-1], data["groups"], ("primary",), "cost_vs_fixed_pct_ci95")
              for host, data in hover["hosts"].items()]
    panels.append(("Scout", docking["groups"], scout.ORDERS, "settle_vs_fixed_pct_ci95"))
    rows = []
    for label, groups, orders, endpoint in panels:
        for order in orders:
            subset = sorted((g for g in groups if g["order"] == order), key=lambda g: g["budget_ms"])
            if [g["budget_ms"] for g in subset] != list(scout.BUDGETS):
                raise ValueError(f"Missing or duplicate {order} budget for {label}")
            for i, g in enumerate(subset):
                methods = [g["methods"][m] for m in scout.METHODS]
                if any(m["episodes"] != 48 for m in methods):
                    raise ValueError("Expected 48 episodes per method and group")
                task_label = f"Scout ({order[0].upper()})" if label == "Scout" else label
                fields = [task_label if i == 0 else "", str(g["budget_ms"])]
                fields.extend(f'{m["p95_ms"]:.2f}' for m in methods)
                fields.append("/".join(str(m["successes"]) for m in methods))
                settle = (f'{g["methods"]["paces"]["settle_s"]:.2f}/{g["methods"]["fixed"]["settle_s"]:.2f}'
                          if label == "Scout" else "---")
                fields.extend([settle, f'${g[endpoint][0]:+.2f}$'])
                rows.append(" & ".join(fields) + r" \\")
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "data")
    parser.add_argument("--check", action="store_true", help="compare against the saved report without writing")
    args = parser.parse_args()
    hover, docking = quadrotor.collect(ROOT), rental_scout()
    summary = {"quadrotor": hover, "scout_measured_baseline": scout.collect(ROOT),
               "scout_measured_retuned": docking}
    files = {"recorded_groups.json": json.dumps(summary, indent=2, allow_nan=False) + "\n",
             "measured_rows.tex": measured_rows(hover, docking)}
    if args.check:
        for name, expected in files.items():
            if (args.out / name).read_text() != expected:
                raise ValueError(f"{name} differs from the archived inputs")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, contents in files.items():
            (args.out / name).write_text(contents)


if __name__ == "__main__":
    main()
