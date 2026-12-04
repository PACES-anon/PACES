"""Re-enumerate all horizons on the observations actually submitted to PACES in delayed execution."""
import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.piper_transfer import planner
from experiments.piper_transfer.audit import OBJECTIVE_ATOL, TORQUE_ATOL, compare
from experiments.piper_transfer.delayed import check_hashes, load_log
from experiments.piper_transfer.run import digest, save_json

from .benchmark_env import check_queue
from .frozen import fingerprint, inputs_from


def audit(folder):
    check_hashes(folder)
    schedule = json.loads((folder / "schedule.json").read_text())
    episodes = []
    for entry in schedule:
        if entry["method"] != "paces":
            continue
        path = folder / entry["directory"]
        check_hashes(path)
        releases = load_log(path)
        statuses = Counter(r["status"] for r in releases)
        solved = exact = rows = full_candidates = paces_candidates = 0
        objective_err = torque_err = 0.
        for record in releases:
            if record["status"] == "busy":
                continue
            label = f"{path.name} at tick {record['tick']}"
            inputs = inputs_from(record)
            plan = planner.scan(**inputs)
            check_queue(plan, inputs)
            if record["error"] is not None or plan.horizon != record["horizon"]:
                raise ValueError(f"{label}: PACES did not return the full-scan horizon")
            objective_err = max(objective_err, compare(f"{label} objective", plan.objective,
                                                      record["objective"], atol=OBJECTIVE_ATOL))
            torque_err = max(torque_err, compare(f"{label} complete N x 6 torque", plan.commands,
                                                 record["commands"], atol=TORQUE_ATOL))
            solved += 1
            exact += fingerprint(plan.horizon, plan.objective, plan.commands) == fingerprint(
                record["horizon"], record["objective"], record["commands"])
            rows += plan.horizon
            full_candidates += len(plan.candidates)
            paces_candidates += record["candidate_solves"]
        episodes.append(dict(directory=path.name, budget_ms=entry["budget_ms"], scheduled=len(releases),
                             statuses=dict(statuses), verified_full_scans=solved, bitwise_matches=exact,
                             verified_joint_torques=rows * planner.JOINTS, full_candidates=full_candidates,
                             paces_candidates=paces_candidates, max_abs_objective_error=objective_err,
                             max_abs_torque_error_nm=torque_err))
    if not episodes:
        raise ValueError("No delayed PACES episodes found")
    sums = ("scheduled", "verified_full_scans", "bitwise_matches", "verified_joint_torques",
            "full_candidates", "paces_candidates")
    return dict(manifest_sha256=digest(folder / "sha256.json"), audited_method="paces",
                absolute_tolerances=dict(objective=OBJECTIVE_ATOL, torque_nm=TORQUE_ATOL),
                **{k: sum(e[k] for e in episodes) for k in sums},
                max_abs_objective_error=max(e["max_abs_objective_error"] for e in episodes),
                max_abs_torque_error_nm=max(e["max_abs_torque_error_nm"] for e in episodes), episodes=episodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="measured-delay campaign directory")
    parser.add_argument("--out", type=Path, help="write verification JSON")
    args = parser.parse_args()
    report = audit(args.data)
    if args.out:
        save_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
