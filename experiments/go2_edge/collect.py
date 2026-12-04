"""List and run the prospective motor-inhibited Go2 campaign on the companion computer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"


def schedule():
    registered = json.loads(PROTOCOL.read_text())
    rows = []
    for case in registered["cases"]:
        for method in case["order"]:
            ordinal = len(rows) + 1
            rows.append(dict(run_id=f"go2_{ordinal:02d}_{case['case_id']}_{method}",
                             platform="go2", trial_idx=ordinal, condition=case["case_id"], case_id=case["case_id"],
                             method=method, offset=case["offset"]))
    return rows


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    directory = args.out.resolve()
    kit = HERE.parents[1]
    specs = schedule()
    (directory / "protocol.json").write_bytes(PROTOCOL.read_bytes())
    manifest = dict(protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), design=specs,
                    clock="CLOCK_MONOTONIC", started_monotonic_ns=time.monotonic_ns(),
                    model=str(args.model.resolve()), physics_cpu=args.physics_cpu, planner_cpu=args.planner_cpu,
                    motor_output_enabled=False, trials=[])
    manifest_path = directory / "campaign.json"
    def save():
        temp = directory/"campaign.tmp"
        temp.write_text(json.dumps(manifest, indent=2)+"\n")
        temp.replace(manifest_path)
    save()
    for row in specs:
        folder = directory/row["run_id"]
        dx, dy, yaw = row["offset"]
        command = [sys.executable, "-B", "-m", "experiments.go2_edge.course_run",
                   "--model", str(args.model.resolve()), "--case-id", row["case_id"],
                   "--method", row["method"], "--offset-world-x", str(dx), "--offset-world-y", str(dy),
                   "--offset-yaw", str(yaw), "--out", str(folder), "--duration-s", "35",
                   "--budget-ms","50","--control-ms","5"]
        for flag, cpu in (("--physics-cpu", args.physics_cpu), ("--planner-cpu", args.planner_cpu)):
            if cpu is not None:
                command.extend([flag, str(cpu)])
        record = dict(**row, start_monotonic_ns=time.monotonic_ns())
        manifest["trials"].append(record)
        save()
        with (directory/(row["run_id"]+".log")).open("x") as log:
            result = subprocess.run(command, cwd=kit, stdout=log, stderr=subprocess.STDOUT)
        record.update(end_monotonic_ns=time.monotonic_ns(), returncode=result.returncode,
                      has_trial=(folder/"trial.json").is_file())
        save()
        print(row["run_id"], "rc", result.returncode, "trial", record["has_trial"], flush=True)
    manifest["completed_monotonic_ns"] = time.monotonic_ns()
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("schedule")
    cmd = commands.add_parser("run")
    cmd.add_argument("--model", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True, help="Entirely new campaign directory")
    cmd.add_argument("--physics-cpu", type=int)
    cmd.add_argument("--planner-cpu", type=int)
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    else:
        rows = schedule()
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
