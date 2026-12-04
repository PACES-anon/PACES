"""Run both closed-loop simulations and compare PACES against their full scans."""
import argparse
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
sys.path.insert(0, str(ROOT))
from experiments.inclined_flight.run import HOP_COMMIT

HOP_URL = "https://github.com/rap-lab-org/public_HOP_horizon_optimal_tutorial.git"
FLIGHT = "inclined_flight"
SCOUT = "scout_return_course"
PAIR_ATOL = 1e-9


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checked_run(command, **kwargs):
    subprocess.run(command, cwd=ROOT, check=True, **kwargs)


def python_run(script, *args, log):
    # -E retains the simulation's assertion checks even if PYTHONOPTIMIZE is set.
    with log.open("w") as stream:
        try:
            checked_run([sys.executable, "-E", "-B", script, *args], stdout=stream,
                        stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as exc:
            tail = "\n".join(log.read_text().splitlines()[-12:])
            raise RuntimeError(f"{script.name} failed (details: {log})\n{tail}") from exc


def cache_dependency(cache, name, prepare):
    dest = cache / name
    if not dest.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as tmp:
            prepared = Path(tmp) / name
            prepare(prepared)
            try:
                prepared.rename(dest)
            except OSError:
                if not dest.is_dir():  # Another run may have just published the same pin.
                    raise
    return dest


def fetch_hop(path):
    checked_run(["git", "init", "-q", path])
    checked_run(["git", "-C", path, "fetch", "-q", "--depth=1", HOP_URL, HOP_COMMIT])
    checked_run(["git", "-C", path, "checkout", "-q", "--detach", "FETCH_HEAD"])


def prepare_scout(path):
    path.mkdir()
    python_run(EXPERIMENTS / "scout_mujoco/model/prepare.py",
               "--source", path / "source", "--out", path / "plant", log=path / "prepare.log")


def project_revision():
    """An exported source archive may have no repository metadata."""
    command = ["git", "-C", ROOT]
    top = subprocess.run([*command, "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode or Path(top.stdout.strip()).resolve() != ROOT:
        return {"commit": None, "tracked_dirty": None}
    commit = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(
        [*command, "status", "--porcelain", "--untracked-files=no"], text=True
    )
    return {"commit": commit, "tracked_dirty": bool(changes)}


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def columns(rows, names):
    values = np.asarray([[float(row[name]) for name in names] for row in rows])
    check(np.isfinite(values).all(), f"Nonfinite value in {names}")
    return values


def release_records(directory, slug, flight):
    """Return (timestamp, selected integer horizon, counted stage Jacobian pairs)."""
    if flight:
        logs = read_json(directory / f"{slug}_releases.json")
        for row in logs:
            check(sum(row["scanned"]) == row["jacobians_formed"], "Unaccounted flight Jacobians")
        return [(row["release_s"], row["T"], row["jacobians_formed"]) for row in logs]
    return [(float(row["time_s"]), int(row["selected_T"]), int(row["scanned"]))
            for row in read_csv(directory / f"{slug}_queries.csv")]


def tracking(directory, slug, axes, lap_end):
    poses = read_csv(directory / f"{slug}.csv")
    times = columns(poses, ["time_s"])[:, 0]
    xyz = columns(poses, axes)
    reference = columns(poses, ["ref_" + axis for axis in axes])
    position_error = np.linalg.norm(xyz - reference, axis=1)
    lap_index = np.flatnonzero(np.isclose(times, lap_end, atol=1e-9, rtol=0))
    check(len(lap_index) == 1, "Missing lap-end observation")
    return poses, {
        "rms_cm": float(100 * np.sqrt(np.mean(position_error ** 2))),
        "lap_end_cm": float(100 * position_error[lap_index[0]]),
        "terminal_cm": float(100 * position_error[-1]),
    }


def compare(directory, slug, baseline):
    flight = directory.name == FLIGHT
    summary = read_json(directory / "summary.json")
    axes = ["x", "y", "z"] if flight else ["x", "y"]
    lap = summary["reference_duration_s"] if flight else summary["results"]["full"]["lap_time_s"]
    paired = release_records(directory, "prefix", flight)
    full = release_records(directory, slug, flight)
    check([r[0] for r in paired] == [r[0] for r in full], "Unpaired release clocks")
    matches = sum(a[1] == b[1] for a, b in zip(paired, full))
    prefix_work, full_work = sum(r[2] for r in paired), sum(r[2] for r in full)
    check(full_work > 0, "Invalid full-scan work count")
    prefix_poses, prefix_error = tracking(directory, "prefix", axes, lap)
    full_poses, full_error = tracking(directory, slug, axes, lap)
    pose_times = columns(prefix_poses, ["time_s"])[:, 0]
    np.testing.assert_array_equal(pose_times, columns(full_poses, ["time_s"])[:, 0])
    period = summary["release_period_s"] if flight else summary["release_s"]
    expected_clock = np.arange(round(pose_times[-1] / period)) * period
    np.testing.assert_allclose([r[0] for r in full], expected_clock, atol=1e-9, rtol=0)
    if flight:
        state_fields = "x y z vx vy vz roll pitch yaw p q r".split()
        controls = ["u0", "u1", "u2", "u3"]
        prefix_inputs, full_inputs = prefix_poses[:-1], full_poses[:-1]
    else:
        # All observed chassis and wheel components, in their original physical units.
        state_fields = [k for k in prefix_poses[0] if k != "time_s" and not k.startswith("ref_")]
        controls = ["left_command_m_s", "right_command_m_s"]
        prefix_inputs = read_csv(directory / "prefix_queries.csv")
        full_inputs = read_csv(directory / f"{slug}_queries.csv")
    state_diff = np.abs(columns(prefix_poses, state_fields) - columns(full_poses, state_fields))
    command_diff = np.abs(columns(prefix_inputs, controls) - columns(full_inputs, controls))
    return {
        "experiment": directory.name, "baseline": baseline, "matched_horizons": matches,
        "releases": len(full), "full_jacobian_pairs": full_work, "paces_jacobian_pairs": prefix_work,
        "jacobian_saving_pct": 100 * (1 - prefix_work / full_work),
        **{f"full_{key}": value for key, value in full_error.items()},
        **{f"paces_{key}": value for key, value in prefix_error.items()},
        "max_state_component_difference": float(np.max(state_diff)),
        "max_command_component_difference": float(np.max(command_diff)),
    }


def audit_certificate(directory):
    flight = directory.name == FLIGHT
    summary = read_json(directory / "summary.json")
    if flight:
        local = summary["selected_certificate"]
        release, chosen, stopped = local["release_s"], local["T"], local["K"]
        time_key, value_key = "t", "endpoint_cost"
        oracle_residual = local["max_backward_value_residual"]
    else:
        release, chosen, stopped = (summary[k] for k in ("audit_release_s", "audit_selected_T", "audit_scanned"))
        time_key, value_key = "steps", "candidate_cost"
    curve = read_csv(directory / "certificate.csv")
    times, costs, bounds, incumbents = columns(curve, [time_key, value_key, "future_lower_bound", "incumbent"]).T
    if not flight:
        oracle_residual = float(np.max(np.abs(costs - columns(curve, ["rollout_cost"])[:, 0])))
    np.testing.assert_array_equal(times, np.arange(summary["horizon_min"], summary["horizon_cap"] + 1))
    np.testing.assert_allclose(incumbents, np.minimum.accumulate(costs), atol=1e-9, rtol=0)
    stop_index = stopped - summary["horizon_min"]
    check(summary["horizon_min"] <= chosen <= stopped < summary["horizon_cap"], "Invalid early stop")
    check(chosen == times[np.argmin(costs)] and oracle_residual <= 1e-9, "Independent local cost check failed")
    margin = bounds[stop_index] - incumbents[stop_index]
    check(margin > 0 and bounds[stop_index] <= min(costs[stop_index + 1:]) + 1e-9,
          "Stopping bound inconsistent with exhaustive costs")
    return dict(release_s=release, selected_steps=chosen, scanned_steps=stopped,
                candidate_costs_checked=len(curve), stop_bound_minus_incumbent=float(margin),
                max_backward_rollout_residual=oracle_residual)


def print_metrics(rows):
    print("\nComparison                        Horizons     Full -> PACES     Saved    RMS (cm)*   Final (cm)*")
    for r in rows:
        print(f"{r['experiment'] + ' / ' + r['baseline']:<34}"
              f"{str(r['matched_horizons']) + '/' + str(r['releases']):<10}"
              f"{r['full_jacobian_pairs']:>6} -> {r['paces_jacobian_pairs']:<6}  "
              f"{r['jacobian_saving_pct']:>5.2f}%   {r['paces_rms_cm']:>7.3f}      {r['paces_terminal_cm']:>7.4f}")
    print("* PACES position errors, including terminal hold. Both arms are in metrics.csv.")
    print("Largest paired component differences (state / applied command):")
    for row in rows:
        print(f"  {row['experiment']} vs {row['baseline']}: "
              f"{row['max_state_component_difference']:.3g} / {row['max_command_component_difference']:.3g}")
    print("Saved counts stage Jacobian pairs. Both simulations install commands at their scheduled releases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rerun/reviewer",
                        help="new output directory; choose a new name for each run")
    parser.add_argument("--cache", type=Path, default=ROOT / "build/reviewer-dependencies",
                        help="reusable upstream dependency cache")
    parser.add_argument("--hop", type=Path, help="use an existing clean pinned HOP checkout")
    parser.add_argument("--model", type=Path, help="use a prepared official Scout model directory")
    args = parser.parse_args()
    out, cache = args.out.resolve(), args.cache.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"{out} is not empty; use a new --out directory")
    # Run physics with single-threaded numerical libraries on all platforms.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    print("Checking pinned HOP sources and Scout Mini assets ...", flush=True)
    hop = args.hop.resolve() if args.hop else cache_dependency(cache, "hop", fetch_hop)
    revision = subprocess.check_output(["git", "-C", hop, "rev-parse", "HEAD"], text=True).strip()
    check(revision == HOP_COMMIT, f"Expected HOP {HOP_COMMIT}, found {revision}")
    dirty = subprocess.check_output(["git", "-C", hop, "status", "--porcelain", "--untracked-files=no"], text=True)
    check(not dirty, "The pinned HOP checkout has modified tracked sources")
    model = args.model.resolve() if args.model else cache_dependency(cache, "scout", prepare_scout) / "plant"
    out.mkdir(parents=True, exist_ok=True)
    for task, flag, path in [(FLIGHT, "--hop", hop), (SCOUT, "--model", model)]:
        print(f"Simulating {task} ...", flush=True)
        task_dir = out / task
        task_dir.mkdir()
        python_run(EXPERIMENTS / task / "run.py", flag, path, "--out", task_dir, log=task_dir / "run.log")

    rows = [compare(out / FLIGHT, "hop", "Full HOP"), compare(out / FLIGHT, "full", "Full QR"),
            compare(out / SCOUT, "full", "Full QR")]
    certificates = {task: audit_certificate(out / task) for task in (FLIGHT, SCOUT)}
    ground = read_json(out / SCOUT / "summary.json")
    checks = {
        "all_horizons_match": all(row["matched_horizons"] == row["releases"] > 0 for row in rows),
        "fewer_jacobians": all(row["jacobian_saving_pct"] > 0 for row in rows),
        "paired_state_and_command_tolerance": all(max(row["max_state_component_difference"],
            row["max_command_component_difference"]) <= PAIR_ATOL for row in rows),
        "both_scout_runs_docked": all(arm["docked"] for arm in ground["results"].values()),
    }
    report = {
        "paces_repository": project_revision(),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {k: version(k) for k in ("numpy", "scipy", "mujoco")},
        "hop_commit": revision, "scout_source_commit": ground["model_source_commit"],
        "scout_mjcf_sha256": ground["model_sha256"], "pair_abs_tolerance": PAIR_ATOL,
        "comparisons": rows, "certificates": certificates, "checks": checks,
        "scout_docking": {arm: {key: values[key] for key in
                           ("docked", "final_heading_error_rad", "final_speed_m_s", "final_abs_yaw_rate_rad_s")}
                          for arm, values in ground["results"].items()},
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print_metrics(rows)
    print(f"Metrics and simulation traces: {out}")
    check(all(checks.values()), f"Checks failed: {checks}")


if __name__ == "__main__":
    main()
