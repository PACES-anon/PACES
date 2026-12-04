"""Untimed full-request and full-physics verification for the rental Scout N=10 campaign."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

from scripts import scout_actuation_audit as numerical
from scripts import scout_actuation_verify as physical
from scripts import scout_fixed_audit_parallel as original
from experiments.scout_fixed_mpc import design
from experiments.scout_actuation import report as metrics
from experiments.scout_execution_guard import report as guard_metrics

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "experiments/scout_fixed_mpc/inputs.json"
MODEL_KEY = ROOT / "experiments/scout_fixed_mpc/registration.json"
SELECTION = ROOT / "experiments/task_value/data/guard_selection/selection.json"
RAW = "episodes.jsonl.gz"
PROTOCOL = "protocol.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
        return checksum.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(data):
    with gzip.open(data / RAW, "rt") as stream:
        return [json.loads(line) for line in stream]


def case_map():
    cases = sorted(read(DESIGN)["cases"], key=lambda c: c["case_id"])
    result = {c["case_id"]: c for c in cases if c["split"] == "test"}
    require(len(result) == 48 and sorted(Counter(c["stratum"] for c in result.values()).values()) == [4] * 12,
            "Expected four test starts in each registered stratum")
    return result


def lineage(data):
    meta = read(data / PROTOCOL)
    selected = read(SELECTION)["selected_horizon"]
    guard_registration = ROOT / "experiments/scout_execution_guard/registration.json"
    guard = read(guard_registration)
    registration = Path(__file__).with_name("protocol.json")
    require(meta["archive_sha256"] == digest(data / RAW) and selected == meta["fixed_horizon"] == 10
            and meta["phase"] == "measured" and meta["smoke"] is False and meta["episodes"] == 576
            and meta["registration_sha256"] == digest(registration)
            and meta["fixed_selection_sha256"] == digest(SELECTION)
            and meta["guard_registration_sha256"] == digest(guard_registration)
            and meta["model_manifest"] == guard["guard_model_manifest"]
            and meta["guard_configuration"] == guard["guard_configuration"],
            "Expected a complete registered 576-episode N=10 timing run")
    for name, expected in read(registration)["source_sha256"].items():
        require(digest(ROOT / name) == expected, f"Frozen source changed: {name}")
    return dict(raw_sha256=meta["archive_sha256"], protocol_sha256=digest(data / PROTOCOL),
                selection_sha256=digest(SELECTION), design_sha256=digest(DESIGN),
                verifier_sha256=digest(Path(__file__)), numerical_verifier_sha256=digest(Path(numerical.__file__)),
                physical_verifier_sha256=digest(Path(physical.__file__)),
                original_verifier_sha256=digest(Path(original.__file__)))


def validate_order(rows):
    schedule = design.schedule(design.load_design(DESIGN), "measured", read(SELECTION))
    for index, (row, expected) in enumerate(zip(rows, schedule, strict=True)):
        observed = {key: row[key] for key in expected}
        require(observed == expected and row["phase"] == "measured" and row["interface"] == "feedback",
                f"Episode {index} differs from the registered counterbalanced order")


def shard_path(proof, index):
    return proof / "episodes" / f"{index:04d}.json.gz"


def start_worker(model, runtime, manifest):
    # Set in parent before spawning, before NumPy or the solver is imported.
    import numpy as np
    from experiments.scout_fixed_mpc import backend
    from experiments.scout_execution_guard import run as guard
    global _worker
    original._runtime_equal(guard.runtime(), runtime)
    probe = physical.attributed_probe_type(guard.AUDIT_PROBE)(model)
    require(probe.manifest == manifest, "Verification model differs from the measured plant")
    template = backend.make_template()
    controllers = {m: backend.Controller(template, m, 10 if m == "fixed" else None) for m in backend.METHODS}
    _worker = (np, backend, guard, probe, template, controllers)


def audit_episode(task):
    job, case, destination = task
    np, backend, guard, probe, template, controllers = _worker
    recovered = physical.replay_record(job, probe, template, case, guard.episode)
    jobs, skipped = numerical.make_jobs([job["row"]])
    records = [numerical.audit_record(req, template, 10, controllers, backend, np) for req in jobs]
    record = dict(physics=recovered, requests=records, skipped=skipped)
    temporary = destination.with_suffix(".tmp")
    with gzip.open(temporary, "wb", compresslevel=3) as stream:
        stream.write(original.encoded(record))
    temporary.replace(destination)
    require(recovered["passed"] and all(row["passed"] for row in records),
            f"Replay mismatch; diagnostic retained in {destination}")
    return job["index"]


def audit(args):
    from experiments.task_value_measured import runner
    from experiments.scout_execution_guard import run as guard
    frozen, meta, rows = runner.load_archive(args.data)
    require(1 <= args.workers <= len(rows), "Invalid worker count")
    original._runtime_equal(guard.runtime(), meta["runtime_before"])
    original._runtime_equal(meta["runtime_after"], meta["runtime_before"])
    cases = {c["case_id"]: c for c in frozen["cases"]}
    jobs = physical.make_jobs(rows, physical.GUARD_STUDY)
    evidence = lineage(args.data)
    args.proof.mkdir(exist_ok=True, parents=True)
    (args.proof / "episodes").mkdir(exist_ok=True)
    manifest = args.proof / "lineage.json"
    if manifest.exists():
        require(evidence == read(manifest), "Cannot resume a proof from different evidence")
    else:
        original.save_new(manifest, evidence)
    tasks = [(j, cases[j["key"]["case_id"]], shard_path(args.proof, j["index"])) for j in jobs]
    pending = [task for task in tasks if not task[2].exists()]
    if pending:
        for name in original.THREAD_VARIABLES:
            os.environ[name] = "1"
        # Validate imports, native runtime and model before allocating any workers.
        start_worker(args.model, meta["runtime_before"], meta["model_manifest"])
        with mp.get_context("spawn").Pool(args.workers, initializer=start_worker,
                initargs=(args.model, meta["runtime_before"], meta["model_manifest"])) as pool:
            for i, _ in enumerate(pool.imap_unordered(audit_episode, pending), 1):
                if i % 24 == 0 or i == len(pending):
                    print(f"Verified {i}/{len(pending)} pending episodes", flush=True)
    require(evidence == lineage(args.data), "Evidence changed during verification")
    # The summary command independently reopens every checkpoint, including resumed ones.


def verify_checkpoints(data, proof, rows):
    evidence = lineage(data)
    require(read(proof / "lineage.json") == evidence, "Verification lineage differs")
    validate_order(rows)
    jobs = physical.make_jobs(rows, physical.GUARD_STUDY)
    expected = [shard_path(proof, j["index"]) for j in jobs]
    require(set((proof / "episodes").glob("*.json.gz")) == set(expected), "Incomplete replay file census")
    groups, counts, hashes = {}, Counter(), {}
    no_input = Counter()
    distinct_count = 0
    observation_error = 0.
    model_key = read(MODEL_KEY)["model_key"]
    for job, path in zip(jobs, expected, strict=True):
        with gzip.open(path, "rb") as stream:
            record = json.load(stream)
        hashes[path.name] = digest(path)
        replay = record["physics"]
        physical.validate_record(job, replay)
        require(replay["passed"], f"Failed physical replay at {job['key']}")
        physical.accumulate_attribution(groups, job, replay)
        observation_error = max(observation_error, replay["maximum_observation_error"])
        requests, skipped = numerical.make_jobs([job["row"]])
        require(record["skipped"] == skipped, "Skipped numerical request census differs")
        for item in skipped:
            status = item["status"]
            if status != "busy":
                plan = job["row"]["plans"][item["key"]["cycle"]]
                require(isinstance(plan.get("error"), str) and isinstance(plan.get("error_type"), str),
                        "A dispatched request without a numerical input must retain its guidance failure")
            no_input[status] += 1
        for request, result in zip(requests, record["requests"], strict=True):
            numerical.validate_record(request, result, 10, model_key)
            require(result["passed"], f"Failed QP replay at {request['key']}")
            counts[result["status"]] += 1
            if result["status"] == "matched_plans":
                for a, b in (("full", "paces"), ("fixed", "fixed_reference")):
                    require(all(result[a][k] == result[b][k] for k in ("T","J","queue")),
                            "Selected horizon, objective or a full command queue differs")
                    require(len(result[a]["queue"]) == result[a]["T"] and
                            all(len(u) == 2 for u in result[a]["queue"]), "Incomplete wheel-control queue")
                curve = {int(k): score for k, score in result["full_candidate_costs"].items()}
                require(set(curve) == set(design.HORIZONS), "Incomplete exhaustive score curve")
                winner = min(curve, key=lambda n: (curve[n], n))
                require(result["full"]["T"] == winner and result["full"]["J"] == curve[winner]
                        and result["fixed"]["T"] == 10 and result["fixed"]["J"] == curve[10],
                        "Returned horizons or objectives differ from the exhaustive per-horizon scores")
                distinct_count += int(winner != 10)
    for g in groups.values():
        g["complete_attribution"] = g["failed_episodes"] == 0
    replay = dict(passed=True, failures=[], episodes=len(jobs), archive_sha256=evidence["raw_sha256"],
                  maximum_observation_error=observation_error, attribution_groups=list(groups.values()))
    metrics.validate_physics_proof(rows, replay, evidence["raw_sha256"], require_cache=True)
    guard_metrics.validate_guard_proof(rows, replay)
    scheduled = sum(row["scheduled_releases"] for row in rows)
    attempted = sum(plan["status"] != "busy" for row in rows for plan in row["plans"])
    require(scheduled == sum(counts.values()) + sum(no_input.values()) and
            attempted == scheduled - no_input["busy"], "Request/release audit denominator differs")
    return dict(request_status=dict(counts), audited_requests=sum(counts.values()),
                scheduled_releases=scheduled, attempted_requests=attempted,
                busy_releases=no_input["busy"], skipped_releases=sum(no_input.values()),
                dispatched_without_numerical_input=attempted-sum(counts.values()), no_input_status=dict(no_input),
                selected_horizon_differs_from_10=distinct_count, physics_episodes=len(rows),
                physics_ticks=sum(r["physics_ticks"] for r in rows), maximum_observation_error=observation_error,
                sampled_violation_attribution=replay["attribution_groups"], checkpoints_sha256=hashes, **evidence)


def summarize(rows, fixed_horizon):
    from itertools import product
    import numpy as np
    from experiments.task_value.scout import BUDGETS, ORDERS, METHODS, DRAWS, SEED, paired

    cases = case_map()
    strata = np.array([c["stratum"] for c in cases.values()])
    rng = np.random.default_rng(SEED)
    resamples = np.concatenate([rng.choice(np.flatnonzero(strata == level), size=(DRAWS, 4))
                                for level in sorted(set(strata))], axis=1)
    by_key = {(r["case_id"], r["order"], r["budget_ms"], r["method"]): r for r in rows}
    require(len(rows) == len(by_key) and set(by_key) == set(product(cases, ORDERS, BUDGETS, METHODS)),
            "Missing, repeated or unexpected case/order/budget/method")
    output = []
    for order, budget in product(ORDERS, BUDGETS):
        episodes, methods = {}, {}
        for method in METHODS:
            items = []
            for case_id, case in cases.items():
                row = by_key[case_id, order, budget, method]
                require(row["phase"] == "measured" and row["split"] == "test" and row["interface"] == "feedback"
                        and row["completed"] and row["horizon"] == (fixed_horizon if method == "fixed" else None),
                        "Changed method, executor, split or incomplete physical episode")
                item = metrics.episode_summary(row, case)
                episodes[case_id, method] = item[0]
                items.append(item)
            stats = metrics.group_summary(items)
            methods[method] = dict(
                p95_ms=stats["service_p95_ms"], settle_s=stats["mean_restricted_settle_s"],
                cost=stats["mean_execution_cost"], scheduled=stats["scheduled_releases"],
                **{k:stats[k] for k in ("successes", "episodes", "on_time", "late", "busy", "error", "unfinished",
                    "attempted_requests", "unreleased", "control_calls_over_2ms", "control_skipped",
                    "modeled_delivery_p95_ms", "completed_modeled_delivery_p95_ms", "modeled_delivery_censored_requests",
                    *(kind+"_violation_ticks" for kind in metrics.VIOLATIONS),
                    *(kind+"_violation_episodes" for kind in metrics.VIOLATIONS), *metrics.EXCESSES)})
        effects = paired(episodes, cases, resamples)
        delta = np.array([episodes[i,"paces"]["restricted_settle_s"] - episodes[i,"fixed"]["restricted_settle_s"]
                          for i in cases])
        bounds = np.percentile(delta[resamples].mean(axis=1), [2.5,97.5])
        output.append(dict(order=order, budget_ms=budget, methods=methods, **effects,
                           settle_vs_fixed_delta_s_ci95=[float(delta.mean()), *bounds.tolist()]))
    return output


def summary(args):
    rows = read_rows(args.data)
    proof = verify_checkpoints(args.data, args.proof, rows)
    meta = read(args.data / PROTOCOL)
    result = dict(groups=summarize(rows, meta["fixed_horizon"]), fixed_horizon=meta["fixed_horizon"],
                  distinct_test_starts=48,
                  host="GPUFree rental instance", shared_host=meta["shared_host"],
                  exclusive_timing=meta["exclusive_timing"], protocol=meta,
                  same_input_requests=proof["audited_requests"], verification=proof,
                  timing_scope="P95 is observed planner plus reference service. Plan installation and missed releases use the sampled preemptive scheduler. Each order/budget reuses the same 48 starts.",
                  uncertainty="Percent changes are 100 * (PACES mean / fixed mean - 1) for the common eight-second cost and restricted settling. The absolute settling change is the mean paired difference in seconds. The 95% percentile intervals use 2,000 paired whole-start bootstrap draws within 12 strata, four starts per stratum, seed 20261119. Failures contribute eight seconds to restricted settling and retain their recorded execution cost.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.check:
        require(json.loads(payload) == read(args.out), "Stored summary differs from raw records and replay")
    else:
        args.out.write_text(payload)
    print(f"{proof['physics_episodes']} verified episodes, {proof['audited_requests']} audited inputs, "
          f"{len(result['groups'])} paired groups.")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    audit_cmd = sub.add_parser("audit")
    audit_cmd.add_argument("--model", type=Path, required=True)
    audit_cmd.add_argument("--workers", type=int, default=4)
    summary_cmd = sub.add_parser("summary")
    summary_cmd.add_argument("--out", type=Path, required=True)
    summary_cmd.add_argument("--check", action="store_true", help="recompute and compare to the saved summary")
    for cmd in (audit_cmd, summary_cmd):
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--proof", type=Path, required=True)
    args = parser.parse_args()
    (audit if args.action == "audit" else summary)(args)


if __name__ == "__main__":
    main()
