"""Retest the frozen shared-face campaign under a verified user-affinity profile.

The numerical factory, four-arm pipeline, inputs, timers, acceptance contracts
and reporting rules are reused verbatim. This launcher changes no controller
and claims no exclusive CPU or whole-host allocation. An external owner applies
and restores the reversible reservation; this module only verifies and archives.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

from experiments.shared_face import design
from . import reservation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE_REGISTRATION = HERE.parent / "shared_face/data/registration.json"
BASELINE_CONFIG_PATH = HERE.parent / "shared_face/data/frozen_config.json"
INPUTS = HERE.parent / "shared_face/inputs.json"
FACTORY = "experiments.shared_face.controller:make_controller"
PIPELINE = "experiments.shared_face.pipeline:reproduce"
PROFILE_LABEL = "user-affinity-reserved shared host"
TARGET_CPU, SIBLING_CPU, L3 = 23, 47, "18-23,42-47"
ADDENDUM_PATHS = ("__init__.py", "run.py", "protocol.md", "reservation.py", "user_reservation.py")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def baseline_record():
    record = read(BASELINE_REGISTRATION)
    if (record["factory"] != FACTORY or
            digest(BASELINE_CONFIG_PATH) != record["config_sha256"] or
            read(BASELINE_CONFIG_PATH) != record["config"]):
        raise ValueError("Frozen shared-face registration/configuration changed")
    for name, expected in record["sources"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("Frozen numerical source changed: " + name)
    if digest(INPUTS) != record["inputs_sha256"]:
        raise ValueError("Frozen shared-face inputs changed")
    return record


def reference_configuration():
    return deepcopy(baseline_record()["config"])


def plan():
    baseline = baseline_record()
    inputs = read(INPUTS)
    design.validate_frozen(inputs)
    populations = {}
    for kind in ("confirmation", "immediate", "measured"):
        phases = ("primary",) if kind == "immediate" else design.PHASES
        tasks = [task for phase in phases for task in design.schedule(inputs, kind, phase=phase)]
        populations[kind] = {"episodes": len(tasks), "scheduled_requests": len(tasks) * design.RELEASES,
            "per_mode": {mode: sum(task["mode"] == mode for task in tasks) for mode in design.MODES}}
    return {"schema": 1, "status": "runtime_profile_retest_prepared",
        "measurement_requires_verified_applied_journal": True,
        "numerical_candidate_changes": False, "reused_pipeline": PIPELINE,
        "factory": FACTORY, "config": reference_configuration(),
        "frozen_reference_registration_sha256": digest(BASELINE_REGISTRATION),
        "frozen_reference_config_sha256": digest(BASELINE_CONFIG_PATH),
        "frozen_numerical_sources": baseline["sources"],
        "inputs_sha256": digest(INPUTS), "populations": populations,
        "physical_episodes": sum(row["episodes"] for row in populations.values()),
        "scheduled_requests": sum(row["scheduled_requests"] for row in populations.values()),
        "same_input": {"passes": 6, "observations_per_pass": 144, "pairs_per_route": 864,
            "timed_requests": 2592,
            "complete_bitwise_routes": ["full/current", "prior/current", "source replay"]},
        "arms": {"full": "Frozen shared-face Full on AVX",
                 "paces": "Frozen shared-face PACES on AVX",
                 "previous_paces": "Frozen dispatch PACES on the same AVX runtime",
                 "fixed_refined": "Frozen fixed-horizon SQP on the same AVX runtime"},
        "runtime_profile": {"label": PROFILE_LABEL, "target_cpu": TARGET_CPU,
                            "smt_sibling": SIBLING_CPU, "l3_domain": reservation.cpu_list(L3),
                            "exclusive_verified": False, "hard_isolation": False},
        "role": "Environment retest of an unchanged numerical protocol, not a new algorithm or result"}


def addendum_sources():
    return {str((HERE / name).relative_to(ROOT)): digest(HERE / name) for name in ADDENDUM_PATHS}


def sources_unchanged(sources):
    return all((ROOT / name).is_file() and digest(ROOT / name) == expected
               for name, expected in sources.items())


def fresh_paths(out, generated, profile_out):
    paths = [Path(value).resolve() for value in (out, generated, profile_out)]
    for path in paths:
        if path.exists():
            raise FileExistsError("Use a fresh path: " + str(path))
    if any(a == b or a.is_relative_to(b) or b.is_relative_to(a)
           for i, a in enumerate(paths) for b in paths[i + 1:]):
        raise ValueError("Data, generated libraries and profile evidence require separate fresh trees")
    return paths


def snapshot():
    return reservation.collect(target=TARGET_CPU, sibling=SIBLING_CPU, l3=L3,
        reservation_note="Applied current-user affinity journal; system tasks remain unconstrained",
        affinity_reader=getattr(os, "sched_getaffinity", None))


def verify_applied_journal(journal):
    # The live helper verifies identities/masks and detects unresolved threads;
    # a user statement, idle sample or historical apply_complete is insufficient.
    from . import user_reservation
    value = user_reservation.verify_applied(journal)
    records = user_reservation.read_journal(journal)
    header, complete = records[0], records[-1]
    return value | {"host": header["host"], "applied_census_stable": complete.get("census_stable"),
        "apply_unresolved": complete.get("unresolved"), "reserved_cpus": header["reserved_cpus"],
        "housekeeping_cpus": header["housekeeping_cpus"],
        "application_helper_sha256": header.get("helper_sha256"),
        "verification_helper_sha256": digest(user_reservation.__file__)}


def validate_live_profile(inventory, verification):
    if inventory["inspector"]["sched_affinity"] != {"known": True, "cpus": [TARGET_CPU], "error": None}:
        raise ValueError("Launcher must already be pinned to CPU 23")
    assessment = inventory["assessment"]
    if (assessment["smt_topology_matches_plan"] is not True or
            assessment["l3_topology_matches_plan"] is not True):
        raise ValueError("Observed SMT/L3 topology differs from the registered profile")
    if not verification.get("verified", False):
        raise ValueError("Applied user-affinity reservation failed live verification")
    if (verification.get("applied_census_stable") is not True or
            verification.get("apply_unresolved") != [] or verification.get("outstanding") != []):
        raise ValueError("Incomplete application census or unresolved current-user threads")
    if (verification.get("reserved_cpus") != reservation.cpu_list(L3) or
            verification.get("housekeeping_cpus") != reservation.cpu_list("0-17,24-41")):
        raise ValueError("Applied reservation differs from the declared CPU profile")
    if verification.get("application_helper_sha256") != verification.get("verification_helper_sha256"):
        raise ValueError("Reservation helper changed after application")
    if inventory["host"]["name"] != verification.get("host"):
        raise ValueError("Reservation journal and live inventory belong to different hosts")
    if verification.get("exclusive_verified") is not False or verification.get("hard_isolation") is not False:
        raise ValueError("User-affinity profile cannot claim hard or exclusive isolation")


def numerical_record_matches(path, reference):
    if not Path(path).is_file():
        return False
    try:
        value = read(path)
    except (OSError, ValueError):
        return False
    return all(value.get(key) == reference[key] for key in
               ("factory", "config", "config_sha256", "inputs_sha256", "sources", "mode_configs", "comparison_policy"))


def measure(hop, generated, out, reservation_journal, profile_out=None):
    """Run only after real reservation verification; retain all failed evidence."""
    out = Path(out)
    profile_out = Path(str(out) + "_runtime_profile") if profile_out is None else Path(profile_out)
    out, generated, profile_out = fresh_paths(out, generated, profile_out)
    journal = Path(reservation_journal).resolve()
    if not journal.is_file():
        raise FileNotFoundError("An already-applied reservation journal is required: " + str(journal))
    reference = baseline_record()
    source_map = addendum_sources()
    profile_out.mkdir(parents=True)
    # A separate copy is sealed before measurement. Restore evidence goes to a
    # different file owned by the outer launcher and cannot mutate this copy.
    journal_bytes = journal.read_bytes()
    archived = profile_out / "applied_reservation.jsonl"
    with archived.open("xb") as stream:
        stream.write(journal_bytes)
    try:
        pre = snapshot()
        write(profile_out / "pre_inventory.json", pre)
        pre_check = verify_applied_journal(archived)
        write(profile_out / "pre_verification.json", pre_check)
    except BaseException as exc:
        write(profile_out / "completion.json", {"schema": 1, "finished_utc": now(),
            "status": "preflight_rejected", "pipeline_started": False,
            "error": type(exc).__name__ + ": " + str(exc), "addendum_sha256": None,
            "journal_sha256": digest(archived)})
        raise
    record = {"schema": 1, "created_utc": now(), "runtime_profile": PROFILE_LABEL,
        "exclusive_verified": False, "hard_isolation": False, "numerical_candidate_changes": False,
        "reused_pipeline": PIPELINE, "frozen_reference": plan(), "addendum_sources": source_map,
        "host": pre["host"], "argv": sys.argv,
        "paths": {"hop": str(Path(hop).resolve()), "generated": str(generated), "data": str(out),
                  "original_journal": str(journal)},
        "journal_sha256": digest(archived), "pre_inventory_sha256": digest(profile_out / "pre_inventory.json"),
        "pre_verification_sha256": digest(profile_out / "pre_verification.json"),
        "reservation_owner": "External launcher applies and restores; this wrapper never changes affinity",
        "limitations": ["Root/system daemons, IRQs, kernel work and unrelated users remain possible interferers",
                        "Pre/post inventories and journal checks do not prove uninterrupted exclusivity",
                        "This changes the recorded runtime environment, not the numerical algorithm"]}
    write(profile_out / "addendum.json", record)
    try:
        validate_live_profile(pre, pre_check)
    except Exception as exc:
        write(profile_out / "completion.json", {"schema": 1, "finished_utc": now(),
            "status": "preflight_rejected", "pipeline_started": False,
            "error": type(exc).__name__ + ": " + str(exc), "addendum_sha256": digest(profile_out / "addendum.json")})
        raise
    error = None
    result = None
    try:
        from experiments.shared_face.pipeline import reproduce
        result = reproduce(Path(hop), generated, out)
    except BaseException as exc:
        error = exc
    post_error = None
    post = post_check = None
    try:
        post = snapshot()
        write(profile_out / "post_inventory.json", post)
        post_check = verify_applied_journal(archived)
        write(profile_out / "post_verification.json", post_check)
        validate_live_profile(post, post_check)
    except BaseException as exc:
        post_error = exc
    original_journal_unchanged = journal.is_file() and digest(journal) == digest(archived)
    unchanged = sources_unchanged(source_map) and sources_unchanged(reference["sources"])
    numeric_match = numerical_record_matches(out / "registration.json", reference)
    valid_profile = post_error is None and original_journal_unchanged and unchanged and numeric_match
    status = "completed" if error is None and valid_profile else "pipeline_failed" if error else "profile_invalidated"
    artifacts = {name: digest(profile_out / name) for name in
                 ("post_inventory.json", "post_verification.json") if (profile_out / name).is_file()}
    completed = {"schema": 1, "finished_utc": now(), "status": status, "pipeline_started": True,
        "pipeline_completed": error is None, "runtime_profile_checks_passed": valid_profile,
        "error": None if error is None else type(error).__name__ + ": " + str(error),
        "postflight_error": None if post_error is None else type(post_error).__name__ + ": " + str(post_error),
        "sources_unchanged": unchanged, "original_journal_unchanged": original_journal_unchanged,
        "numerical_registration_matches_frozen_reference": numeric_match,
        "addendum_sha256": digest(profile_out / "addendum.json"), "artifacts": artifacts,
        "numerical_registration_sha256": digest(out / "registration.json") if (out / "registration.json").is_file() else None,
        "exclusive_verified": False, "hard_isolation": False}
    write(profile_out / "completion.json", completed)
    if error is not None:
        raise error
    if not valid_profile:
        raise RuntimeError("Runtime profile did not remain verifiable; all numerical results and failure evidence retained")
    return result


def verify_profile(profile_out, data=None):
    """Offline provenance check; never infer a speedup or retime any request."""
    directory = Path(profile_out)
    addendum = read(directory / "addendum.json")
    completion = read(directory / "completion.json")
    for name, key in (("applied_reservation.jsonl", "journal_sha256"),
                      ("pre_inventory.json", "pre_inventory_sha256"),
                      ("pre_verification.json", "pre_verification_sha256")):
        if digest(directory / name) != addendum[key]:
            raise ValueError("Sealed runtime-profile artifact changed: " + name)
    if digest(directory / "addendum.json") != completion["addendum_sha256"]:
        raise ValueError("Runtime-profile addendum changed")
    if addendum["reused_pipeline"] != PIPELINE or addendum["numerical_candidate_changes"] is not False:
        raise ValueError("Runtime retest does not identify the unchanged pipeline")
    if addendum["addendum_sources"] != addendum_sources():
        raise ValueError("Registered runtime-profile source changed")
    frozen = addendum["frozen_reference"]
    if not sources_unchanged(frozen["frozen_numerical_sources"]):
        raise ValueError("Frozen numerical source changed")
    if frozen != plan():
        raise ValueError("Retest population or frozen reference changed")
    validate_live_profile(read(directory / "pre_inventory.json"), read(directory / "pre_verification.json"))
    from . import user_reservation
    journal = user_reservation.read_journal(directory / "applied_reservation.jsonl")
    reservation_sha = addendum["addendum_sources"][str((HERE / "reservation.py").relative_to(ROOT))]
    helper_sha = addendum["addendum_sources"][str((HERE / "user_reservation.py").relative_to(ROOT))]
    if journal[0].get("helper_sha256") != helper_sha:
        raise ValueError("Application journal differs from registered helper source")
    completed_gates = ("pipeline_started", "pipeline_completed", "runtime_profile_checks_passed",
                       "sources_unchanged", "original_journal_unchanged",
                       "numerical_registration_matches_frozen_reference")
    if completion["status"] != "completed" or not all(completion.get(key) is True for key in completed_gates):
        raise ValueError("Retest did not complete with valid pre/post runtime-profile evidence")
    for name, expected in completion["artifacts"].items():
        if digest(directory / name) != expected:
            raise ValueError("Postmeasurement runtime-profile artifact changed: " + name)
    if set(completion["artifacts"]) != {"post_inventory.json", "post_verification.json"}:
        raise ValueError("Complete postmeasurement profile evidence is required")
    validate_live_profile(read(directory / "post_inventory.json"), read(directory / "post_verification.json"))
    for phase in ("pre", "post"):
        inventory = read(directory / (phase + "_inventory.json"))
        verification = read(directory / (phase + "_verification.json"))
        if (inventory.get("helper_sha256") != reservation_sha or
                verification.get("verification_helper_sha256") != helper_sha or
                verification.get("journal_sha256") != addendum["journal_sha256"]):
            raise ValueError("Observed profile helper/journal provenance changed")
    data = Path(addendum["paths"]["data"]) if data is None else Path(data)
    if (digest(data / "registration.json") != completion["numerical_registration_sha256"] or
            not numerical_record_matches(data / "registration.json", baseline_record())):
        raise ValueError("Formal numerical registration differs from the sealed retest")
    return {"schema": 1, "verified": True, "runtime_profile": PROFILE_LABEL,
            "exclusive_verified": False, "hard_isolation": False, "numerical_candidate_changes": False,
            "addendum_sha256": digest(directory / "addendum.json"),
            "completion_sha256": digest(directory / "completion.json"),
            "scope": "Runtime-profile provenance only; use the original numerical replay and report checks separately"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("plan")
    prepare.add_argument("--out", type=Path)
    launch = commands.add_parser("measure")
    launch.add_argument("--hop", required=True, type=Path)
    launch.add_argument("--generated", required=True, type=Path)
    launch.add_argument("--out", required=True, type=Path)
    launch.add_argument("--profile-out", type=Path)
    launch.add_argument("--reservation-journal", required=True, type=Path)
    audit = commands.add_parser("verify-profile")
    audit.add_argument("--profile-out", required=True, type=Path)
    audit.add_argument("--data", type=Path)
    audit.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "measure":
        measure(args.hop, args.generated, args.out, args.reservation_journal, args.profile_out)
        return
    value = plan() if args.action == "plan" else verify_profile(args.profile_out, args.data)
    if args.out is None:
        print(json.dumps(value, indent=2, allow_nan=False))
    else:
        write(args.out, value)


if __name__ == "__main__":
    main()
