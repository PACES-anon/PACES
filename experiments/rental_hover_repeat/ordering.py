"""Repeat the registered cold-ordering intervention on a single rented container."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import FunctionType

from experiments.runtime_allocation import native_batch_report
from experiments.runtime_allocation.native_batch import run as original


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCOPE = ("Four retained quadrotor starts on one rented container; physical core, SMT sibling "
         "and host exclusivity unverified. Each worker is pinned to the registered logical CPU.")
# Canonical fingerprints from the completed four-start intervention in 500f8f6.
FINGERPRINTS = {
    "sources": "f02943e2e219ee68bd9344dc55a9379e36174ac3ba204d5351b933ab52fc250a",
    "factory": "0dace69f65c54fa5eb890c40e7fef368aae892226048e0c62a13c6a17ae97b76",
    "config": "c352b2071f803d890c9e6e49c1c5c9695ce182daddf8b1d6ba7d72376bee1142",
    "schedules": "23bd0ffb3b6f3c0a5119598cadae723e014e39021031a962b91ba6d2c0fd9953",
}
REPORT_SHA256 = "0e6610eeb3d18d3a9e21760ff03f6c0157833833769f6e495569ebb52f79ae6d"


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


# ast.dump defaults differ in 3.12 and 3.13. Preserve both the native
# registration and a representation that retains every named syntax field.
RAW_AST_313 = "5f3fb7a7c04e6613339769059ed211642223bd7a3e89aa0f71e00d9ff9e2be34"
RAW_AST_312 = "08f807162845857d427bbdd1dfcc94f56ae74dbbda5d6612e30344e41a98a3eb"
SEMANTIC_AST = "00e13571d823882ee7b423413cba940086eeb73b360f17841d802939c88e1655"


def syntax_fields(node):
    if isinstance(node, ast.AST):
        return [type(node).__name__, [[key, syntax_fields(value)] for key, value in ast.iter_fields(node)]]
    if isinstance(node, list):
        return [syntax_fields(value) for value in node]
    return node


def check_search_tree():
    factory = original.factory
    path = Path(factory.frozen.__file__)
    native = factory.binding()["private_search_ast_sha256"]
    if original.digest(path) != factory.bootstrap.EXPECTED_SEARCH or native != hashlib.sha256(
            ast.dump(factory._SOURCE).encode()).hexdigest():
        raise ValueError("Frozen search or native AST registration differs")
    text = path.read_text()
    search = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "search")
    expected = ast.get_source_segment(text, search)
    edits = (
        ("if frontloaded_cold:", "if False:"),
        ('"enabled": bool(cold_start and cold_bootstrap)', '"enabled": False'),
        ('"applied": frontloaded_cold', '"applied": False'),
        ('"frontloaded_free_pass":frontloaded_cold', '"frontloaded_free_pass":False'),
    )
    for before, after in edits:
        if expected.count(before) != 1:
            raise ValueError("The independent four-site ordering specification differs")
        expected = expected.replace(before, after)
    if (fingerprint(syntax_fields(ast.parse(expected))) != SEMANTIC_AST
            or fingerprint(syntax_fields(factory._SOURCE)) != SEMANTIC_AST):
        raise ValueError("Transformed AST differs from the complete registered four-site intervention")


def reference_factory(descriptor):
    if descriptor.get("private_search_ast_sha256") not in (RAW_AST_312, RAW_AST_313):
        raise ValueError("Unknown native AST rendering")
    return descriptor | {"private_search_ast_sha256": RAW_AST_313}


def check_frozen():
    check_search_tree()
    schedule, config = original.tasks()
    values = {"sources": original.source_map(), "factory": reference_factory(original.factory.binding()),
              "config": config, "schedules": {"measured": schedule}}
    if {k: fingerprint(v) for k, v in values.items()} != FINGERPRINTS:
        raise ValueError("Frozen sources, controller, configuration or 128-episode schedule differ")
    if original.digest(native_batch_report.__file__) != REPORT_SHA256:
        raise ValueError("The inherited report needs source review")


def sources():
    values = original.source_map()
    for path in (Path(__file__).resolve(), HERE / "ordering_protocol.md"):
        values[str(path.relative_to(ROOT))] = original.digest(path)
    return values


def host_state():
    cpu, = os.sched_getaffinity(0)
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    files = {"cpu_quota":Path("/sys/fs/cgroup/cpu.max"), "throttling":Path("/sys/fs/cgroup/cpu.stat"),
             "effective_cpus":Path("/sys/fs/cgroup/cpuset.cpus.effective"),
             "siblings":base / "topology/thread_siblings_list", "shared_l3":base / "cache/index3/shared_cpu_list"}
    rows = Path("/proc/cpuinfo").read_text().splitlines()
    model = next((r.partition(":")[2].strip() for r in rows if r.startswith("model name")), None)
    return {"cpu_model":model, "pinned_cpu":cpu,
            **{k:p.read_text().strip() if p.exists() else None for k,p in files.items()}}


def write_rental(path, record):
    if path.name in {"registration.json", "completion.json"}:
        record = dict(record, shared_host=None, physical_host_exclusive_verified=False,
                      scope=SCOPE, resource_snapshot=host_state())
    if path.name == "registration.json":
        record["prior_protocol_fingerprints"] = FINGERPRINTS
        record["semantic_search_ast_sha256"] = SEMANTIC_AST
        record["process_snapshot"] = subprocess.check_output(["ps","-eo","pid,pcpu,etime,comm"], text=True)
    original.write(path, record)


def measure(args):
    check_frozen()
    # These names belong only to the untimed orchestration function. The original
    # Worker starts the original worker module in a new process for every arm.
    namespace = dict(original.run.__globals__, write=write_rental, source_map=sources)
    run = FunctionType(original.run.__code__, namespace, original.run.__name__)
    run(args)


def report(data, out):
    check_frozen()
    registration = json.loads((data / "registration.json").read_text())
    if registration.get("scope") != SCOPE or registration.get("sources") != sources():
        raise ValueError("This is not the declared rental repeat")
    if (registration.get("semantic_search_ast_sha256") != SEMANTIC_AST
            or fingerprint(reference_factory(registration["factory"])) != FINGERPRINTS["factory"]):
        raise ValueError("Stored factory or semantic identity differs from the reference")
    if registration.get("smoke") or fingerprint(registration["schedules"]) != FINGERPRINTS["schedules"]:
        raise ValueError("The complete 128-episode rental schedule is required")
    if registration["identity_passes"] != 6:
        raise ValueError("The six complete passes are required")
    result = native_batch_report.build(data, out)
    result.update(scope=SCOPE, shared_host=None, physical_host_exclusive_verified=False,
                  resource_snapshot=registration["resource_snapshot"], wrapper_sha256=original.digest(__file__))
    original.write(out / "report.json", result)
    rows = ["# Rental cold-ordering intervention", "", SCOPE, "",
            "The two PACES arms differ at cold requests in whether the paid free-proposal batch runs "
            "before the first canonical solve. Both retain strict validation and subsequent budgeted "
            "work. First-queue delivery uses the simulated 5 ms installation tick.", "",
            "| Order / budget | First P95, on / off (ms) | Cold solves, on / off | First queues within 5 ms, on / off |",
            "|---|---:|---:|---:|"]
    for phase, budget in original.GROUPS:
        selected = {r["arm"]:r for r in result["statistics"] if (r["phase"], r["budget_ms"]) == (phase, budget)}
        on, off = selected["paces"], selected["candidate"]
        rows.append(f"| {phase} / {budget} ms | {on['first_p95_ms']:.3f} / {off['first_p95_ms']:.3f} | "
                    f"{on['first_candidate_calls']} / {off['first_candidate_calls']} | "
                    f"{on['first_installed_by_5ms']}/{on['episodes']} / {off['first_installed_by_5ms']}/{off['episodes']} |")
    rows += ["", f"Recorded {result['closed_loop_episodes']} episodes. "
             f"{result['restored_passes']}/{result['restored_groups']} complete matched-input checks passed.",
             "The registered four starts and two disturbances retain eight first requests per method and group. "
             "The CSV contains all four methods, timing strata, success counts and observed costs.", ""]
    (out / "README.md").write_text("\n".join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    run = sub.add_parser("measure")
    for name in ("runtime", "hop", "out", "generated"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--cpu", type=int, required=True)
    run.set_defaults(smoke=False, passes=6)
    summary = sub.add_parser("report")
    summary.add_argument("--data", type=Path, required=True)
    summary.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "measure":
        measure(args)
    elif args.action == "report":
        report(args.data, args.out)
    else:
        check_frozen()
        print("Matched 709 base sources, all 128 registered episodes, numerical settings and intervention.")


if __name__ == "__main__":
    main()
