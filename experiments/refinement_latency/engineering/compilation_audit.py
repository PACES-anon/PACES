"""Audit recorded compiler identities without rebuilding or editing source data.

The current generated snapshots are compared to every original inline setup
record. Overwritten full provenance documents are explicitly unavailable; their
hashes are preserved, never replaced or reconstructed from newer documents.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
IDENTITY = ("library_sha256", "generated_model_c_sha256", "dependencies", "requested_flags",
            "reference_flags", "compiler_version_full", "model_name", "ocp_name")
EXPECTED_FLAGS = "-O3 -march=native -ffp-contract=off"
OCP_LOCATION = {"/code_gen_options/code_export_directory", "/code_gen_options/json_file", "/hash"}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def changed(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            yield path+"/keys"
        for key in sorted(left.keys() & right.keys()):
            yield from changed(left[key], right[key], path+"/"+key)
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            yield path+"/length"
        for index, (a, b) in enumerate(zip(left, right)):
            yield from changed(a, b, path+"/"+str(index))
    elif left != right:
        yield path


def inline(value, label):
    if isinstance(value, dict):
        if "compiled_generated_c" in value:
            yield label, value
        for key, item in value.items():
            yield from inline(item, label+"/"+key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from inline(item, label+"/"+str(index))


def snapshot_path(archive, remote_path):
    pieces = remote_path.split("/generated/formal/")
    if len(pieces) != 2 or not pieces[1] or ".." in Path(pieces[1]).parts:
        raise ValueError("Unexpected generated provenance path")
    return archive/pieces[1]


def inspect(data):
    data = Path(data)
    archive = data/"reproduction/generated"
    sources, references = {}, []
    for cohort in ("confirmation", "immediate", "measured"):
        path = data/cohort/"manifest.json"
        sources[str(path.relative_to(data))] = digest(path)
        for mode, setup in read(path)["setup"].items():
            references.extend(inline(setup["metadata"], cohort+"/"+mode))
    path = data/"same_input/manifest.json"
    sources[str(path.relative_to(data))] = digest(path)
    references.extend(inline(read(path)["controller_metadata"], "same_input"))
    if len(references) != 118:
        raise ValueError("Expected all 118 original compiled exact/GN setup records")
    snapshots = sorted(archive.rglob("compilation_provenance.json"))
    ocps = sorted(archive.rglob("ocp.json"))
    if len(snapshots) != 28 or len(ocps) != 56:
        raise ValueError("Expected 28 current compiler manifests and 56 old/new OCP configurations")
    contents = {path:read(path) for path in snapshots}
    hashes = {str(path.relative_to(archive)):digest(path) for path in snapshots+ocps}
    by_model, by_path = defaultdict(list), defaultdict(list)
    checked = []
    for label, owner in references:
        saved = owner["compiled_generated_c"]
        path = snapshot_path(archive, saved["provenance_path"])
        if path not in contents:
            raise ValueError("Missing current snapshot for "+label)
        latest = contents[path]
        current_identity = {name:(latest["compiler"]["version_full"] if name == "compiler_version_full"
                                  else latest[name]) for name in IDENTITY}
        saved_identity = {name:saved[name] for name in IDENTITY}
        configuration_sha = digest(path.with_name("ocp.json"))
        warm = owner["qp_initialization"]
        checks = {
            "recorded_build_identity_matches_current_snapshot":saved_identity == current_identity,
            "actual_configuration_matches_inline_hash":configuration_sha == owner["generated_configuration_sha256"],
            "actual_configuration_matches_current_manifest_hash":configuration_sha == latest["configuration_sha256"],
            "declared_compiler_flags":saved["requested_flags"] == EXPECTED_FLAGS and saved["reference_flags"] == "-O2",
            "cold_qp_configuration":warm == {"qp_solver_warm_start":0,"nlp_solver_warm_start_first_qp":False,
                                              "nlp_solver_warm_start_first_qp_from_nlp":False},
            "original_tolerances":owner["nlp_tol"] == 1e-6 and owner["qp_tol"] == 1e-7 and owner["max_iterations"] == 20,
            "original_condensing":owner["condensing_horizon"] == (5 if owner["hessian"] == "EXACT" else 10)}
        full_hash_matches = saved["provenance_sha256"] == hashes[str(path.relative_to(archive))]
        item = {"record":label, "model_name":saved["model_name"], "horizon":owner["horizon"],
                "hessian":owner["hessian"], "current_snapshot":str(path.relative_to(archive)),
                "inline_provenance_sha256":saved["provenance_sha256"],
                "current_provenance_sha256":hashes[str(path.relative_to(archive))],
                "full_provenance_bytes_match":full_hash_matches,
                "historical_full_bytes_available":full_hash_matches,
                "recorded_build_identity_sha256":hashlib.sha256(canonical(saved_identity).encode()).hexdigest(),
                "checks":checks}
        checked.append(item)
        by_model[saved["model_name"]].append((item, saved_identity))
        by_path[path].append(item)
    models = []
    for name, records in sorted(by_model.items()):
        counts = {field:len({canonical(identity[field]) for _,identity in records}) for field in IDENTITY}
        models.append({"model_name":name,"inline_records":len(records), "distinct_values":counts,
                       "recorded_build_identity_stable":all(value == 1 for value in counts.values()),
                       "identity":records[0][1]})
    groups = defaultdict(list)
    for path in snapshots:
        groups[contents[path]["model_name"]].append(path)
    snapshot_comparisons, old_new_configurations = [], []
    for name, paths in sorted(groups.items()):
        if len(paths) != 2:
            raise ValueError("Expected a physical and a same-input snapshot for each model")
        left, right = paths
        a, b = contents[left], contents[right]
        diff = list(changed(a, b))
        config_diff = list(changed(read(left.with_name("ocp.json")), read(right.with_name("ocp.json"))))
        normalize_ldd = lambda text:re.sub(r"0x[0-9a-fA-F]+", "<address>", text)
        snapshot_comparisons.append({"model_name":name,
            "snapshots":[str(p.relative_to(archive)) for p in paths],
            "changed_manifest_fields":diff, "changed_configuration_fields":config_diff,
            "ldd_identical_after_address_removal":normalize_ldd(a["ldd"]) == normalize_ldd(b["ldd"]),
            "only_location_and_ldd_differences":set(diff) <= {"/makefile_sha256","/configuration_sha256","/library_path","/ldd"},
            "numerical_configuration_identical":set(config_diff) <= OCP_LOCATION})
    for path in snapshots:
        relative = path.relative_to(archive)
        old = archive/Path(*(p for p in relative.parts if not p.startswith("refinement_codegen_")))
        old, new = old.with_name("ocp.json"), path.with_name("ocp.json")
        a, b = read(old), read(new)
        diff = list(changed(a, b))
        old_new_configurations.append({"previous_ocp":str(old.relative_to(archive)),
            "compiled_ocp":str(new.relative_to(archive)), "changed_fields":diff,
            "only_declared_codegen_and_location_changes":set(diff) <= OCP_LOCATION | {"/code_gen_options/ext_fun_compile_flags"},
            "previous_flags":a["code_gen_options"]["ext_fun_compile_flags"],
            "compiled_flags":b["code_gen_options"]["ext_fun_compile_flags"]})
    current = []
    for path in snapshots:
        records = by_path[path]
        matched = [r["record"] for r in records if r["full_provenance_bytes_match"]]
        current.append({"path":str(path.relative_to(archive)), "sha256":hashes[str(path.relative_to(archive))],
            "model_name":contents[path]["model_name"], "inline_references":len(records),
            "matching_records":matched, "last_observed_construction_record":records[-1]["record"],
            "matches_last_observed_construction":matched == [records[-1]["record"]]})
    full_matches = sum(r["full_provenance_bytes_match"] for r in checked)
    gates = {"complete_inline_population":len(checked) == 118,
             "all_recorded_numeric_build_identities_match":all(all(r["checks"].values()) for r in checked),
             "all_fourteen_models_stable":len(models) == 14 and all(r["recorded_build_identity_stable"] for r in models),
             "all_current_snapshots_match_last_observed_construction":all(r["matches_last_observed_construction"] for r in current),
             "current_snapshot_differences_are_non_numeric":all(r["only_location_and_ldd_differences"] and
                 r["numerical_configuration_identical"] and r["ldd_identical_after_address_removal"] for r in snapshot_comparisons),
             "old_new_actual_config_changes_are_declared":all(r["only_declared_codegen_and_location_changes"] and
                 r["previous_flags"] == "-O2" and r["compiled_flags"] == EXPECTED_FLAGS for r in old_new_configurations)}
    return {"scope":"Read-only audit of recorded build identities and currently retained bytes; no rebuild, solver or timing run",
        "script_sha256":digest(__file__), "registration_sha256":digest(data/"registration.json"),
        "source_manifests_sha256":sources, "archived_files_sha256":hashes,
        "inline_records":len(checked), "current_compiler_manifests":len(snapshots), "actual_ocp_configurations":len(ocps),
        "models":models, "inline_checks":checked, "current_snapshots":current,
        "full_provenance_hash_matches":full_matches,
        "historical_full_provenance_bytes_not_retained":len(checked)-full_matches,
        "codegen_tags":sorted({part for path in snapshots for part in path.parts if part.startswith("refinement_codegen_")}),
        "compiler_environments":[json.loads(value) for value in sorted({canonical(v["compiler"]["environment"]) for v in contents.values()})],
        "physical_vs_same_input_snapshot_comparisons":snapshot_comparisons,
        "old_new_actual_configuration_comparisons":old_new_configurations,
        "verification_gates":gates, "recorded_numerical_build_identity_verified":all(gates.values()),
        "historical_full_document_integrity_verified":len(checked) == full_matches,
        "interpretation":{
            "observed":"Every recorded binary/model-C/dependency identity is stable per model; current formal/audit ldd texts differ only in addresses after location/configuration differences are separated.",
            "overwrite_mechanism":"Frozen codegen.py writes compilation_provenance.json to a shared model path on every construction. Its ldd subprocess output includes load addresses, which can vary under ASLR.",
            "historical_boundary":"This mechanism is a code-level explanation consistent with current evidence. The 90 overwritten full documents were not retained; their exact previous field differences cannot be recovered or authenticated from hashes alone.",
            "binary_scope":"Library, model-C and dependency hashes are matched as captured in original inline metadata and current snapshots. This JSON-only archive does not independently rehash unavailable shared-library or generated-C bytes.",
            "future_storage":"In a future source version, write each complete provenance document under its content hash and retain every setup's hash reference; separate normalized stable build identity from volatile ldd observations. Frozen sources are unchanged here."}}


def markdown(result):
    return f"""# Archived generated-code provenance

This directory retains **{result['current_compiler_manifests']} current compiler manifests** and
**{result['actual_ocp_configurations']} OCP configurations** (preceding `-O2` and compiled
`{EXPECTED_FLAGS}`, for physical campaigns and the separate same-input audit).
These are the final files copied from the original generated directory; no earlier
document has been reconstructed or replaced with newer content.

The reproducible [compilation audit](../compilation_audit.json) checks all
**{result['inline_records']}** compiled EXACT/GN entries in the original confirmation,
immediate, measured and same-input metadata. Across all 14 models, each model's
recorded generated-library hash, model-C hashes, dependency identities, compiler
version, flags and solver name are stable. Each archived OCP file matches the
corresponding inline configuration hash. Old/new OCP comparisons change only
the declared compile flags, export/JSON paths and the derived configuration hash;
the numerical model, cost, constraints and solver options are unchanged.

Only **{result['full_provenance_hash_matches']}/{result['inline_records']}** original full-manifest
hashes match the retained current files. They are the final PACES constructions
from measured and same-input setup. **{result['historical_full_provenance_bytes_not_retained']} earlier
full provenance documents were overwritten and their complete bytes were not
retained.** Their original hashes and inline build identities remain in the
unmodified campaign manifests. This limitation must not be described as complete
historical full-document integrity.

The frozen writer used one `compilation_provenance.json` path per generated model
and wrote it on every construction. It includes raw `ldd` output, whose load
addresses vary under ASLR. The retained physical/audit manifests differ only in
Makefile/configuration hashes, library paths and `ldd`; their `ldd` text matches
after address removal, and the actual OCP differences are location/hash fields.
This is a code-level explanation consistent with the available evidence, **not
recovery of the 90 missing historical full documents**. All current manifests use
the same recorded codegen tag and compiler environment, including `MAKEFLAGS`.

The archive contains JSON evidence, not binary or generated-C files. Library,
model-C and dependency hashes are compared as originally captured; unavailable
binary bytes are not independently rehashed by this audit. The original inline
metadata and these final snapshots should both be preserved.

Reproduce the derived audit without running a plant, solver or timing campaign:

```sh
python -m experiments.refinement_latency.engineering.compilation_audit --data experiments/refinement_latency/data
```

A future implementation should store every complete provenance document under
its content hash and separate stable build identity from volatile loader
addresses. No frozen numerical source or historical metadata is changed here.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent/"data")
    args = parser.parse_args()
    result = inspect(args.data)
    destination = args.data/"reproduction"
    (destination/"compilation_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    (destination/"generated/README.md").write_text(markdown(result))
    print(json.dumps({key:result[key] for key in ("inline_records","current_compiler_manifests",
        "full_provenance_hash_matches","historical_full_provenance_bytes_not_retained",
        "recorded_numerical_build_identity_verified","historical_full_document_integrity_verified")},indent=2))
    if not result["recorded_numerical_build_identity_verified"]:
        raise RuntimeError("Compilation identity audit failed; diagnostic details retained")


if __name__ == "__main__":
    main()
