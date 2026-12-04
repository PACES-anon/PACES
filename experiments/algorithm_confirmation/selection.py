"""Seal the explicitly named cost-first winner of two development gates."""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROTOCOL_SHA256 = "accf46c83cf233eb9715e9c2e747e81ac2119673352995cb8d085192375a11e1"
STAGES = {"development": "costate_development", "timing": "causal_timing"}
ROLES = {"development": "explicit_candidate_closed_loop_development",
         "timing": "explicit_candidate_six_pass_development_timing"}
MEASURED = {("measured", phase, budget) for phase in ("primary", "reverse") for budget in (50, 100)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def child(root, name):
    root = Path(root).resolve()
    value = Path(name)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("Evidence paths must be relative and contained")
    result = (root / value).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Evidence path escapes its bundle")
    return result


def census(directory):
    directory = Path(directory)
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Evidence bundles may not contain symlinks")
        if path.is_file():
            result[str(path.relative_to(directory))] = digest(path)
    return result


def all_true(mapping):
    return isinstance(mapping, dict) and bool(mapping) and all(v is True for v in mapping.values())


def ranking(development, timing, items):
    """Pure predeclared gate intersection and cost/P95/ID ordering."""
    for stage, value in (("development", development), ("timing", timing)):
        if value.get("role") != ROLES[stage] or value.get("schema") != 1:
            raise ValueError("Wrong development summary role")
        if value.get("selection_performed") is not False or value.get("selected_candidate_id") is not None:
            raise ValueError("Engineering stage must not silently select a candidate")
    common = all_true(development.get("common_gates")) and all_true(timing.get("common_gates"))
    rows = []
    for name, declaration in items.items():
        a, b = development["candidates"][name], timing["candidates"][name]
        if a.get("declaration") != declaration or b.get("declaration") != declaration:
            raise ValueError("Candidate declaration differs across development stages")
        gates = {"common": common,
                 "closed_quality": all_true(a.get("quality_gates")),
                 "closed_cost": all_true(a.get("cost_gates")),
                 "closed_latency": all_true(a.get("latency_gates")),
                 "closed_flag": a.get("development_gates_passed") is True,
                 "timing_quality": all_true(b.get("quality_gates")),
                 "timing_latency": all_true(b.get("latency_gates")),
                 "timing_flag": b.get("development_timing_passed") is True}
        groups = [g for g in a["groups"] if g["kind"] == "measured"]
        identities = [(g["kind"], g["phase"], g["budget_ms"]) for g in groups]
        if len(groups) != 4 or set(identities) != MEASURED:
            raise ValueError("Ranking requires exactly the four original measured groups")
        groups.sort(key=lambda g: (g["phase"], g["budget_ms"]))
        costs, tails = [], []
        for group in groups:
            value = group["candidate"]
            costs.append(value["total_cost"])
            tails.append(value["p95_ms"])
        known = all(type(v) in (float, int) and math.isfinite(v) for v in costs + tails)
        gates["complete_ranking_values"] = known
        rows.append({"candidate_id": name, "gates": gates, "eligible": all(gates.values()),
                     "sum_measured_cost": sum(costs) if known else None,
                     "worst_measured_p95_ms": max(tails) if known else None})
    eligible = sorted((r for r in rows if r["eligible"]),
                      key=lambda r: (r["sum_measured_cost"], r["worst_measured_p95_ms"], r["candidate_id"]))
    return {"candidates": rows, "ordered_eligible": [r["candidate_id"] for r in eligible],
            "ranking": "sum_four_measured_cost, worst_four_measured_p95_ms, candidate_id",
            "selection_performed": False}


def reconstruct(stage, directory):
    """Pure summary replay in a copy: never rewrite an original measured file."""
    directory = Path(directory)
    module = importlib.import_module("experiments.algorithm_latency.engineering." + STAGES[stage])
    before = census(directory)
    with TemporaryDirectory(prefix="costate-selection-") as temporary:
        target = Path(temporary) / stage
        shutil.copytree(directory, target, copy_function=shutil.copyfile)
        # Compare the emitted JSON representation. In-memory pass-hash maps
        # use integer keys; JSON objects necessarily reload those as strings.
        # This is an exact representation conversion, never a numeric tolerance.
        fresh = json.loads(json.dumps(module.summarize(target), allow_nan=False))
    if fresh != read(directory / "summary.json"):
        raise ValueError(stage + " summary differs from independent raw reconstruction")
    if census(directory) != before:
        raise ValueError("Original engineering evidence changed during reconstruction")
    return fresh


def evaluate(development, timing, *, reconstruct_raw=True):
    if digest(HERE / "protocol.md") != PROTOCOL_SHA256:
        raise ValueError("Predeclared ranking protocol changed")
    directories = {"development": Path(development), "timing": Path(timing)}
    summaries, registrations, source_map = {}, {}, {}
    for stage, directory in directories.items():
        registration, done = read(directory / "registration.json"), read(directory / "completion.json")
        summary = reconstruct(stage, directory) if reconstruct_raw else read(directory / "summary.json")
        if done["registration_sha256"] != digest(directory / "registration.json") or summary["registration_sha256"] != done["registration_sha256"]:
            raise ValueError("Engineering registration binding differs")
        for name, expected in done["files"].items():
            if digest(child(directory, name)) != expected:
                raise ValueError("Completed engineering artifact changed: " + name)
        if done.get("run_completed") is not True or done.get("sources_unchanged") is not True:
            raise ValueError("Incomplete or changed engineering study cannot select")
        if len(registration.get("sources", {})) != 160:
            raise ValueError("Original 160-source numerical closure required")
        for key in ("sources", "engineering_sources"):
            for name, expected in registration[key].items():
                if name in source_map and source_map[name] != expected:
                    raise ValueError("Source changed between development stages: " + name)
                if digest(child(ROOT, name)) != expected:
                    raise ValueError("Registered engineering source changed: " + name)
                source_map[name] = expected
        summaries[stage], registrations[stage] = summary, registration
    items = registrations["development"]["candidates"]
    if items != registrations["timing"]["candidates"]:
        raise ValueError("Both complete registries must match exactly")
    from experiments.algorithm_latency.engineering.costate_development import validate_registry
    validate_registry({"schema": 1, "role": "development_candidates", "candidates": items})
    result = ranking(summaries["development"], summaries["timing"], items)
    return result | {"declarations": items, "sources": source_map,
                     "criteria_sha256": PROTOCOL_SHA256,
                     "stage_summary_sha256": {s: digest(d / "summary.json") for s, d in directories.items()},
                     "stage_registration_sha256": {s: digest(d / "registration.json") for s, d in directories.items()}}


def seal(development, timing, candidate, out):
    """Explicitly select only the first eligible candidate, or refuse to run."""
    out = Path(out).resolve()
    inputs = [Path(p).resolve() for p in (development, timing)]
    if out.exists() or any(out.is_relative_to(p) for p in inputs):
        raise ValueError("Use a fresh selection directory outside the source evidence")
    assessment = evaluate(*inputs)
    if not assessment["ordered_eligible"]:
        raise ValueError("No candidate passes both development studies; formal measurement is disabled")
    if candidate != assessment["ordered_eligible"][0]:
        raise ValueError("Explicit candidate must equal the predeclared cost-first winner")
    out.mkdir(parents=True)
    for stage, directory in zip(STAGES, inputs, strict=True):
        shutil.copytree(directory, out / stage, copy_function=shutil.copyfile)
    write(out / "ranking.json", assessment)
    record = {"schema": 1, "role": "costate_engineering_selection",
              "selected_candidate_id": candidate, "selected_declaration": assessment["declarations"][candidate],
              "criteria_sha256": PROTOCOL_SHA256, "selector_sha256": digest(__file__),
              "sources": assessment["sources"], "evidence_files": census(out),
              "ranking_file": "ranking.json", "formal_outcomes_used": False}
    write(out / "selection.json", record)
    return verify(out / "selection.json", reconstruct_raw=False)


def verify(path, *, reconstruct_raw=True):
    path = Path(path).resolve()
    value = read(path)
    if value.get("schema") != 1 or value.get("role") != "costate_engineering_selection":
        raise ValueError("Explicit costate engineering selection required")
    if value.get("criteria_sha256") != PROTOCOL_SHA256 or value.get("selector_sha256") != digest(__file__):
        raise ValueError("Selection rule or verifier changed")
    if value.get("formal_outcomes_used") is not False:
        raise ValueError("Formal outcomes cannot select a controller")
    current = census(path.parent)
    current.pop(path.name)
    if current != value["evidence_files"]:
        raise ValueError("Complete sealed evidence census or content changed")
    assessment = evaluate(path.parent / "development", path.parent / "timing", reconstruct_raw=reconstruct_raw)
    if assessment != read(path.parent / "ranking.json"):
        raise ValueError("Sealed ranking differs from original gates")
    eligible = assessment["ordered_eligible"]
    selected = value["selected_candidate_id"]
    if not eligible or selected != eligible[0] or value["selected_declaration"] != assessment["declarations"][selected]:
        raise ValueError("Selected candidate/configuration differs from declared winner")
    if value["sources"] != assessment["sources"]:
        raise ValueError("Selection omits registered sources")
    return {"selection_sha256": digest(path), "selection_path": str(path),
            "selected_candidate_id": selected, "selected_declaration": value["selected_declaration"],
            "sources": value["sources"], "criteria_sha256": PROTOCOL_SHA256,
            "formal_outcomes_used": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("assess", "seal", "verify"))
    for name in ("development", "timing", "out", "selection"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--candidate")
    args = parser.parse_args()
    if args.action == "verify":
        if args.selection is None: parser.error("verify requires --selection")
        result = verify(args.selection)
    else:
        if args.development is None or args.timing is None: parser.error("Supply both complete engineering directories")
        if args.action == "seal":
            if not args.candidate or args.out is None: parser.error("seal requires explicit --candidate and --out")
            result = seal(args.development, args.timing, args.candidate, args.out)
        else: result = evaluate(args.development, args.timing)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
