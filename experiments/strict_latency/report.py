"""Audited complete-population statistics for exact strict latency optimization.

The prior physical and same-input gates and estimators are reused. Additional
cold/warm component statistics are descriptive; their quantiles are never added
or substituted for complete-request latency. No performance value is hardcoded.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from . import _reuse, run

_engine = _reuse.load("report")
LABELS = {"full": "Strict Full", "previous_paces": "Prior PACES",
          "paces": "Optimized PACES", "fixed_refined": "Fixed SQP"}
_engine.LABELS = LABELS


_original_supplemental_evidence = _engine.supplemental_evidence


def supplemental_evidence(data, path, hop, legacy):
    result = _original_supplemental_evidence(data, path, hop, legacy)
    registration = run.check_registration(data)
    sources = result["summary"]["supplemental_source_hashes"]
    if not all(registration["sources"].get(name) == digest
               for name, digest in sources.items()):
        raise ValueError("Supplementary verifier was not frozen before this measurement")
    result.update(posthoc=False, predeclared=True,
        scope="Predeclared native queue, independent single-step and complete physical replay; original accumulated forecast verdict remains separate")
    return result


_original_validate_physical = _engine.validate_physical


def validate_physical(data, hop=None, supplemental_validation=None):
    registration, validation, completion, evidence = _original_validate_physical(
        data, hop, supplemental_validation)
    if evidence["route"] == "supplemental_posthoc":
        evidence["route"] = "supplemental_predeclared"
    return registration, validation, completion, evidence


_original_physical_ready = _engine.physical_ready


def physical_ready(evidence):
    if not evidence or evidence.get("independently_reconstructed") is not True:
        return False
    if evidence.get("route") == "legacy":
        return _original_physical_ready(evidence)
    if evidence.get("route") != "supplemental_predeclared":
        return False
    legacy = evidence.get("legacy", {})
    extra = evidence.get("supplemental") or {}
    summary = extra.get("summary", {})
    return bool(_engine.SUPPLEMENTAL_PUBLICATION_ENABLED
        and extra.get("independently_reconstructed") is True
        and extra.get("predeclared") is True and extra.get("posthoc") is False
        and extra.get("legacy_verdict_preserved") is True
        and summary.get("verified") is True
        and summary.get("complete_physical_validation") is True
        and summary.get("legacy_validation_sha256") == legacy.get("validation_sha256")
        and summary.get("legacy_validation_verified") is legacy.get("verified"))


_engine.supplemental_evidence = supplemental_evidence
_engine.validate_physical = validate_physical
_engine.physical_ready = physical_ready
_original_paper_table = _engine.paper_table


def paper_table(measured, out):
    _original_paper_table(measured, out)
    path = Path(out)/"paper_table.tex"
    path.write_text(path.read_text().replace("Cached PACES", "Prior PACES"))


_engine.paper_table = paper_table

COMPONENTS = {
    "complete_request": ("wall_ns",), "thread_cpu": ("thread_cpu_ns",),
    "backend": ("backend_wall_ns",), "certification": ("certificate_ns",),
    "gc": ("gc_collection_ns",),
    **{"sqp_"+name: ("component_ns", name) for name in
       ("initialize", "solve", "recover")},
    **{name: ("policy_component_ns", name) for name in
       ("initialize", "linearize", "search", "refine", "recover")},
    **{"cpu_"+name: ("policy_component_cpu_ns", name) for name in
       ("initialize", "linearize", "search", "refine", "recover")},
}


def timing_summary(values, total):
    values = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Invalid recorded nonnegative timing component")
    return {"available": len(values), "missing": total-len(values),
        "median_ms": float(np.median(values))*1e-6 if len(values) else None,
        "p95_ms": float(np.percentile(values, 95))*1e-6 if len(values) else None,
        "maximum_ms": float(np.max(values))*1e-6 if len(values) else None,
        "sum_ms": float(np.sum(values))*1e-6 if len(values) else None}


def request_cohorts(plan):
    groups = ["all"]
    if plan["cycle"] == 0:
        groups.append("first")
    else:
        groups.append("later")
    if "previous_controls" not in plan:
        groups.append("history_unknown")
    elif plan["previous_controls"] is None:
        groups.append("cold")
        if plan["cycle"] != 0:
            groups.append("cold_after_reset")
    else:
        groups.append("warm")
    return groups


def component_statistics(data):
    populations = defaultdict(lambda: {"requests": 0, "failed_returns": 0,
                                      "components": defaultdict(list)})
    raw_files = {}
    for kind in _engine.KINDS:
        directory = Path(data)/kind
        manifest = run.read(directory/"manifest.json")
        raw_files[kind+"/manifest.json"] = run.digest(directory/"manifest.json")
        raw_files.update({kind+"/"+a["file"]: run.digest(directory/a["file"])
                          for a in manifest["archives"]})
        for episode in run.load_episodes(directory):
            for plan in episode["plans"]:
                if plan["delivery_status"] == "busy":
                    continue
                for cohort in request_cohorts(plan):
                    key = (kind, episode["phase"], episode["budget_ms"], episode["mode"], cohort)
                    group = populations[key]
                    group["requests"] += 1
                    group["failed_returns"] += "error" in plan
                    for name, path in COMPONENTS.items():
                        value = plan
                        for field in path:
                            value = value.get(field) if isinstance(value, dict) else None
                        if value is not None:
                            group["components"][name].append(value)
    rows = []
    for key, group in sorted(populations.items()):
        label = dict(zip(("kind", "phase", "budget_ms", "mode", "cohort"), key))
        for name in COMPONENTS:
            rows.append(label | {"component": name, "requests": group["requests"],
                "failed_returns": group["failed_returns"],
                **timing_summary(group["components"][name], group["requests"])})
    return {"rows": rows, "raw_files": raw_files,
        "scope": "All attempted requests including failures; busy/unissued releases have no timing and remain in main delivery denominators",
        "cold_definition": "Complete previous-controls input is None; first is cycle zero; cold_after_reset identifies later invalidation resets",
        "later_definition": "Every attempted cycle after zero, including failures and resets; not synonymous with warm history",
        "history_unknown": "No complete previous-controls field is archived, as for fixed SQP; never relabeled as warm from cycle number or explicit SQP seeds",
        "sqp_components": "Common component_ns initialize/solve/recover, including recorded exact/GN fallback attempts; solve is the native solver call, not the whole refinement or complete request",
        "missing": "Absent components remain missing; never interpreted as zero",
        "quantiles": "Independent component quantiles; never sum them or use them in place of the complete request"}


def source_hashes():
    paths = (Path(__file__), Path(_reuse.__file__), _reuse.ORIGINAL/"report.py",
             Path(_engine.statistics.__file__), Path(_engine.statistics.common.__file__))
    return {str(path.resolve().relative_to(_engine.ROOT)): _engine.digest(path) for path in paths}


def build(data, out, identity_audit=None, hop=None, supplemental_validation=None):
    # This first call independently rebuilds every existing physical and
    # numerical gate. Extra descriptive summaries cannot admit failed evidence.
    result = _engine.build(data, out, identity_audit, hop, supplemental_validation)
    out = Path(out)
    result["source_hashes"].update(source_hashes())
    result["study"] = "strict_latency"
    registration = run.check_registration(data)
    result["engine_bindings"] = registration["engine_bindings"]
    result["implementation_selection"] = registration["implementation_selection"]
    result["method_labels"] = LABELS
    result["disclosures"] = {
        "population": "Same 24 previously observed retained starts, nominal/gust; no new holdout or controller-parameter retuning",
        "implementation_selection": "Eight existing development starts and 48 balanced cold comparison groups admit the checked-neighbor implementation and cold ordering while retaining bitwise outputs; no formal outcome selects the implementation",
        "numerical_policy": "Same constraints, precision, per-horizon primal/costate seeds and objective; certified cold candidate ordering changes while canonical numerical decisions are checked independently",
        "audit_payload": "All arms receive only state, complete prior controls and elapsed stages; source plan stays archived outside the worker",
        "audit_timing": "Do not pool with prior source-plan-heavy offline timings",
        "first_command": "5 ms performance is measured from actual complete-queue installation; zero-delay replay is not latency evidence",
        "execution_cost": "Same zero-delay policy; changes in measured-delay cost are timing effects, not objective improvement",
        "resources": "Pinned rented container; physical-host exclusivity is unverified",
    }
    components = component_statistics(data)
    result["component_statistics"] = {k: v for k, v in components.items() if k != "rows"}
    _engine.csv_file(out/"timing_components.csv", components["rows"])
    _engine.write(out/"timing_components.json", components)
    _engine.write(out/"all.json", result)
    metrics = _engine.read(out/"plot_data.json")
    metrics.update(study="strict_latency", disclosures=result["disclosures"],
                   component_statistics=components)
    _engine.write(out/"plot_data.json", metrics)
    publication = _engine.read(out/"publication.json")
    publication["report_sources"] = result["source_hashes"]
    publication["files"] = {str(path.relative_to(out)): _engine.digest(path)
        for path in sorted(out.rglob("*")) if path.is_file() and path != out/"publication.json"}
    publication.update(study="strict_latency", engine_bindings=result["engine_bindings"],
                       supplemental_predeclared=result["physical_verification"]["route"] == "supplemental_predeclared")
    _engine.write(out/"publication.json", publication)
    return result


def __getattr__(name):
    return getattr(_engine, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out", "identity-audit", "hop", "supplemental-validation"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.data, args.out, args.identity_audit, args.hop, args.supplemental_validation)
    print(json.dumps({"episodes": result["episodes"], "publication_ready": result["publication_ready"]}))


if __name__ == "__main__":
    main()
