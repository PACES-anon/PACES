"""Rebuild the complete strict-runtime report from a fresh, registered native campaign."""
import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _reuse, run

STUDY = "strict_runtime"
LABELS = {"full": "Full", "previous_paces": "Published PACES",
          "paces": "PACES", "fixed_refined": "Fixed SQP"}
# Isolated modules: the prior predeclared replay gate, populations and estimators
# run in this package and therefore call THIS campaign's registration and audit.
_prior = _reuse.load("report", _reuse.PRIOR)
_engine = _reuse.load("report")
_engine.LABELS = LABELS


def physical_ready(evidence):
    if not _prior.physical_ready(evidence) or evidence["route"] != "supplemental_predeclared":
        return False
    summary = evidence["supplemental"]["summary"]
    expected = {f"{kind}/{mode}" for kind in _engine.KINDS for mode in LABELS}
    native = summary.get("native_binding_checks", {})
    return (set(native) == expected and all(x is True for x in native.values())
            and summary.get("checks", {}).get("exact_native_binary_matches_all_eight_workers") is True)


_original_identity_ready = _engine.identity_ready


def identity_ready(identity):
    if not _original_identity_ready(identity):
        return False
    summary = identity["summary"]
    n = summary["comparison_groups"]
    return (summary.get("check_failures") == {} and
            all(summary.get("identity_counts", {}).get(arm) == n for arm in
                ("paces", "previous_paces", "source_replay")) and
            all(summary.get("check_counts", {}).get(test) == n for test in
                ("paces_cold_schedule", "previous_paces_cold_schedule")))


def paper_table(measured, out):
    _prior._original_paper_table(measured, out)
    path = Path(out) / "paper_table.tex"
    path.write_text(path.read_text().replace("Cached PACES", LABELS["previous_paces"]))


_engine.physical_ready = physical_ready
_engine.identity_ready = identity_ready
_engine.paper_table = paper_table


def source_hashes():
    paths = (Path(__file__), Path(_reuse.__file__), _reuse.PRIOR / "report.py",
             _reuse.ORIGINAL / "report.py", Path(_engine.statistics.__file__),
             Path(_engine.statistics.common.__file__))
    return {str(path.resolve().relative_to(_reuse.ROOT)): _engine.digest(path) for path in paths}


def require_study(record):
    if record.get("study") != STUDY or record.get("engine_bindings") != _reuse.bindings():
        raise ValueError("A registered strict_runtime campaign is required; never relabel a historical archive")


def worker_implementations(data, identity_audit, registration):
    """Bind the actual instantiated adapters in the eight physical and three audit workers."""
    sources = registration["sources"]
    proofs = {}
    for cohort, path, modes in (
        ("immediate", Path(data) / "immediate", set(LABELS)),
        ("measured", Path(data) / "measured", set(LABELS)),
        ("same_input", Path(identity_audit), set(LABELS) - {"fixed_refined"}),
    ):
        setup_path = path / "setup.json"
        setup = run.read(setup_path)
        if set(setup) != modes:
            raise ValueError("Wrong runtime worker census: " + cohort)
        attested = {}
        for mode in sorted(modes):
            item = setup[mode]
            is_published = mode == "previous_paces"
            paired = mode in ("full", "paces")
            cert = item.get("numerical_certificate", {})
            recovery = item.get("strict_runtime_sqp", {})
            bootstrap = item.get("compact_free_proposals", {})
            if (item.get("closed_loop_factory") != run.FACTORY
                    or item.get("closed_loop_arm") != mode
                    or item.get("runtime_reference_arm") != ("strict_latency.paces" if is_published else mode)
                    or item.get("strict_latency_cold_ordering") is not (mode in ("paces", "previous_paces"))
                    or ("strict_runtime_sqp" in item) == is_published
                    or ("paired_lower_sha256" in cert) != paired
                    or ("compact_free_proposals" in item) != (mode == "paces")):
                raise ValueError(f"Wrong registered arm implementation: {cohort}/{mode}")
            if not is_published and (recovery.get("kernel_sha256") != sources["experiments/strict_runtime/sqp_recovery.c"]
                    or recovery.get("frozen_backend_sha256") != sources["experiments/first_tick/backend.py"]
                    or recovery.get("exact_and_gn_owners") != 2 * len(item["actual_options"])
                    or not re.fullmatch("[0-9a-f]{64}", recovery.get("library_sha256", ""))):
                raise ValueError(f"Unbound native SQP recovery: {cohort}/{mode}")
            if (mode != "fixed_refined" and
                    (cert.get("environment_supported") is not True or cert.get("variant") != "neighbors"
                     or cert.get("source_sha256") != sources["experiments/strict_latency/interval_bounds.c"])):
                raise ValueError(f"Unbound interval baseline: {cohort}/{mode}")
            if paired and (cert.get("paired_lower_sha256") != sources["experiments/strict_runtime/paired_lower.c"]
                    or cert.get("paired_lower_compiled_lanes") not in (1, 2)
                    or not re.fullmatch("[0-9a-f]{64}", cert.get("paired_lower_library_sha256", ""))):
                raise ValueError(f"Unbound native paired lower certificate: {cohort}/{mode}")
            if mode == "paces" and (bootstrap.get("reviewed_search_sha256") != sources["experiments/strict_latency/search.py"]
                                    or bootstrap.get("gc_policy_changed") is not False):
                raise ValueError(f"Unbound free bootstrap or GC policy: {cohort}/{mode}")
            attested[mode] = {"sqp_library": recovery.get("library_sha256"),
                              "paired_lower_library": cert.get("paired_lower_library_sha256"),
                              "compiled_lanes": cert.get("paired_lower_compiled_lanes"),
                              "compact_free_proposals": bool(bootstrap)}
        proofs[cohort] = {"setup_sha256": run.digest(setup_path), "arms": attested}
    return proofs


DISCLOSURES = {
    "population": "Same retained 24 starts in simulation, each under nominal/gust disturbances; no new holdout.",
    "methods": "Full exhausts the grid; Published PACES runs the previous strict_latency.paces controller; PACES uses compact free proposals. Full and PACES use the paired lower evaluator. Full, PACES and Fixed SQP share fused recovery; Fixed SQP uses horizon 30.",
    "latency": "P95 includes all attempted requests, including failed and late returns. Busy/unissued releases remain in the scheduled delivery denominator.",
    "first_command": "Only actual complete-queue installation by the first 5 ms control tick counts. Immediate replay is not measured first-command delivery.",
    "execution_cost": "Ratio of paired full-duration executed cost sums versus Fixed SQP, conditional on completion of both flights. Excluded pairs remain counted.",
    "gc": "Normal GC remains enabled. Recorded GC overlap is descriptive; no GC time is removed from request latency. Separate maxima need not coincide.",
    "resources": "Simulation on one pinned rented CPU; physical-host exclusivity unverified.",
}


def build(data, out, identity_audit, hop, supplemental_validation):
    data, out = Path(data), Path(out)
    if out.exists():
        raise FileExistsError("Use a fresh report output directory")
    if any(x is None for x in (identity_audit, hop, supplemental_validation)):
        raise ValueError("Native supplemental physical replay and complete same-input audit are mandatory")
    require_study(run.read(data / "registration.json"))
    registration = run.check_registration(data)
    if registration["smoke"]:
        raise ValueError("A smoke run cannot supply a formal runtime report")
    workers = worker_implementations(data, identity_audit, registration)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        target = Path(temp) / "report"
        result = _engine.build(data, target, identity_audit, hop, supplemental_validation)
        if not result["publication_ready"]:
            raise ValueError("Strict runtime physical/native or same-input verification failed")
        components = _prior.component_statistics(data)
        binding = {"study": STUDY, "engine_bindings": registration["engine_bindings"],
                   "worker_implementations": workers, "method_labels": LABELS,
                   "registration_sha256": run.digest(data / "registration.json")}
        result.update(binding, disclosures=DISCLOSURES)
        result["source_hashes"].update(source_hashes())
        result["component_statistics"] = {k: v for k, v in components.items() if k != "rows"}
        _engine.csv_file(target / "timing_components.csv", components["rows"])
        _engine.write(target / "timing_components.json", components)
        _engine.write(target / "all.json", result)
        plot = _engine.read(target / "plot_data.json")
        plot.update(binding, disclosures=DISCLOSURES, component_statistics=components)
        _engine.write(target / "plot_data.json", plot)
        pub = _engine.read(target / "publication.json")
        pub.update(binding, report_sources=result["source_hashes"], files={
            str(p.relative_to(target)): _engine.digest(p) for p in sorted(target.rglob("*"))
            if p.is_file() and p != target / "publication.json"})
        _engine.write(target / "publication.json", pub)
        target.rename(out)
    return result


def __getattr__(name):
    return getattr(_engine, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out", "identity-audit", "hop", "supplemental-validation"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    result = build(a.data, a.out, a.identity_audit, a.hop, a.supplemental_validation)
    print({"episodes": result["episodes"], "publication_ready": result["publication_ready"]})


if __name__ == "__main__":
    main()
