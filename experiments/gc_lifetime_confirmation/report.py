"""Reuse every physical/raw gate and estimator, with explicit candidate eligibility."""
from pathlib import Path
import re
from . import _reuse, run, worker, gate

_engine = _reuse.load("report", _reuse.RUNTIME)
STUDY = "gc_lifetime_confirmation"
LABELS = {"full": "Full", "previous_paces": "PACES",
          "paces": "PACES + cleanup", "fixed_refined": "Fixed SQP"}
_base_identity = _engine._original_identity_ready
_base_sources = _engine.source_hashes


def identity_ready(identity):
    if not _base_identity(identity):
        return False
    summary = identity["summary"]
    count = summary["comparison_groups"]
    return (summary.get("check_failures") == {}
        and all(summary.get("identity_counts", {}).get(arm) == count for arm in
                ("paces", "previous_paces", "source_replay"))
        and all(summary.get("check_counts", {}).get(test) == count for test in
                ("paces_cold_schedule", "previous_paces_cold_schedule")))


def worker_implementations(data, identity_audit, registration):
    """Bind every actual adapter and native binary in all eleven workers."""
    sources, proofs = registration["sources"], {}
    for cohort, path, modes in (
        ("immediate", Path(data) / "immediate", set(LABELS)),
        ("measured", Path(data) / "measured", set(LABELS)),
        ("same_input", Path(identity_audit), set(LABELS) - {"fixed_refined"}),
    ):
        setup_path = path / "setup.json"
        setup = run.read(setup_path)
        if set(setup) != modes:
            raise ValueError("Wrong confirmation worker census: " + cohort)
        arms = {}
        for mode in modes:
            item = setup[mode]
            variable = mode != "fixed_refined"
            screened = mode in ("paces", "previous_paces")
            cert, sqp = item.get("numerical_certificate", {}), item.get("strict_runtime_sqp", {})
            bootstrap = item.get("compact_free_proposals", {})
            if (item.get("closed_loop_factory") != run.FACTORY or item.get("closed_loop_arm") != mode
                    or item.get("runtime_reference_arm") != ("strict_runtime.paces" if mode == "previous_paces" else mode)
                    or item.get("strict_latency_cold_ordering") is not screened
                    or ("paired_lower_sha256" in cert) != variable
                    or bool(bootstrap) != screened
                    or item.get("worker_reference_cleanup") != worker.binding() | {"actual_arm": mode, "explicit_clear": mode != "previous_paces"}):
                raise ValueError("Wrong registered confirmation implementation: " + cohort + "/" + mode)
            if (sqp.get("kernel_sha256") != sources["experiments/strict_runtime/sqp_recovery.c"]
                    or sqp.get("frozen_backend_sha256") != sources["experiments/first_tick/backend.py"]
                    or sqp.get("exact_and_gn_owners") != 2 * len(item["actual_options"])
                    or not re.fullmatch("[0-9a-f]{64}", sqp.get("library_sha256", ""))):
                raise ValueError("Unbound native SQP recovery")
            if variable and (cert.get("environment_supported") is not True or cert.get("variant") != "neighbors"
                    or cert.get("source_sha256") != sources["experiments/strict_latency/interval_bounds.c"]
                    or cert.get("paired_lower_sha256") != sources["experiments/strict_runtime/paired_lower.c"]
                    or cert.get("paired_lower_compiled_lanes") not in (1, 2)
                    or not re.fullmatch("[0-9a-f]{64}", cert.get("paired_lower_library_sha256", ""))):
                raise ValueError("Unbound original-box native interval implementation")
            if screened and (bootstrap.get("reviewed_search_sha256") != sources["experiments/strict_latency/search.py"]
                             or bootstrap.get("gc_policy_changed") is not False):
                raise ValueError("Unbound established warm route or GC policy")
            arms[mode] = {"sqp_library": sqp["library_sha256"],
                          "paired_lower_library": cert.get("paired_lower_library_sha256"),
                          "compact_free_proposals": screened, "explicit_reference_clear": mode != "previous_paces"}
        proofs[cohort] = {"setup_sha256": run.digest(setup_path), "arms": arms}
    return proofs


def source_hashes():
    return _base_sources() | {str(Path(__file__).relative_to(_reuse.ROOT)): run.digest(__file__)}


def paper_table(measured, out):
    _engine._prior._original_paper_table(measured, out)
    path = Path(out) / "paper_table.tex"
    text = path.read_text()
    # The inherited table emits the unadorned candidate name on its own row.
    text = text.replace(" & PACES &", " & " + LABELS["paces"] + " &")
    text = text.replace("Cached PACES", LABELS["previous_paces"])
    path.write_text(text)


_engine.STUDY, _engine.LABELS = STUDY, LABELS
_engine._engine.LABELS = LABELS
_engine.identity_ready = _engine._engine.identity_ready = identity_ready
_engine.worker_implementations = worker_implementations
_engine.source_hashes = source_hashes
_engine._engine.paper_table = paper_table
_engine.DISCLOSURES = _engine.DISCLOSURES | {
    "methods": "Full, PACES + cleanup and Fixed SQP release post-RPC references explicitly. PACES preserves the original locals-based worker cleanup. Both PACES arms use the same frozen strict_runtime controller. All arms share fused SQP recovery; Fixed SQP uses horizon 30.",
    "admission": "Native CPython 3.12 lifetime proof, two reversed 74-episode A/B passes, all 144 restored-input identities, lower pooled on-clock generation-2 time and lower maximum complete-request latency. Separate full confirmation retains every scheduled start and release.",
}


def build(data, out, identity_audit, hop, supplemental_validation):
    _engine.require_study(run.read(Path(data) / "registration.json"))
    admitted = run.admission()
    if gate.evaluate(gate.data_path(admitted["development_directory"])) != admitted:
        raise ValueError("Engineering admission cannot be independently reconstructed")
    return _engine.build(data, out, identity_audit, hop, supplemental_validation)


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out", "identity-audit", "hop", "supplemental-validation"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(build(args.data, args.out, args.identity_audit, args.hop, args.supplemental_validation)["publication_ready"])
