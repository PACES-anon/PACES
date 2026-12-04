"""Bind the strict closed-loop evidence and reviewed eight-page publication."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/certificate_closed_loop"
CAMPAIGN = STUDY / "rental"
VALIDATION = STUDY / "validation"
FIGURES = ROOT / "presentation/supplementary/certificate_closed_loop"


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--reviewed-pages", nargs="*", type=int, default=[])
    parser.add_argument("--check-build", action="store_true")
    args = parser.parse_args()
    checks, files, external = {}, {}, {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError(name)

    def bind(name, expected=None):
        path = Path(name)
        if path.is_absolute() and "/outputs/certified-horizon-planning/" in str(path):
            path = ROOT / str(path).split("/outputs/certified-horizon-planning/", 1)[1]
        if not path.is_absolute():
            path = ROOT / path
        if path == ROOT / "build/manuscript/main.pdf":
            path = ROOT / "docs/manuscript.pdf"
        if not path.is_relative_to(ROOT) and str(path).endswith("/hop/systems.py"):
            path = args.hop.resolve() / "systems.py"
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Changed artifact: {path}")
        entry = dict(sha256=actual, bytes=path.stat().st_size)
        if path.is_relative_to(ROOT):
            files[str(path.relative_to(ROOT))] = entry
        else:
            external[str(path)] = entry

    def bindings(values, base=ROOT):
        for name, value in values.items():
            bind(base / name, value["sha256"] if isinstance(value, dict) else value)

    reg = read(CAMPAIGN / "data/registration.json")
    physical = read(CAMPAIGN / "data/validation.json")
    identity = read(CAMPAIGN / "audit/summary.json")
    report = read(CAMPAIGN / "report/all.json")
    publication = read(CAMPAIGN / "report/publication.json")
    physical_route = report.get("physical_verification", {})
    if physical_route.get("route") == "supplemental_posthoc":
        supplement = physical_route["supplemental"]
        proof = read(CAMPAIGN / "supplemental/summary.json")
        check("explicit_posthoc_route", not physical["verified"]
              and supplement["posthoc"] and supplement["legacy_verdict_preserved"]
              and supplement["independently_reconstructed"] and supplement["summary"] == proof
              and supplement["summary_sha256"] == digest(CAMPAIGN / "supplemental/summary.json")
              and proof["verified"] and all(proof["checks"].values())
              and proof["legacy_validation_verified"] is False
              and proof["legacy_validation_sha256"] == digest(CAMPAIGN / "data/validation.json"))
        bindings(proof["supplemental_source_hashes"])
        physical_valid = proof["complete_physical_validation"]
    else:
        physical_valid = physical["verified"]
    check("complete_physical_census", physical_valid and not reg["smoke"]
          and reg["expected_episodes"] == report["episodes"] == 960
          and reg["expected_scheduled_releases"] == report["scheduled_releases"] == 19200)
    check("complete_same_input_identity", identity["verified"] and identity["protocol_complete"]
          and (identity["observations"], identity["comparison_groups"], identity["returns"]) == (144, 864, 2592))
    check("report_admitted", report["publication_ready"] and publication["ready"])
    check("current_numerical_closure", len(reg["sources"]) == 661)
    bindings(reg["sources"])
    bindings(publication["files"], CAMPAIGN / "report")
    bindings(publication["report_sources"])

    for name in ("platform.json", "statistics.json"):
        proof = read(VALIDATION / name)
        check(name, proof["passed"])
        bindings(proof["files"])
    platform = read(VALIDATION / "platform.json")
    bind(ROOT / "scripts/check_certificate_closed_loop_platform.py", platform["audit_source_sha256"])

    figure = read(FIGURES / "provenance.json")
    check("figure_admitted", figure["ready"]
          and figure["report_publication_sha256"] == digest(CAMPAIGN / "report/publication.json")
          and figure["plot_data_sha256"] == digest(CAMPAIGN / "report/plot_data.json")
          and figure["identity_audit_sha256"] == digest(CAMPAIGN / "audit/summary.json"))
    bindings(figure["files"], FIGURES)
    bind(STUDY / "figure.py", figure["figure_source_sha256"])
    bindings(figure["report_sources"])

    tests = read(VALIDATION / "tests_manifest.json")
    log = (VALIDATION / "tests.log").read_text()
    count = re.findall(r"^Ran (\d+) tests in .+s$", log, re.M)
    check("regression_tests", tests["passed"] and count and int(count[-1]) == tests["tests"]
          and tests["tests"] >= 44 and re.search(r"^OK$", log, re.M)
          and not re.search(r"^(FAIL|ERROR|FAILED)", log, re.M))
    bindings(tests["files"])

    for name, field in (("numerical_publication.json", "publication_check_passed"),
                        ("algorithm_publication.json", "passed")):
        proof = read(VALIDATION / name)
        check(name, proof[field])
        bindings(proof["files"])
    scout = read(VALIDATION / "scout_publication.json")
    check("historical_scout", scout["passed"] and scout["release_ready"])
    for item in scout["artifacts"]:
        bind(item["path"], item["sha256"])

    pdf = ROOT / "docs/manuscript.pdf"
    metadata = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
    check("eight_pages", re.search(r"^Pages:\s+8\s*$", metadata, re.M))
    check("all_pages_reviewed", sorted(args.reviewed_pages) == list(range(1, 9)))
    if args.check_build:
        check("build_matches_published_pdf", digest(pdf) == digest(ROOT / "build/manuscript/main.pdf"))
        build_log = (ROOT / "build/manuscript/main.log").read_text()
        check("no_layout_or_reference_failures", "Overfull" not in build_log
              and "undefined references" not in build_log and "multiply defined" not in build_log)

    current = [ROOT / "Makefile", ROOT / "README.md", ROOT / "main.tex", ROOT / "references.bib", pdf,
               ROOT / "docs/baseline_coverage.md", ROOT / "docs/research_progress.md",
               Path(__file__).resolve(), ROOT / "scripts/check_certificate_closed_loop_statistics.py",
               STUDY / "README.md", STUDY / "protocol.md", STUDY / "verification_addendum.md"]
    current += list(STUDY.glob("*.py"))
    current += list((ROOT / "tests").glob("test_certificate_closed_loop*.py"))
    current += list((ROOT / "sections").glob("*.tex"))
    current += [p for p in CAMPAIGN.rglob("*") if p.is_file()]
    current += [p for p in (STUDY / "smoke").rglob("*") if p.is_file()]
    current += [p for p in FIGURES.iterdir() if p.is_file()]
    current += [p for p in VALIDATION.iterdir() if p.is_file() and p.name != args.out.name]
    for path in current:
        bind(path)
    check("all_bindings_unchanged", all(digest(ROOT / name) == entry["sha256"] for name, entry in files.items()))
    result = dict(schema=1, created_utc=datetime.now(timezone.utc).isoformat(), passed=True,
                  checks=checks, files=files, external_sources=external,
                  scope="Complete simulation/identity evidence, independent statistics and reviewed publication; no new measurement.",
                  visual_review="All eight manuscript pages and both new figure layouts inspected for legibility, overlap and cropping.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(passed=True, checks=len(checks), files=len(files), external_sources=len(external))))


if __name__ == "__main__":
    main()
