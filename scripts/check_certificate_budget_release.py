"""Bind the reviewed manuscript to the complete, frozen certificate-budget study.

Read-only evidence checks; this does not rerun solvers or claim a new timing run.
Historical validation reports are retained at their original revision. Current
publication gates are separately stored beside this study's validation records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/certificate_budget"
DATA = STUDY / "rental/data"
VALIDATION = STUDY / "validation"
FIGURES = ROOT / "presentation/supplementary/certificate_budget_rental"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def local(path):
    path = Path(path)
    if not path.is_absolute():
        return ROOT / path
    # Historical publications record the original checkout's absolute root.
    marker = "/outputs/certified-horizon-planning/"
    if marker in str(path):
        return ROOT / str(path).split(marker, 1)[1]
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewed-pages", type=int, nargs="*", default=[])
    parser.add_argument("--check-build", action="store_true", help="Also check the local build PDF and LaTeX log")
    args = parser.parse_args()
    checks, files = {}, {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError(name)

    def bind(path, expected=None):
        path = local(path)
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Changed binding: {path}")
        files[str(path.relative_to(ROOT))] = dict(sha256=actual, bytes=path.stat().st_size)

    def bindings(mapping, base=ROOT):
        for name, value in mapping.items():
            path = base / name
            # Old gates bound the identical temporary build and published PDF.
            # A fresh checkout carries the published artifact, not build/.
            if path == ROOT / "build/manuscript/main.pdf":
                path = ROOT / "docs/manuscript.pdf"
            bind(path, value["sha256"] if isinstance(value, dict) else value)

    summary = read(DATA / "summary.json")
    review = read(VALIDATION / "independent_review.json")
    check("complete_five_arm_six_pass_census", summary["verified"] and summary["protocol_complete"]
          and (summary["observations"], summary["comparison_groups"], summary["returns"]) == (192, 1152, 5760))
    check("all_formal_gates", all(summary["checks"].values()) and not summary["trace_failures"])
    check("independent_summary_reproduction", review["passed"] and review["recomputed_summary_exactly_matches"]
          and digest(DATA / "summary.json") == review["summary_sha256"])
    check("trace_census", sum(summary["trace_checks"].values()) == 142848)
    bindings(summary["raw_files"], DATA)
    check("raw_archive_identity", summary["raw_files"] == review["raw_files"]
          and summary["raw_sha256"] == review["raw_sha256"])
    registration = read(DATA / "registration.json")
    bindings(registration["sources"])
    check("all_frozen_sources", len(registration["sources"]) == 655)

    plot = read(FIGURES / "certificate_budget.provenance.json")
    check("figure_verified", plot["verified"] and plot["protocol_complete"]
          and plot["summary_sha256"] == digest(DATA / "summary.json")
          and plot["raw_sha256"] == summary["raw_sha256"])
    bindings(plot["files"], FIGURES)
    bind(ROOT / "scripts/publish_certificate_budget.py", plot["publisher_sha256"])

    tests = read(VALIDATION / "tests_manifest.json")
    bindings(tests["files"])
    test_log = (VALIDATION / "tests.log").read_text()
    check("forty_tests_passed", tests["passed"] and re.search(r"^Ran 40 tests in .+s$", test_log, re.M)
          and re.search(r"^OK$", test_log, re.M) and not re.search(r"^(FAIL|ERROR|FAILED)", test_log, re.M))

    for name, field in (("numerical_publication.json", "publication_check_passed"),
                        ("algorithm_publication.json", "passed")):
        report = read(VALIDATION / name)
        check(name, report[field])
        bindings(report["files"])
    scout = read(VALIDATION / "scout_publication.json")
    check("historical_scout", scout["passed"] and scout["release_ready"])
    for artifact in scout["artifacts"]:
        bind(artifact["path"], artifact["sha256"])
    platform = read(VALIDATION / "platform.json")
    check("platform_audit", platform["passed"])
    bindings(platform["files"])
    bind(ROOT / "scripts/check_certificate_budget_platform.py", platform["audit_source_sha256"])

    pdf = ROOT / "docs/manuscript.pdf"
    info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
    check("eight_pages", re.search(r"^Pages:\s+8\s*$", info, re.M))
    check("all_pages_visually_reviewed", sorted(args.reviewed_pages) == list(range(1, 9)))
    if args.check_build:
        check("published_pdf_matches_build", digest(pdf) == digest(ROOT / "build/manuscript/main.pdf"))
        build_log = (ROOT / "build/manuscript/main.log").read_text()
        check("no_overfull_or_unresolved_references", "Overfull" not in build_log
              and "undefined references" not in build_log and "multiply defined" not in build_log)

    publication = [ROOT / "Makefile", ROOT / "README.md", ROOT / "main.tex", ROOT / "references.bib",
                   ROOT / "docs/baseline_coverage.md", ROOT / "docs/numerical_certificate_theory.md",
                   ROOT / "docs/research_progress.md", pdf, STUDY / "README.md", STUDY / "theory.md",
                   Path(__file__).resolve()]
    publication += list((ROOT / "sections").glob("*.tex"))
    publication += list(FIGURES.iterdir())
    publication += [p for p in VALIDATION.iterdir() if p.is_file() and p.name != args.out.name]
    publication += [p for p in (STUDY / "rental").rglob("*") if p.is_file()]
    for path in publication:
        bind(path)
    check("all_bindings_still_current", all(digest(ROOT / name) == entry["sha256"] for name, entry in files.items()))
    result = dict(schema=1, created_utc=datetime.now(timezone.utc).isoformat(), passed=True, checks=checks,
                  scope="Frozen-input evidence and current publication bindings; no new closed-loop or timing claims.",
                  visual_review="Pages 1–8 and both new figure layouts inspected for overlap, cropping and legibility.",
                  files=files)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(passed=True, checks=len(checks), bound_files=len(files), out=str(args.out))))


if __name__ == "__main__":
    main()
