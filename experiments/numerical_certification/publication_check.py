"""Bind the numerical-certification publication to its retained evidence.

Post-hoc read-only checks of registered sources, raw/summary/completion linkage,
recorded output identity, the independently regenerated work audit, test logs,
figure exports and the eight-page manuscript. Does not rerun native solvers,
claim new closed-loop evidence, or attribute shared-host timing causally.
"""
import argparse
import ast
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import xml.etree.ElementTree as ET

from .validate_work import validate as validate_work, json_safe

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REQUIRED_GATES = (
    "complete_census", "inputs_unchanged", "all_new_pairs_bitwise",
    "historical_decisions_preserved", "historical_full_paces_identical",
    "verified_scores_identical", "every_exclusion_checked", "every_queue_replays",
    "all_returns_converged", "cross_pass_outputs_identical", "options_unchanged",
    "runtime_unchanged", "normal_gc", "affinity_unchanged", "sources_unchanged",
)
ARMS = ("legacy_full", "legacy_paces", "full", "paces")
NUMERIC_FIELDS = (
    "J", "local_QP_J", "queue", "raw_queue", "raw_controls", "states",
    "nominal_states", "residuals", "initial_controls", "initial_refinement_costates",
    "solver_nominal_J", "common_rollout_J",
)
SCALAR_FIELDS = ("T", "status", "converged", "refinement_qps", "refinement_fallback")
COMPARISONS = {
    "verified_full_paces": ("full", "paces"),
    "historical_full_verified_full": ("legacy_full", "full"),
    "historical_full_paces": ("legacy_full", "legacy_paces"),
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def label(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read(path):
    return json.loads(Path(path).read_text())


def numeric_bits_equal(a, b):
    if isinstance(a, list) or isinstance(b, list):
        return (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)
                and all(numeric_bits_equal(x, y) for x, y in zip(a, b)))
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    try:
        x, y = float(a), float(b)
        return math.isfinite(x) and math.isfinite(y) and struct.pack("!d", x) == struct.pack("!d", y)
    except (TypeError, ValueError, OverflowError):
        return False


def compare_outputs(left, right):
    fields = {}
    for name in NUMERIC_FIELDS:
        a, b = left.get(name), right.get(name)
        fields[name] = (True if name == "initial_refinement_costates" and a is None and b is None
                        else numeric_bits_equal(a, b))
    scalar = {name: left.get(name) == right.get(name) for name in SCALAR_FIELDS}
    for name in ("T", "status", "converged", "refinement_qps"):
        scalar[name] = name in left and name in right and scalar[name]
    return {"fields": fields, "scalar": scalar,
            "bitwise": "error" not in left and "error" not in right
                       and all(fields.values()) and all(scalar.values())}


def pdf_metadata(path):
    completed = subprocess.run(["pdfinfo", str(path)], check=True, capture_output=True, text=True)
    match = re.search(r"^Pages:\s+(\d+)\s*$", completed.stdout, re.MULTILINE)
    if not match:
        raise ValueError("pdfinfo did not report a page count")
    return {"pages": int(match.group(1)), "pdfinfo": completed.stdout.strip()}


def inspect(data, work_path, figure_dir, manuscript):
    data, work_path = Path(data).resolve(), Path(work_path).resolve()
    figure_dir, manuscript = Path(figure_dir).resolve(), Path(manuscript).resolve()
    failures, checks, files = [], Counter(), {}

    def check(name, condition, **details):
        checks[name] += 1
        if not condition:
            failures.append({"check": name, **details})

    def bind(path):
        path = Path(path)
        exists = path.is_file()
        check("artifact_exists", exists, file=label(path))
        if exists:
            files[label(path)] = {"sha256": digest(path), "bytes": path.stat().st_size}
        return exists

    def equal_hash(path, expected, name):
        if bind(path):
            actual = files[label(path)]["sha256"]
            check(name, actual == expected, file=label(path), expected=expected, actual=actual)

    required = ("registration.json", "selection.json", "inputs.json", "summary.json",
                "completion.json", "pairs.jsonl.gz", "comparison.jsonl.gz", "timing_rows.json",
                "setup.json", "closed.json")
    for name in required:
        bind(data/name)
    reg, selection = read(data/"registration.json"), read(data/"selection.json")
    summary, completion = read(data/"summary.json"), read(data/"completion.json")
    inputs = read(data/"inputs.json")
    raw_hash = digest(data/"pairs.jsonl.gz")
    summary_hash = digest(data/"summary.json")
    check("raw_summary_digest", summary.get("raw_sha256") == raw_hash)
    # This campaign completion record contains summary_sha256, not a files map.
    check("completion_summary_digest", completion.get("summary_sha256") == summary_hash)
    check("completion_verified", completion.get("verified") is True)
    equal_hash(data/"inputs.json", reg["inputs_sha256"], "registered_inputs_digest")
    equal_hash(data/"selection.json", reg["selection_sha256"], "registered_selection_digest")
    check("formal_census", reg.get("passes") == 6 and len(inputs) == 144
          and summary.get("observations") == 144 and summary.get("pairs") == 864
          and summary.get("excluded_candidates") == 4428)
    check("summary_verified_and_complete", summary.get("verified") is True
          and summary.get("protocol_complete") is True)
    check("exact_gate_census", set(summary.get("checks", {})) == set(REQUIRED_GATES))
    for name in REQUIRED_GATES:
        check("formal_gate", summary.get("checks", {}).get(name) is True, gate=name)

    source_checks = []
    for name, expected in sorted(reg["sources"].items()):
        path = ROOT/name
        if not path.is_file():
            check("registered_source_digest", False, file=name, expected=expected, actual=None)
            source_checks.append({"file": name, "matched": False})
            continue
        actual = digest(path)
        check("registered_source_digest", actual == expected, file=name,
              expected=expected, actual=actual)
        source_checks.append({"file": name, "expected": expected, "actual": actual,
                              "matched": expected == actual})
    for name, expected in selection.get("sources", {}).items():
        check("selected_source_in_registry", reg["sources"].get(name) == expected, file=name)

    numerical_files = None
    for node in ast.parse((HERE/"run.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name)
                and t.id == "NUMERICAL_FILES" for t in node.targets):
            numerical_files = ast.literal_eval(node.value)
    explicit_sources = set(selection.get("sources", {}))
    if numerical_files is not None:
        explicit_sources.update(label(HERE/name) for name in numerical_files)
    for path in (Path(__file__), HERE/"validate_work.py"):
        name = label(path)
        bind(path)
        check("posthoc_checker_outside_frozen_sources",
              numerical_files is not None and name not in reg["sources"]
              and name not in explicit_sources, file=name)

    ledger = {}
    with gzip.open(data/"comparison.jsonl.gz", "rt") as stream:
        for line_number, line in enumerate(stream, 1):
            item = json.loads(line)
            key = item["pass"], item["fixture"]
            check("comparison_ledger_unique", key not in ledger, line=line_number)
            ledger[key] = item
    seen, identity_counts, exclusions = set(), Counter(), 0
    with gzip.open(data/"pairs.jsonl.gz", "rt") as stream:
        for line_number, line in enumerate(stream, 1):
            item = json.loads(line)
            key = item["pass"], item["fixture"]
            check("raw_census_unique", key not in seen, line=line_number)
            seen.add(key)
            computed = {name: compare_outputs(item["outputs"][a], item["outputs"][b])
                        for name, (a, b) in COMPARISONS.items()}
            for name, comparison in computed.items():
                identity_counts[name] += comparison["bitwise"]
                check("raw_output_identity", comparison["bitwise"], line=line_number,
                      comparison=name)
            ft = item["outputs"]["full"]["search_trace"][0]
            pt = item["outputs"]["paces"]["search_trace"][0]
            same_score = ft["selected_upper_score"] == pt["selected_upper_score"]
            scores = {s["N"]: s["verified_cost_upper"] for s in ft["solved"]}
            valid = all(e["lower"] > e["upper"] and scores[int(n)] > e["upper"]
                        for n, e in pt["excluded"].items())
            exclusions += len(pt["excluded"])
            reconstructed = {"pass": key[0], "fixture": key[1], "comparisons": computed,
                             "verified_score_same": same_score,
                             "exclusions": len(pt["excluded"]), "all_exclusions_valid": valid}
            check("comparison_ledger_matches_raw", ledger.get(key) == reconstructed,
                  line=line_number, pass_index=key[0], fixture=key[1])
            check("raw_verified_scores_same", same_score, line=line_number)
            check("raw_exclusions_pass_recorded_scores", valid, line=line_number)
    expected_keys = {(p, i) for p in range(6) for i in range(144)}
    check("raw_and_ledger_census", seen == set(ledger) == expected_keys)
    check("independent_identity_totals", all(identity_counts[name] == 864 for name in COMPARISONS))
    check("independent_exclusion_total", exclusions == 4428 == summary["excluded_candidates"])

    bind(work_path)
    work = read(work_path)
    regenerated_work = validate_work(data)
    check("work_audit_regenerates", work == regenerated_work)
    check("work_audit_passed", work.get("audit_passed") is True and not work.get("failures")
          and work.get("records") == 864 and work.get("audited_new_mode_requests") == 1728)
    check("work_raw_and_source_binding",
          work["provenance"]["raw_sha256"] == raw_hash
          and work["provenance"]["registration_sha256"] == digest(data/"registration.json")
          and work["provenance"]["inputs_sha256"] == digest(data/"inputs.json")
          and work["provenance"]["script_sha256"] == digest(HERE/"validate_work.py")
          and work["provenance"]["script_in_frozen_registration"] is False
          and work["provenance"]["script_in_explicit_source_map"] is False)

    test_logs, test_total = [], 0
    for name, expected_count in (("tests.log", 29), ("regressions.log", 19)):
        path = HERE/"validation"/name
        bind(path)
        text = path.read_text()
        counts = [int(n) for n in re.findall(r"^Ran (\d+) tests? in .+s$", text, re.MULTILINE)]
        ok = bool(re.search(r"^OK\s*$", text, re.MULTILINE))
        bad = bool(re.search(r"^(FAILED|ERROR:|FAIL:)", text, re.MULTILINE))
        check("test_log_success", counts == [expected_count] and ok and not bad, file=label(path))
        test_total += sum(counts)
        test_logs.append({"file": label(path), "test_counts": counts, "ok": ok, "failed_marker": bad})
    check("recorded_test_total", test_total == 48)
    reproduction = HERE/"validation/report_reproduction.log"
    bind(reproduction)
    log_checks = json.loads(reproduction.read_text().strip())
    check("report_reproduction_gates_match", log_checks == summary["checks"])

    stem = "numerical_certification"
    provenance_path = figure_dir/f"{stem}.provenance.json"
    bind(provenance_path)
    provenance = read(provenance_path)
    check("figure_summary_raw_binding", provenance.get("summary_sha256") == summary_hash
          and provenance.get("raw_sha256") == raw_hash)
    check("figure_gate_binding", provenance.get("checks") == summary["checks"]
          and provenance.get("summary_verified") is True
          and provenance.get("protocol_complete") is True)
    equal_hash(HERE/"figure.py", provenance["figure_script_sha256"], "figure_generator_digest")
    equal_hash(ROOT/provenance["rendering"]["font"], provenance["rendering"]["font_sha256"],
               "figure_font_digest")
    expected_exports = {f"{stem}.{suffix}" for suffix in ("pdf", "png", "svg", "csv", "caption.txt")}
    check("figure_export_census", set(provenance["files"]) == expected_exports)
    for name, expected_hash in sorted(provenance["files"].items()):
        equal_hash(figure_dir/name, expected_hash, "figure_export_digest")
    fig_pdf = pdf_metadata(figure_dir/f"{stem}.pdf")
    check("figure_pdf_one_page", fig_pdf["pages"] == 1)
    png = (figure_dir/f"{stem}.png").read_bytes()
    check("figure_png_signature", png[:8] == b"\x89PNG\r\n\x1a\n" and png[12:16] == b"IHDR")
    png_size = struct.unpack("!II", png[16:24])
    check("figure_png_dimensions", min(png_size) > 0, width=png_size[0], height=png_size[1])
    check("figure_svg_root", ET.parse(figure_dir/f"{stem}.svg").getroot().tag.endswith("svg"))
    groups = {(g["pass"], g["arm"]): g for g in summary["per_pass"]}
    with (figure_dir/f"{stem}.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    check("figure_csv_census", len(csv_rows) == 24
          and {(int(r["pass"])-1, r["arm"]) for r in csv_rows} == set(groups))
    for row in csv_rows:
        key = int(row["pass"])-1, row["arm"]
        group = groups[key]
        check("figure_csv_request_count", int(row["requests"]) == group["count"] == 144,
              pass_index=key[0], arm=key[1])
        for family in ("wall_ms", "cpu_ms", "certificate_ms"):
            for stat in ("median", "p95", "max"):
                check("figure_csv_quantile_exact", float(row[f"{family}_{stat}"]) == group[family][stat],
                      pass_index=key[0], arm=key[1], statistic=f"{family}.{stat}")
        for name in ("proposal_qps", "interval_checks", "upper_checks"):
            check("figure_csv_work_exact", int(row[name]) == group[name],
                  pass_index=key[0], arm=key[1], field=name)
        check("figure_csv_qp_ratio", float(row["proposal_qps_per_request"])
              == group["proposal_qps"]/group["count"], pass_index=key[0], arm=key[1])
        for budget in (50, 100):
            valid = group["valid_by_deadline"][str(budget)]
            check("figure_csv_deadline_exact",
                  int(row[f"valid_by_{budget}_ms"]) == valid
                  and float(row[f"valid_by_{budget}_ms_percent"]) == 100.*valid/group["count"],
                  pass_index=key[0], arm=key[1], budget_ms=budget)

    theory = ROOT/"docs/numerical_certificate_theory.md"
    method = ROOT/"sections/method.tex"
    paper_section = ROOT/"sections/numerical_certification.tex"
    for path in (theory, method, paper_section, ROOT/"main.tex", ROOT/"references.bib", manuscript):
        bind(path)
    theory_text, method_text = theory.read_text(), method.read_text()
    check("theory_contract_sections_present",
          all(name in theory_text for name in ("Theorem A:", "Theorem B:", "Theorem C:",
              "Corollary C1:", "No asynchronous closed-loop equivalence", "Trace correspondence")))
    check("maintext_proofs_present",
          all(f"Proposition {n}" in method_text for n in (3, 4, 5))
          and method_text.count("\\textit{Proof.}") >= 5)
    manuscript_info = pdf_metadata(manuscript)
    check("manuscript_eight_pages", manuscript_info["pages"] == 8)
    build_pdf = ROOT/"build/manuscript/main.pdf"
    equal_hash(build_pdf, digest(manuscript), "published_pdf_matches_current_build")
    extracted = subprocess.run(["pdftotext", str(manuscript), "-"], check=True,
                               capture_output=True, text=True).stdout
    normalized = re.sub(r"\s+", " ", extracted)
    check("manuscript_contains_numerical_audit", "Verified numerical interface." in normalized
          and all(value in normalized for value in ("864", "4,428", "8.36", "10.44")))
    check("manuscript_discloses_offline_scope", "offline audit" in normalized.lower()
          and "shared soar" in normalized.lower())

    per_pass = []
    for p in range(6):
        full, paces = groups[p, "full"], groups[p, "paces"]
        check("observed_p95_regression_retained", paces["wall_ms"]["p95"] > full["wall_ms"]["p95"],
              pass_index=p)
        check("observed_median_improvement_retained",
              paces["wall_ms"]["median"] < full["wall_ms"]["median"], pass_index=p)
        check("candidate_work_counts_retained", full["proposal_qps"] == 1008
              and paces["proposal_qps"] == 270, pass_index=p)
        per_pass.append({"pass": p, "verified_full_p95_ms": full["wall_ms"]["p95"],
                         "verified_paces_p95_ms": paces["wall_ms"]["p95"],
                         "observed_p95_change_percent":
                             100.*(paces["wall_ms"]["p95"]/full["wall_ms"]["p95"]-1),
                         "verified_full_median_ms": full["wall_ms"]["median"],
                         "verified_paces_median_ms": paces["wall_ms"]["median"]})
    check("declared_shared_soar_offline_scope", reg.get("host") == "soar"
          and reg.get("affinity") == [23] and "shared host" in reg.get("scope", "").lower()
          and "offline" in reg.get("scope", "").lower()
          and "No new closed-loop" in summary.get("scope", ""))
    check("all_recorded_deadline_counts_retained",
          all(g["valid_by_deadline"]["50"] == g["valid_by_deadline"]["100"] == 144
              for g in summary["per_pass"]))

    return {
        "schema": 1, "posthoc": True, "publication_check_passed": not failures,
        "scope": "Retained same-input offline audit on shared soar CPU 23; no exclusive-host, "
                 "onboard, fresh closed-loop, or hard-deadline claim. All six measured P95 "
                 "regressions are retained. Competing workloads are not excluded, so this "
                 "run does not identify how much of the P95 change is caused by the algorithm.",
        "verification_limits": [
            "Rechecks recorded binary64 outputs, counts and artifact hashes; does not rerun native solvers.",
            "The independent work audit is regenerated from all raw records.",
            "The 48 test results are bound to retained successful logs, not re-executed here.",
            "The checker does not re-prove interval arithmetic or visually re-review figure layout.",
        ],
        "command": "python3 -B -m experiments.numerical_certification.publication_check "
                   "--data experiments/numerical_certification/data "
                   "--out experiments/numerical_certification/validation/publication.json",
        "checker": {"file": label(__file__), "sha256": digest(__file__),
                    "outside_frozen_registry": label(__file__) not in reg["sources"]},
        "formal_evidence": {"registered_sources": len(source_checks), "gates": summary["checks"],
                            "raw_records": len(seen), "identity_counts": dict(identity_counts),
                            "exclusions": exclusions, "raw_sha256": raw_hash,
                            "summary_sha256": summary_hash,
                            "completion_link": "summary_sha256 only; no completion files map assumed"},
        "work_audit": {"file": label(work_path), "regenerated_identically": work == regenerated_work,
                       "requests": work["audited_new_mode_requests"],
                       "check_evaluations": sum(work["checks"].values()),
                       "failure_count": len(work["failures"])},
        "test_evidence": {"total": test_total, "logs": test_logs},
        "figure": {"directory": label(figure_dir), "png_size": list(png_size),
                   "pdf_pages": fig_pdf["pages"], "csv_rows": len(csv_rows)},
        "manuscript": {"file": label(manuscript), "pages": manuscript_info["pages"],
                       "extracted_text_sha256": hashlib.sha256(extracted.encode()).hexdigest()},
        "observed_timing": per_pass, "checks": dict(sorted(checks.items())),
        "failures": failures, "registered_source_digests": source_checks, "files": files,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=HERE/"validation/work.json")
    parser.add_argument("--figure", type=Path,
                        default=ROOT/"presentation/supplementary/numerical_certification")
    parser.add_argument("--manuscript", type=Path, default=ROOT/"docs/manuscript.pdf")
    args = parser.parse_args(argv)
    result = inspect(args.data, args.work, args.figure, args.manuscript)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(json_safe(result), indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps({"passed": result["publication_check_passed"],
                      "check_evaluations": sum(result["checks"].values()),
                      "failures": len(result["failures"]), "out": label(args.out)}, sort_keys=True))
    return 0 if result["publication_check_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
