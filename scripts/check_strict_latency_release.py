"""Bind the complete strict-latency study and explicitly reviewed publication.

This is a release gate, not another measurement or native replay. Independent
platform/statistics proofs must already pass. Superseded historical manuscript
hashes are disclosed separately; historical numerical artifacts are still bound.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
STUDY = ROOT/"experiments/strict_latency"
FIGURE_NAMES = ("strict_latency", "strict_latency_paper", "strict_latency_components")
CHECKERS = tuple("scripts/check_strict_latency_"+name+".py"
                 for name in ("platform", "statistics", "release"))
DIAGNOSTICS = ("scripts/diagnose_strict_latency_audit.py",
               "scripts/diagnose_strict_latency_closed_loop.py")
# Only editorial artifacts are superseded. No historical measurement, solver,
# certificate, test or scientific figure hash is waived by this list.
SUPERSEDED_EDITORIAL = {
    "Makefile", "README.md", "main.tex", "references.bib",
    "docs/manuscript.pdf", "build/manuscript/main.pdf",
    "docs/baseline_coverage.md", "docs/research_progress.md",
} | {str(p.relative_to(ROOT)) for p in (ROOT/"sections").glob("*.tex")}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Release:
    def __init__(self, hop):
        self.hop = Path(hop).resolve()
        self.checks, self.files, self.external = {}, {}, {}

    def check(self, name, condition):
        self.checks[name] = bool(condition)
        if not condition:
            raise ValueError(name)

    def path(self, name):
        path = Path(name)
        marker = "/outputs/certified-horizon-planning/"
        if path.is_absolute() and not path.is_relative_to(ROOT) and marker in str(path):
            path = ROOT/str(path).split(marker, 1)[1]
        if not path.is_absolute():
            path = ROOT/path
        if not path.is_relative_to(ROOT) and str(path).endswith("/hop/systems.py"):
            path = self.hop/"systems.py"
        path = path.resolve()
        if not path.is_relative_to(ROOT) and path != self.hop/"systems.py":
            raise ValueError("Release path escapes the repository and declared HOP source")
        return path

    def bind(self, name, expected=None):
        path = self.path(name)
        sha = digest(path)
        if expected is not None and sha != expected:
            raise ValueError("Changed artifact: "+str(path))
        item = {"sha256":sha, "bytes":path.stat().st_size}
        if path.is_relative_to(ROOT):
            self.files[str(path.relative_to(ROOT))] = item
        else:
            self.external[str(path)] = item
        return sha

    def read(self, name):
        self.bind(name)
        return json.loads(self.path(name).read_text())

    def bindings(self, values, base=ROOT):
        for name, value in values.items():
            self.bind(Path(base)/name, value["sha256"] if isinstance(value,dict) else value)

    def tree(self, directory, out):
        directory = self.path(directory)
        self.check("archive_directory_exists:"+str(directory.relative_to(ROOT)), directory.is_dir())
        for path in sorted(directory.rglob("*")):
            if (path.is_file() and path.resolve() != Path(out).resolve()
                    and "__pycache__" not in path.parts and path.name != ".DS_Store"
                    and path.suffix != ".pyc"):
                self.bind(path)

    def stable(self):
        for name,item in self.files.items():
            self.check("stable:"+name,digest(ROOT/name) == item["sha256"])
        for name,item in self.external.items():
            self.check("stable_external:"+name,digest(name) == item["sha256"])


def predeclared_physical(e, campaign, registration, legacy, report, publication):
    route = report["physical_verification"]
    extra = route.get("supplemental") or {}
    proof = e.read(campaign/"supplemental/summary.json")
    supplement = e.read(campaign/"supplemental/registration.json")
    legacy_sha = e.bind(campaign/"data/validation.json")
    proof_sha = e.bind(campaign/"supplemental/summary.json")
    e.check("explicit_predeclared_route", route["route"] == "supplemental_predeclared"
        and route["independently_reconstructed"] is True
        and extra.get("predeclared") is True and extra.get("posthoc") is False
        and extra.get("legacy_verdict_preserved") is True
        and extra.get("independently_reconstructed") is True and extra["summary"] == proof
        and extra["summary_sha256"] == proof_sha)
    e.check("legacy_verdict_retained",proof["legacy_validation_verified"] is legacy["verified"]
        and proof["legacy_validation_preserved"] is True and proof["legacy_validation_sha256"] == legacy_sha
        and route["legacy"]["verified"] is legacy["verified"]
        and route["legacy"]["validation_sha256"] == legacy_sha
        and publication["legacy_physical_validation_verified"] is legacy["verified"]
        and publication["legacy_physical_validation_sha256"] == legacy_sha)
    e.check("predeclared_source_membership",proof["supplemental_source_hashes"] == supplement["supplemental_source_hashes"]
        and supplement["original_sources"] == registration["sources"]
        and all(registration["sources"].get(k) == v for k,v in proof["supplemental_source_hashes"].items()))
    e.check("predeclared_native_physical_proof",proof["verified"] is True
        and proof["complete_physical_validation"] is True and all(v is True for v in proof["checks"].values())
        and publication["physical_verification_route"] == route["route"]
        and publication["supplemental_predeclared"] is True
        and publication["supplemental_validation_sha256"] == proof_sha)
    e.bindings(proof["supplemental_source_hashes"])


def regression_evidence(e, validation):
    manifest = e.read(validation/"tests_manifest.json")
    log_path = validation/"tests.log"
    log = log_path.read_text()
    count = re.findall(r"^Ran (\d+) tests in .+s$",log,re.M)
    current_tests = sorted((ROOT/"tests").glob("test_strict_latency*.py"))
    # Discovery does not execute tests, native solves, or measurement code.
    suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern="test_strict_latency*.py")
    discovered = suite.countTestCases()
    def leaves(group):
        for test in group:
            if isinstance(test,unittest.TestSuite):
                yield from leaves(test)
            else:
                yield test
    required = {str(p.relative_to(ROOT)) for p in current_tests} | set(CHECKERS) | set(DIAGNOSTICS)
    required.add(str(log_path.relative_to(ROOT)))
    e.check("complete_current_regression_manifest",manifest["passed"] is True
        and discovered > 0 and count and int(count[-1]) == manifest["tests"] >= discovered
        and required <= set(manifest["files"])
        and re.search(r"^OK$",log,re.M) and not re.search(r"^(FAIL|ERROR|FAILED)",log,re.M)
        and not any(type(test).__name__ == "_FailedTest" for test in leaves(suite)))
    e.bindings(manifest["files"])
    return {"recorded_tests":manifest["tests"],"current_strict_latency_tests":discovered,
            "current_test_files":len(current_tests)}


def diagnostic_evidence(e, validation, campaign):
    """Admit complete descriptive records and their producer/raw bindings."""
    same = e.read(validation/"same_input_tail_diagnostic.json")
    paired = {row["cohort"]:row for row in same["paired"]}
    expected_counts = {"all":864,"cold":288,"warm":576}
    e.check("diagnostic_same_input_verified",same["verified"] is True
        and same["summary_discrepancies"] == [] and len(same["paired"]) == 3
        and set(paired) == set(expected_counts)
        and all(paired[k]["pairs"] == paired[k]["bitwise_pairs"] ==
                paired[k]["same_refinement_work_pairs"] == count for k,count in expected_counts.items()))
    groups = {(r["pass"],r["arm"],r["cohort"]):r["count"] for r in same["groups"]}
    expected_groups = {(p,arm,cohort):count if p is None else count//6
        for p in (None,*range(6)) for arm in ("full","previous_paces","paces")
        for cohort,count in expected_counts.items()}
    e.check("diagnostic_all_864_groups_2592_returns",len(groups) == len(same["groups"]) == 63
        and groups == expected_groups)
    summary = e.read(campaign/"audit/summary.json")
    audit_files = {str((campaign/"audit"/name).relative_to(ROOT)) for name in summary["raw_files"]}
    audit_files.update(str((campaign/"audit"/name).relative_to(ROOT))
                       for name in ("summary.json","inputs.json","registration.json"))
    audit_files.update((DIAGNOSTICS[0],CHECKERS[1]))
    e.check("diagnostic_same_input_source_census",set(same["files"]) == audit_files
        and summary["comparison_groups"] == 864 and summary["returns"] == 2592)
    e.bindings(same["files"])

    closed = e.read(validation/"closed_loop_tail_diagnostic.json")
    e.check("diagnostic_all_960_physical_episodes",closed["raw_census_verified"] is True
        and closed["population"] == {"immediate":192,"measured":768})
    outcomes = {(r["kind"],r["phase"],r["budget_ms"],r["mode"]):r["episodes"]
                for r in closed["outcomes"]}
    modes = ("fixed_refined","full","previous_paces","paces")
    wanted = {("immediate","primary",0,m):48 for m in modes}
    wanted.update({("measured",p,b,m):48 for p in ("primary","reverse") for b in (50,100) for m in modes})
    e.check("diagnostic_physical_outcome_census",len(outcomes) == len(closed["outcomes"]) == 20
        and outcomes == wanted and sum(outcomes.values()) == 960)
    physical_files = {DIAGNOSTICS[1],CHECKERS[1],"scripts/check_certificate_closed_loop_statistics.py"}
    for kind,count in (("immediate",192),("measured",768)):
        directory = campaign/"data"/kind
        manifest = e.read(directory/"manifest.json")
        e.check("diagnostic_physical_manifest:"+kind,manifest["episodes"] == manifest["expected_episodes"] == count)
        physical_files.add(str((directory/"manifest.json").relative_to(ROOT)))
        physical_files.update(str((directory/a["file"]).relative_to(ROOT)) for a in manifest["archives"])
    e.check("diagnostic_physical_source_census",set(closed["files"]) == physical_files)
    e.bindings(closed["files"])
    return {"same_input_groups":864,"same_input_returns":2592,"physical_episodes":960,
        "source_maps_checked":True,"scope":"Complete saved descriptive censuses and producer/raw hashes; independent platform/statistics and native physical proof remain mandatory"}


def historical_evidence(e):
    directory = ROOT/"experiments/certificate_closed_loop/validation"
    result = {}
    for name,flag in (("numerical_publication.json","publication_check_passed"),
                      ("algorithm_publication.json","passed"),("scout_publication.json","passed")):
        proof = e.read(directory/name)
        e.check("historical_verdict:"+name,proof[flag] is True
            and (name != "scout_publication.json" or proof["release_ready"] is True))
        values = (proof["files"] if name != "scout_publication.json" else
                  {item["path"]:item["sha256"] for item in proof["artifacts"]})
        replaced,retained = {},0
        for raw_name,value in values.items():
            path = e.path(raw_name)
            key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            old_sha = value["sha256"] if isinstance(value,dict) else value
            if key in SUPERSEDED_EDITORIAL:
                # Binding the new file is not a claim that the historical
                # checker accepted this new manuscript or editorial content.
                current = ROOT/"docs/manuscript.pdf" if key == "build/manuscript/main.pdf" else path
                replaced[key] = {"historical_sha256":old_sha,"current_sha256":e.bind(current),
                                 "scope":"Superseded editorial artifact; current release review applies"}
            else:
                e.bind(path,old_sha)
                retained += 1
        result[name] = {"proof_sha256":e.bind(directory/name),"retained_artifacts":retained,
                        "superseded_editorial_artifacts":replaced,
                        "scope":"Historical verdict retained; numerical/data/figure hashes rechecked, no fresh historical measurement or manuscript approval inferred"}
    return result


def review_publication(e, pages, figures, check_build, validation=None):
    pdf = ROOT/"docs/manuscript.pdf"
    metadata = subprocess.check_output(["pdfinfo",str(pdf)],text=True)
    e.check("eight_pages",re.search(r"^Pages:\s+8\s*$",metadata,re.M))
    e.check("all_pages_reviewed",sorted(pages) == list(range(1,9)))
    e.check("all_figure_layouts_reviewed",sorted(figures) == sorted(FIGURE_NAMES))
    if check_build:
        # Compare the actual transient build, without making that ignored path
        # a required release artifact or substituting the published PDF for it.
        built_sha = digest(ROOT/"build/manuscript/main.pdf")
        e.check("build_matches_published_pdf",e.bind(pdf) == built_sha)
        log_path = ROOT/"build/manuscript/main.log"
        actual_log = log_path.read_bytes()
        if validation is None:
            raise ValueError("A portable validation directory is required for the build log")
        archived_log = e.path(validation)/"manuscript_build.log"
        archived_log.parent.mkdir(parents=True,exist_ok=True)
        if not archived_log.exists():
            with archived_log.open("xb") as stream:
                stream.write(actual_log)
        e.check("archived_build_log_matches_actual",archived_log.read_bytes() == actual_log
            and e.bind(archived_log) == digest(log_path))
        log = actual_log.decode()
        e.check("clean_layout_references","Overfull" not in log and "undefined references" not in log
            and "multiply defined" not in log and not re.search(r"(?:Citation|Reference) .+ undefined",log))


def check_release(*,campaign,validation,figures,hop,out,reviewed_pages=(),reviewed_figures=(),check_build=False):
    from experiments.strict_latency import run
    e = Release(hop)
    campaign,validation,figures = (e.path(p) for p in (campaign,validation,figures))
    registration = e.read(campaign/"data/registration.json")
    legacy = e.read(campaign/"data/validation.json")
    identity = e.read(campaign/"audit/summary.json")
    report = e.read(campaign/"report/all.json")
    publication = e.read(campaign/"report/publication.json")
    predeclared_physical(e,campaign,registration,legacy,report,publication)
    e.check("complete_physical_census",registration["smoke"] is False
        and registration["expected_episodes"] == report["episodes"] == 960
        and registration["expected_scheduled_releases"] == report["scheduled_releases"] == 19200)
    e.check("complete_same_input_identity",identity["verified"] is True and identity["protocol_complete"] is True
        and (identity["observations"],identity["comparison_groups"],identity["returns"]) == (144,864,2592))
    selected = e.read(STUDY/"selection.json")
    e.check("report_admitted",report["publication_ready"] is True and publication["ready"] is True
        and report["study"] == publication["study"] == registration["study"] == "strict_latency"
        and report["implementation_selection"] == registration["implementation_selection"] == selected
        and publication["data_registration_sha256"] == e.bind(campaign/"data/registration.json"))
    sources = run.source_map()
    e.check("current_complete_numerical_closure",len(sources) > 661 and registration["sources"] == sources)
    e.bindings(sources)
    e.bindings(publication["files"],campaign/"report")
    e.bindings(publication["report_sources"])
    e.check("complete_report_file_census",set(publication["files"]) == {
        str(p.relative_to(campaign/"report")) for p in (campaign/"report").rglob("*")
        if p.is_file() and p.name != "publication.json"})
    e.check("component_tables_admitted",{"timing_components.json","timing_components.csv"} <= set(publication["files"]))

    platform,statistics = (e.read(validation/name) for name in ("platform.json","statistics.json"))
    e.check("independent_platform_admitted",platform["passed"] is True and platform["formal_evidence"] is True
        and platform["smoke"] is False and platform["supplemental_route"] is True
        and platform["original_physical_validation_verified"] is legacy["verified"]
        and platform["exclusive_physical_host_verified"] is False and platform["physical_host_exclusive"] is None)
    e.bind(ROOT/CHECKERS[0],platform["audit_source_sha256"])
    e.check("independent_statistics_admitted",statistics["passed"] is True and statistics["verified"] is True
        and statistics["study"] == "strict_latency" and statistics["component_statistics"]["verified"] is True
        and statistics["same_input_cold_schedule"]["verified"] is True)
    e.bind(ROOT/CHECKERS[1],statistics["sources"]["strict_latency_statistics_sha256"])
    for proof in (platform,statistics):
        e.bindings(proof["files"])
        e.check("independent_current_campaign_bound:"+str(proof is statistics),
            str((campaign/"data/registration.json").relative_to(ROOT)) in proof["files"]
            and str((campaign/"audit/summary.json").relative_to(ROOT)) in proof["files"])

    figure = e.read(figures/"provenance.json")
    e.check("figures_admitted",figure["ready"] is True and figure["study"] == "strict_latency"
        and figure["report_publication_sha256"] == e.bind(campaign/"report/publication.json")
        and figure["plot_data_sha256"] == e.bind(campaign/"report/plot_data.json")
        and figure["identity_audit_sha256"] == e.bind(campaign/"audit/summary.json")
        and figure["physical_verification_route"] == "supplemental_predeclared"
        and figure["legacy_physical_validation_verified"] is legacy["verified"]
        and figure["legacy_physical_validation_sha256"] == e.bind(campaign/"data/validation.json")
        and figure["supplemental_validation_sha256"] == e.bind(campaign/"supplemental/summary.json"))
    expected = {name+suffix for name in FIGURE_NAMES for suffix in (".pdf",".png",".svg",".caption.txt")}
    expected.update(("strict_latency.csv","RESULTS.md"))
    e.check("figure_file_census",set(figure["files"]) == expected
        and {p.name for p in figures.iterdir() if p.is_file()} == expected | {"provenance.json"})
    e.bindings(figure["files"],figures)
    e.bindings(figure["figure_sources"])
    e.bindings(figure["report_sources"])
    tests = regression_evidence(e,validation)
    diagnostics = diagnostic_evidence(e,validation,campaign)
    historical = historical_evidence(e)
    review_publication(e,reviewed_pages,reviewed_figures,check_build,validation)
    current = [ROOT/name for name in ("Makefile","README.md","main.tex","references.bib","docs/manuscript.pdf",
        "docs/baseline_coverage.md","docs/research_progress.md","docs/strict_latency_design.md",*CHECKERS,*DIAGNOSTICS)]
    current += list((ROOT/"sections").glob("*.tex"))
    current += list((ROOT/"tests").glob("test_strict_latency*.py"))
    current += [STUDY/"README.md",STUDY/"protocol.md",STUDY/"selection.json"]
    for path in current: e.bind(path)
    for directory in (campaign,STUDY/"smoke",STUDY/"engineering",validation,figures):
        e.tree(directory,out)
    e.stable()
    return {"schema":1,"created_utc":datetime.now(timezone.utc).isoformat(),"passed":True,
        "study":"strict_latency","checks":e.checks,"files":e.files,"external_sources":e.external,
        "source_count":len(sources),"regression_tests":tests,"diagnostics":diagnostics,"historical_evidence":historical,
        "original_physical_validation_verified":legacy["verified"],"physical_verification_route":"supplemental_predeclared",
        "exclusive_physical_host_verified":False,"physical_host_exclusive":None,
        "scope":"Complete source-bound simulation, raw identity, independent statistics, native proof and reviewed current publication; no new measurement",
        "visual_review":{"manuscript_pages":list(reviewed_pages),"figure_layouts":list(reviewed_figures),
            "attestation":"Caller explicitly inspected legibility, overlap and cropping; the gate does not infer visual review from hashes"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--hop",type=Path,required=True)
    parser.add_argument("--campaign",type=Path,default=STUDY/"rental")
    parser.add_argument("--validation",type=Path,default=STUDY/"validation")
    parser.add_argument("--figures",type=Path,default=ROOT/"presentation/supplementary/strict_latency")
    parser.add_argument("--reviewed-pages",nargs="*",type=int,default=[])
    parser.add_argument("--reviewed-figures",nargs="*",choices=FIGURE_NAMES,default=[])
    parser.add_argument("--check-build",action="store_true")
    args = parser.parse_args()
    if args.out.exists(): raise FileExistsError("Preserve earlier release verdicts; choose a fresh output")
    try:
        result = check_release(**vars(args))
    except Exception as exc:
        result = {"schema":1,"study":"strict_latency","passed":False,"error":str(exc),
                  "script_sha256":digest(__file__),"created_utc":datetime.now(timezone.utc).isoformat()}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("passed","source_count","error") if k in result}))
    if not result["passed"]: raise SystemExit(1)


if __name__ == "__main__":
    main()
