"""Render only the independently verified strict-runtime campaign; preserve every group and tail."""
import argparse
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType

from experiments.strict_latency import figure as prior_figure
from . import _reuse, report

_engine = _reuse.load("figure")
# Reuse the unchanged panel renderer with the names of THIS study. The original
# strict_latency report object and its labels remain untouched.
_draw = prior_figure.draw_components
draw_components = FunctionType(_draw.__code__, dict(_draw.__globals__, report=report), _draw.__name__)


def load_verified_report(path):
    path = Path(path)
    pub = report.read(path / "publication.json")
    report.require_study(pub)
    expected = {"plot_data.json", "all.json", "timing_components.csv", "timing_components.json", "paper_table.tex"}
    artifacts = {str(p.relative_to(path)) for p in path.rglob("*")
                 if p.is_file() and p != path / "publication.json"}
    if not expected <= artifacts or set(pub.get("files", {})) != artifacts:
        raise ValueError("Incomplete strict_runtime report artifact manifest")
    if any(pub.get("report_sources", {}).get(k) != v for k, v in report.source_hashes().items()):
        raise ValueError("Missing or changed runtime reporting source")
    metrics, pub = _engine.load_verified_report(path)
    report.require_study(metrics)
    full = report.read(path / "all.json")
    for field in ("study", "engine_bindings", "registration_sha256", "worker_implementations", "method_labels"):
        if field not in pub or pub[field] != metrics.get(field) or full.get(field) != pub[field]:
            raise ValueError("Published evidence binding differs: " + field)
    if (pub["method_labels"] != report.LABELS or pub.get("data_registration_sha256") != pub["registration_sha256"]
            or full.get("publication_ready") is not True
            or metrics["component_statistics"] != report.read(path / "timing_components.json")):
        raise ValueError("Published measurements or timing components differ from the bound report")
    return metrics, pub


def rows_from_metrics(metrics):
    rows = _engine.rows_from_metrics(metrics)
    groups = {(g["phase"], g["budget_ms"]): g["methods"] for g in metrics["measured_groups"]}
    components = metrics["component_statistics"]["rows"]
    for row in rows:
        p, b, m = row["phase"], row["budget_ms"], row["mode"]
        method = groups[p, b][m]
        stats = method["statistics"]
        if method["label"] != report.LABELS[m] or stats["request_latency_known_count"] != row["submitted"]:
            raise ValueError("Wrong method label or incomplete attempted-request timing")
        for name in ("complete_request", "gc"):
            raw = report.one(components, kind="measured", phase=p, budget_ms=b, mode=m, cohort="all", component=name)
            count = row["submitted"] if name == "complete_request" else stats["gc_collection_ms_count"]
            if (raw["requests"] != row["submitted"] or raw["available"] != count
                    or raw["available"] + raw["missing"] != raw["requests"]):
                raise ValueError("Raw component request coverage differs: " + name)
            for key, raw_key, stats_key in (
                ("p95_ms", "p95_ms", "requests_p95_ms" if name == "complete_request" else "gc_collection_ms_p95"),
                ("maximum_ms", "maximum_ms", "requests_max_ms" if name == "complete_request" else "gc_collection_ms_max"),
            ):
                value, other = raw[raw_key], stats[stats_key]
                if ((value is None) != (other is None) or
                        value is not None and (value < 0 or not isclose(value, other, rel_tol=1e-12, abs_tol=1e-12))):
                    raise ValueError("Raw component and full population disagree: " + name + "/" + key)
            row["request_maximum_ms" if name == "complete_request" else "gc_maximum_ms"] = raw["maximum_ms"]
        row.update(requests_with_gc=stats["requests_with_gc"], gc_collections=stats["gc_collection_count"],
                   gc_known_requests=stats["gc_known_requests"], gc_timed_requests=stats["gc_collection_ms_count"],
                   gc_p95_ms=stats["gc_collection_ms_p95"], gc_p99_ms=stats["gc_collection_ms_p99"])
    return rows


def results_text(rows, metrics):
    def num(x):
        return "unavailable" if x is None else f"{x:.3f}"
    lines = ["# Strict runtime: delayed nonlinear hover", "", *[
        metrics["disclosures"][key] + "\n" for key in ("methods", "population", "resources", "latency", "first_command")
    ], "![Measured closed-loop comparison](strict_runtime_paper.png)", "",
        "[All methods and costs](strict_runtime.pdf) · [First/later components](strict_runtime_components.pdf) · "
        "[Unrounded data](strict_runtime.csv) · [Provenance](provenance.json)", "",
        "| Order | Budget (ms) | Method | Attempted | P95 (ms) | First P95 (ms) | First installed ≤5 ms / flights | Success / flights | Effective delivery (%) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    def key(r):
        return [r["phase"], str(r["budget_ms"]), r["label"]]
    def table(columns):
        return "| " + " | ".join(map(str, columns)) + " |"
    for r in rows:
        lines.append(table(key(r) + [r["submitted"], num(r["request_p95_ms"]), num(r["first_request_p95_ms"]),
            f"{r['first_5ms_count']}/{r['episodes']}", f"{r['successes']}/{r['episodes']}",
            num(r["effective_delivery_percent"])]))
    lines += ["", "## Conditional executed cost", "", metrics["disclosures"]["execution_cost"] +
        " Values are 100 × (paired method cost sum / paired Fixed SQP cost sum − 1); intervals use 1,000 paired start-cluster draws.", "",
        "| Order | Budget (ms) | Method | Complete pairs | Excluded pairs | Cost change (%) [95% CI] |",
        "| --- | ---: | --- | ---: | ---: | ---: |"]
    for r in rows:
        val = r["cost_change_percent_vs_fixed"]
        cost = "unavailable" if val is None else f"{num(val)} [{num(r['cost_change_percent_vs_fixed_low'])}, {num(r['cost_change_percent_vs_fixed_high'])}]"
        lines.append(table(key(r) + [r["paired_complete_cost_cases"], r["incomplete_cost_exclusions"], cost]))
    lines += ["", "## Request and garbage collection tails", "", metrics["disclosures"]["gc"],
        "GC duration quantiles use all requests with GC timing, including reported zero durations. "
        "The duration is the sum of recorded collections within one request.", "",
        "| Order | Budget (ms) | Method | Request max (ms) | Requests with GC / counter known | GC timing known / attempted | GC P95 (ms) | GC P99 (ms) | GC max (ms) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(table(key(r) + [num(r["request_maximum_ms"]), f"{r['requests_with_gc']}/{r['gc_known_requests']}",
            f"{r['gc_timed_requests']}/{r['submitted']}", num(r["gc_p95_ms"]), num(r["gc_p99_ms"]), num(r["gc_maximum_ms"])]))
    physical, identity = metrics["physical_verification"], metrics["same_input"]["summary"]
    lines += ["", "## Independent verification", "",
        "The predeclared verifier replayed complete native queues, independent single-step dynamics, "
        "and all executed trajectories. The original accumulated-forecast verdict remains **" +
        ("passed" if physical["legacy"]["verified"] else "failed") + "**.", "",
        f"The same-input audit restored {identity['observations']} complete inputs for "
        f"{identity['comparison_groups']} balanced comparisons ({identity['returns']} returns). "
        "Both PACES arms matched Full bitwise on the registered comparisons. These offline timings "
        "are separate from measured closed-loop delivery.", "",
        "| Method | Inputs | Returns | Median (ms) | P95 (ms) | Maximum (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in identity["aggregate"]:
        lines.append(table([report.LABELS[r["arm"]], r["cohort"], r["count"],
                            *[num(r["wall_ms"][k]) for k in ("median", "p95", "max")]]))
    return "\n".join(lines) + "\n"


def build(report_path, out):
    report_path, out = Path(report_path), Path(out)
    if out.exists():
        raise FileExistsError("Use a fresh figure output directory")
    metrics, pub = load_verified_report(report_path)
    rows = rows_from_metrics(metrics)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        target = Path(temp) / "figures"
        target.mkdir()
        report.csv_file(target / "strict_runtime.csv", rows)
        _engine.draw(rows, target / "strict_runtime")
        _engine.draw(rows, target / "strict_runtime_paper", paper=True)
        components = draw_components(metrics, target / "strict_runtime_components")
        caption = ("Measured simulation, 48 retained start/condition flights per method and order/budget. "
                   "P/R: primary/reverse order. P95 covers every attempted request. First-command delivery "
                   "counts actual complete queues installed by the first 5 ms control tick. Executed cost "
                   "is conditional on paired full-duration flights; bars show 95% paired start-cluster intervals. "
                   "Open points indicate excluded incomplete pairs; ? indicates unavailable results.\n")
        (target / "strict_runtime.caption.txt").write_text(caption)
        (target / "strict_runtime_paper.caption.txt").write_text(
            "Panels (a,b) show all methods; (c) compares PACES to Fixed SQP. All four cost contrasts "
            "are in the companion figure and CSV.\n" + caption)
        (target / "strict_runtime_components.caption.txt").write_text(
            "First and later requests include failed attempts. Later includes history resets. Search and "
            "native SQP solve durations are separate and their P95s cannot be added. Unrecorded values are omitted.\n" + caption)
        (target / "RESULTS.md").write_text(results_text(rows, metrics))
        files = {p.name: report.digest(p) for p in sorted(target.iterdir()) if p.is_file()}
        sources = (Path(__file__).resolve(), Path(prior_figure.__file__).resolve(),
                   _reuse.ORIGINAL / "figure.py", Path(_reuse.__file__).resolve())
        report.write(target / "provenance.json", {"study": report.STUDY, "ready": True,
            "files": files, "report_publication_sha256": report.digest(report_path / "publication.json"),
            "plot_data_sha256": report.digest(report_path / "plot_data.json"),
            "figure_sources": {str(p.relative_to(_reuse.ROOT)): report.digest(p) for p in sources},
            "report_sources": pub["report_sources"], "registration_sha256": pub["registration_sha256"],
            "physical_verification_route": pub["physical_verification_route"],
            "legacy_physical_validation_verified": pub["legacy_physical_validation_verified"],
            "legacy_physical_validation_sha256": pub["legacy_physical_validation_sha256"],
            "supplemental_validation_sha256": pub["supplemental_validation_sha256"],
            "identity_audit_sha256": metrics["same_input"]["audit_sha256"], "component_figure": components})
        target.rename(out)
    return {"rows": len(rows), "files": list(files)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.report, args.out))
