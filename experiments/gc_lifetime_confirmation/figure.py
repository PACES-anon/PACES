"""Render inherited measured endpoints into distinct, source-bound artifacts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType
from . import _reuse, report

_engine = _reuse.load("figure", _reuse.RUNTIME)
_original_text = _engine.results_text
# Preserve the frozen renderer's data and layout, replacing its one candidate title.
_draw = _engine._engine.draw
_title = "PACES vs fixed SQP"
_candidate = report.LABELS["paces"]
_panel_title = _candidate + "\nvs fixed SQP"
if _draw.__code__.co_consts.count(_title) != 1:
    raise ValueError("Inherited compact cost title changed")
_engine._engine.draw = FunctionType(
    _draw.__code__.replace(co_consts=tuple(_panel_title if value == _title else value
                                         for value in _draw.__code__.co_consts)),
    _draw.__globals__, _draw.__name__, _draw.__defaults__, _draw.__closure__)


def results_text(rows, metrics):
    text = _original_text(rows, metrics).replace("Strict runtime: delayed nonlinear hover",
        "Worker cleanup: delayed nonlinear hover").replace("strict_runtime", "gc_lifetime_confirmation")
    return text + "\nThe compact cost panel compares " + _candidate + " with Fixed SQP.\n"


_engine.results_text = results_text


def build(report_path, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Use a fresh confirmation figure directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "figures"
        result = _engine.build(report_path, stage)
        for path in list(stage.glob("strict_runtime*")):
            path.rename(path.with_name(path.name.replace("strict_runtime", "gc_lifetime_confirmation")))
        caption_path = stage / "gc_lifetime_confirmation_paper.caption.txt"
        caption = caption_path.read_text()
        scope = "(c) compares PACES to Fixed SQP"
        if caption.count(scope) != 1:
            raise ValueError("Inherited compact cost caption changed")
        caption_path.write_text(caption.replace(scope, "(c) compares " + _candidate + " to Fixed SQP"))
        provenance = report.read(stage / "provenance.json")
        provenance["paper_cost_panel"] = {"mode": "paces", "label": _candidate,
                                           "title": _panel_title, "comparator": report.LABELS["fixed_refined"]}
        provenance["files"] = {p.name: report.digest(p) for p in stage.iterdir()
                               if p.is_file() and p.name != "provenance.json"}
        provenance["figure_sources"][str(Path(__file__).relative_to(_reuse.ROOT))] = report.digest(__file__)
        report.write(stage / "provenance.json", provenance)
        stage.rename(out)
    return {"rows": result["rows"], "files": sorted(provenance["files"])}


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.report, args.out))
