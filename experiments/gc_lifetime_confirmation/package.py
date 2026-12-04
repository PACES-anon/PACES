"""Prepare a source-only, separately hashed kit; never connect to or start a rental."""
import argparse
import json
from pathlib import Path
import subprocess
import tarfile
from . import _reuse, run, gate


def stage(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Keep existing packages; use a fresh output directory")
    sources = run.source_map()
    files = {_reuse.ROOT / name for name in sources}
    known = subprocess.check_output(["git", "-C", str(_reuse.ROOT), "ls-files", "-z",
                                     "experiments", "reproduction", "scripts"], text=True).split("\0")
    files.update(_reuse.ROOT / name for name in known if name and
                 (Path(name).suffix in {".py", ".c", ".cpp", ".h", ".hpp", ".sh", ".patch"}
                  or Path(name).name in {"inputs.json", "selection.json", "CMakeLists.txt"}))
    files.update(p for p in _reuse.HERE.iterdir() if p.is_file())
    files.update((_reuse.ROOT / "experiments/certificate_budget/rental/data/candidate_manifest.json",
                  _reuse.ROOT / "experiments/certificate_closed_loop/rental/data/registration.json",
                  _reuse.ROOT / "experiments/strict_latency/rental/data/registration.json",
                  _reuse.ROOT / "tests/test_gc_lifetime_confirmation.py"))
    admission = _reuse.HERE / "eligibility.json"
    if admission.exists():
        evidence = run.admission()
        directory = gate.data_path(evidence["development_directory"])
        if not directory.is_relative_to(_reuse.ROOT):
            raise ValueError("Admitted development evidence must be retained under this repository before packaging")
        files.update(directory / name for name in evidence["files"])
    out.mkdir(parents=True)
    with tarfile.open(out / "gc-lifetime-source.tar.gz", "x:gz", compresslevel=2) as archive:
        for path in sorted(files):
            archive.add(path, arcname=str(path.relative_to(_reuse.ROOT)), recursive=False)
    manifest = {str(path.relative_to(_reuse.ROOT)): run.digest(path) for path in sorted(files)}
    run.write(out / "source_manifest.json", {"study": "gc_lifetime_confirmation", "base_sources": 704,
        "admitted": admission.exists(), "numerical_sources": sources, "files": manifest,
        "archive_sha256": run.digest(out / "gc-lifetime-source.tar.gz")})
    return {"files": len(files), "sources": len(sources), "admitted": admission.exists()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.out)))
