"""Stage an offline Linux AVX install kit from the pinned source and wheel cache."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from experiments.strict_runtime import run
from experiments.strict_runtime.gc_probe import DEFAULT_DATA, load_incident


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(out, deps, hop, cmake):
    out.mkdir(parents=True)
    root = run.ROOT
    sources = run.source_map()
    files = {root / name for name in sources}
    known = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z",
        "experiments", "reproduction", "scripts", "tests"]).decode().split("\0")
    files.update(root / name for name in known if name and (
        Path(name).suffix in {".py", ".c", ".cpp", ".h", ".hpp", ".sh", ".patch"}
        or Path(name).name in {"inputs.json", "selection.json", "CMakeLists.txt"}))
    files.update(p for p in run.HERE.rglob("*") if p.is_file() and
                 p.suffix in {".py", ".h", ".c", ".sh", ".md"})
    _, _, _, incident = load_incident(DEFAULT_DATA)
    files.update((DEFAULT_DATA/"registration.json", DEFAULT_DATA/"measured/manifest.json",
                  DEFAULT_DATA/"measured"/incident["shard"],
                  root/"experiments/certificate_closed_loop/rental/data/registration.json",
                  root/"experiments/certificate_budget/rental/data/candidate_manifest.json"))
    files.update(p for p in (root/"experiments/strict_latency").glob("*.md"))
    files.update(p for p in (root/"experiments/certificate_closed_loop").glob("*.md"))
    with tarfile.open(out/"repo-source.tar.gz", "x:gz", compresslevel=2) as archive:
        for path in sorted(files):
            archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
    (out/"repo.SHA256SUMS").write_text("".join(
        f"{checksum(p)}  {p.relative_to(root)}\n" for p in sorted(files)))
    (out/"numerical_sources.json").write_text(json.dumps(sources, indent=2, sort_keys=True)+"\n")
    subprocess.run(["git", "-C", str(hop.resolve()), "bundle", "create",
                    str((out/"hop.bundle").resolve()), "HEAD"], check=True)
    shutil.copy2(Path(__file__).with_name("install_rental.sh"), out/"install.sh")
    shutil.copy2(cmake, out/cmake.name)
    wheels = sorted((deps/"linux-wheels").glob("*.whl"))
    if len(wheels) < 25:
        raise RuntimeError("Missing Linux wheel cache")
    checks = [(deps/name,name) for name in ["acados-source.tar.gz","cpython312-linux.tar.gz","t_renderer"]]
    checks.extend((p, str(p.relative_to(deps))) for p in wheels)
    checks.extend((p,p.name) for p in sorted(out.iterdir()))
    (out/"SHA256SUMS").write_text("".join(f"{checksum(p)}  {name}\n" for p,name in checks))
    with tarfile.open(out.parent/"rental-source-kit.tar", "x:") as archive:
        for p in sorted(out.iterdir()):
            archive.add(p, arcname=p.name)
    return len(files), len(sources), len(wheels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out","deps","hop","cmake"):
        parser.add_argument("--"+arg,type=Path,required=True)
    opts=parser.parse_args()
    print(stage(opts.out,opts.deps,opts.hop,opts.cmake))
