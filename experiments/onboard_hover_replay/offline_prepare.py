"""Build checksum-bound offline kits from existing local files; never download.

Use ``source --out KIT`` for the minimal repository snapshot, then
``kit --downloads DOWNLOADS --legacy LEGACY --out KIT`` to add ARM dependencies.
Both commands accept --check for a read-only verification of saved artifacts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import shutil
import subprocess
import tarfile
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[2]
HERE = Path("experiments/onboard_hover_replay")
AUDIT = Path("experiments/gc_lifetime_confirmation/rental/audit")
REGISTRATION_SHA256 = "ecf2b03dcb107ab2c9c6e26bc542f2ce58ccd8f8bc95fbe786822c7599e579c0"
INPUTS_SHA256 = "85acef3138c776946287042c0de056690bf6329954ee8b1ca5b5be9d72697901"
ACADOS_SHA256 = "3448187ffb5df8358e85fb2878ce94c732e0f818869947dcd8fd2bd6ec9abdca"
ACADOS_COMMIT = "503364817c872d474ab5bed219c26760ac267769"
HOP_SHA256 = "894cd91fda587756aec6b8e08a7dd1f7879a9cdce9b6285e140bd87f0fea1d00"
HOP_COMMIT = "6efd35e2b468b1e4e07f1c177b15129a9d56516f"
SYSTEMS_SHA256 = "300037af8cefede1699101232e204366ec41221ac74056f26753a49ee00aea52"
PYTHON_SHA256 = "95c01982c9fcb9d95b0acfdb5eb8a6e0099dd11edf062314a474228d93f2b765"
RENDERER_SHA256 = "17db270e2f21f25bfb994d0eaea9e0481f3c2dd081030f959c254b8862df4453"
LIBC_DEB = "libc6_2.35-0ubuntu3.18_arm64.deb"
LIBC_SHA256 = "552390697756c005f8eff39b03392b2d8c6e148420c3e237d779fb44e54b5e72"
EXTRA_FILES = (
    AUDIT / "registration.json", AUDIT / "inputs.json",
    Path("experiments/numerical_certification/data/registration.json"),
    Path("experiments/numerical_certification/data/selection.json"),
    Path("experiments/rental_hover_repeat/frozen_inputs.py"),
    Path("scripts/prepare_hop.py"), Path("scripts/reproduce_paces.py"),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def dumps(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def relative_file(root, relative):
    name = PurePosixPath(str(relative))
    require(not name.is_absolute() and ".." not in name.parts, f"Unsafe source path: {name}")
    path = root / str(name)
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
            f"Missing or nonregular source: {name}")
    return path


def source_inventory(root=ROOT):
    """Return the immutable 721-file numerical closure plus an explicit adapter whitelist."""
    root = Path(root).resolve()
    registration = relative_file(root, AUDIT / "registration.json")
    require(sha256(registration) == REGISTRATION_SHA256, "Historical source registration changed")
    require(sha256(relative_file(root, AUDIT / "inputs.json")) == INPUTS_SHA256,
            "Historical 144-input archive changed")
    registered = json.loads(registration.read_text())["provenance"]["sources"]
    require(len(registered) == 721, "Expected the registered 721-file closure")
    paths = set(registered) | {str(p) for p in EXTRA_FILES}
    paths.update(str(p.relative_to(root)) for p in root.glob("requirements*.txt"))
    paths.update(str(p.relative_to(root)) for p in (root / HERE).iterdir()
                 if p.is_file() and p.suffix in {".py", ".md", ".sh"})
    # Keep package initializers without recursively including datasets or builds.
    for name in list(paths):
        for parent in Path(name).parents:
            if str(parent) != "." and (root / parent / "__init__.py").is_file():
                paths.add(str(parent / "__init__.py"))
    files, sizes = {}, {}
    for name in sorted(paths):
        path = relative_file(root, name)
        files[name], sizes[name] = sha256(path), path.stat().st_size
        require(name not in registered or files[name] == registered[name],
                f"Registered numerical source changed: {name}")
    return {"schema": 1, "kind": "onboard_minimal_source_snapshot",
            "registered_source_count": len(registered), "registered_sources": registered,
            "historical_registration_sha256": REGISTRATION_SHA256,
            "historical_inputs_sha256": INPUTS_SHA256,
            "files": files, "file_sizes": sizes,
            "whitelist": "721 registered sources; explicit frozen inputs/registries and runtime helpers; root requirements; onboard .py/.md/.sh; parent package initializers",
            "scope": "No whole repository, Git history, build trees, x86 native binaries, or historical measured-output archives are recursively included. Small numerical data explicitly bound by the original 721-source registration remain included."}


def checksums(files):
    return "".join(f"{value}  {name}\n" for name, value in sorted(files.items()))


def verify_source_bundle(root, out, *, current=True):
    manifest = json.loads((out / "source_manifest.json").read_text())
    inventory = {k:v for k,v in manifest.items() if k != "archive_sha256"}
    if current:
        require(inventory == source_inventory(root), "Source snapshot is stale; regenerate before final source freeze")
    require(sha256(out / "repo-source.tar.gz") == manifest["archive_sha256"], "Source archive hash differs")
    require((out / "repo.SHA256SUMS").read_text() == checksums(inventory["files"]), "Source checksum list differs")
    require(json.loads((out / "numerical_sources.json").read_text()) == inventory["registered_sources"],
            "Registered numerical source list differs")
    seen = set()
    with tarfile.open(out / "repo-source.tar.gz", "r:gz") as archive:
        for member in archive:
            require(member.isfile() and member.name in inventory["files"] and member.name not in seen,
                    f"Unexpected source archive member: {member.name}")
            data = archive.extractfile(member).read()
            require(len(data) == inventory["file_sizes"][member.name]
                    and hashlib.sha256(data).hexdigest() == inventory["files"][member.name],
                    f"Archived source changed: {member.name}")
            seen.add(member.name)
    require(seen == set(inventory["files"]), "Source archive is incomplete")
    return manifest


def make_source_bundle(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    inventory = source_inventory(root)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "repo-source.tar.gz.partial"
    with partial.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as zipped:
            with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for name, expected in inventory["files"].items():
                    path = relative_file(root, name)
                    data = path.read_bytes()
                    require(hashlib.sha256(data).hexdigest() == expected, f"Source changed while packing: {name}")
                    member = tarfile.TarInfo(name)
                    member.size, member.mode = len(data), 0o755 if path.stat().st_mode & 0o111 else 0o644
                    member.mtime, member.uid, member.gid = 0, 0, 0
                    member.uname = member.gname = ""
                    archive.addfile(member, io.BytesIO(data))
    partial.replace(out / "repo-source.tar.gz")
    manifest = inventory | {"archive_sha256": sha256(out / "repo-source.tar.gz")}
    (out / "source_manifest.json").write_text(dumps(manifest))
    (out / "repo.SHA256SUMS").write_text(checksums(inventory["files"]))
    (out / "numerical_sources.json").write_text(dumps(inventory["registered_sources"]))
    return verify_source_bundle(root, out)


def native_header(data, label, *, required=False):
    if data[:4] == b"\x7fELF":
        require(len(data) >= 20 and data[4:6] == b"\x02\x01"
                and int.from_bytes(data[18:20], "little") == 183,
                f"Non-AArch64 ELF in offline dependencies: {label}")
        return True
    require(not required, f"Expected native AArch64 ELF: {label}")
    require(data[:4] not in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe"),
            f"macOS native binary in offline dependencies: {label}")
    return False


def git(*args):
    env = os.environ | {"GIT_ALLOW_PROTOCOL": "file", "GIT_TERMINAL_PROMPT": "0",
                        "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    try:
        return subprocess.check_output(["git", *map(str, args)], env=env, stderr=subprocess.PIPE, timeout=60)
    except subprocess.CalledProcessError as error:
        raise ValueError(error.stderr.decode(errors="replace").strip()) from error


def verify_legacy_sources(legacy):
    """Verify immutable source archives and Git objects without executing their code."""
    acados, hop = legacy / "acados-source.tar.gz", legacy / "hop.bundle"
    require(sha256(acados) == ACADOS_SHA256 and sha256(hop) == HOP_SHA256,
            "Legacy acados/HOP source hashes differ")
    links, git_links, file_count = [], {}, 0
    with tempfile.TemporaryDirectory(prefix="paces-offline-git-") as temporary:
        temporary = Path(temporary)
        with tarfile.open(acados, "r:gz") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                require(not name.is_absolute() and ".." not in name.parts and name.parts[0] == "acados-source",
                        f"Unsafe acados archive name: {name}")
                if member.issym():
                    # This source checkout contains one historical, unused bibliography link.
                    # Record it; never follow or extract links during local verification.
                    links.append({"path": str(name), "target": member.linkname})
                elif member.isfile():
                    file_count += 1
                    stream = archive.extractfile(member)
                    header = stream.read(20)
                    require(header[:4] != b"\x7fELF" and header[:4] not in
                            (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"),
                            f"Compiled native binary in acados source archive: {name}")
                    if ".git" in name.parts:
                        data = header + stream.read()
                        target = temporary / str(name)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
                        if name.name == ".git":
                            git_links[str(name.parent)] = data.decode().strip().removeprefix("gitdir: ")
                else:
                    require(member.isdir(), f"Special acados archive member: {name}")
        main_git = temporary / "acados-source/.git"
        # Packed-only checkouts can have empty refs directories. Recreate those
        # directory entries omitted by our regular-file-only extraction.
        for head in main_git.rglob("HEAD"):
            if (head.parent / "config").is_file():
                (head.parent / "refs").mkdir(exist_ok=True)
        require(git("--git-dir", main_git, "rev-parse", "HEAD").decode().strip() == ACADOS_COMMIT,
                "acados Git HEAD differs")
        git("--git-dir", main_git, "fsck", "--connectivity-only", "--no-reflogs")
        submodules = {}
        pending = [("acados-source", main_git)]
        while pending:
            base, gitdir = pending.pop()
            for line in git("--git-dir", gitdir, "ls-tree", "-r", "HEAD").decode().splitlines():
                metadata, path = line.split("\t", 1)
                if not metadata.startswith("160000 "):
                    continue
                expected = metadata.split()[2]
                working = str(PurePosixPath(base) / path)
                require(working in git_links, f"Missing source submodule: {working}")
                relative = posixpath.normpath(posixpath.join(working, git_links[working]))
                require(relative.startswith("acados-source/.git/"), "Submodule Git path escapes source archive")
                child = temporary / relative
                require(git("--git-dir", child, "rev-parse", "HEAD").decode().strip() == expected,
                        f"Submodule revision differs: {working}")
                submodules[working.removeprefix("acados-source/")] = expected
                pending.append((working, child))
        bare = temporary / "hop.git"
        git("init", "--bare", "--quiet", bare)
        git("--git-dir", bare, "bundle", "verify", hop.resolve())
        bundle_heads = git("--git-dir", bare, "bundle", "unbundle", hop.resolve()).decode().splitlines()
        require(bundle_heads == [HOP_COMMIT + " HEAD"], "HOP bundle revision differs")
        # The original frozen bundle contains one commit/tree and intentionally
        # omits its parent history. Unpack its objects and declare the boundary
        # in this disposable verifier; do not rewrite the source bundle.
        (bare / "shallow").write_text(HOP_COMMIT + "\n")
        git("--git-dir", bare, "fsck", "--connectivity-only", "--no-reflogs", HOP_COMMIT)
        require(hashlib.sha256(git("--git-dir", bare, "show", f"{HOP_COMMIT}:systems.py")).hexdigest()
                == SYSTEMS_SHA256, "HOP dynamics source differs")
    return {"acados_commit": ACADOS_COMMIT, "acados_submodules": dict(sorted(submodules.items())),
            "acados_regular_files": file_count, "acados_source_symlinks_not_followed": links,
            "hop_commit": HOP_COMMIT, "hop_systems_sha256": SYSTEMS_SHA256,
            "hop_history": "One frozen shallow commit; parent history absent from original bundle",
            "scope": "Checksum-pinned source archives; Git HEAD, submodule gitlinks, connectivity and HOP dynamics checked. No source archive native binary is admitted."}


def verify_renderer_compat(downloads):
    """Bind each compatibility file to the pinned Ubuntu package, not a host copy.

    Local preparation requires ar and a tar reader supporting zstd (macOS bsdtar
    does). The target only receives gzip and never needs to unpack the deb.
    """
    deb = downloads / LIBC_DEB
    require(sha256(deb) == LIBC_SHA256, "Official renderer compatibility package changed")
    members = subprocess.check_output(["ar", "t", str(deb)], timeout=30).decode().splitlines()
    require("data.tar.zst" in members, "Unexpected Ubuntu package layout")
    data = subprocess.check_output(["ar", "p", str(deb), "data.tar.zst"], timeout=30)
    files = {}
    with tempfile.TemporaryDirectory(prefix="paces-renderer-compat-") as temporary:
        payload = Path(temporary) / "data.tar.zst"
        payload.write_bytes(data)
        with tarfile.open(downloads / "renderer-compat.tar.gz", "r:gz") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                require(not name.is_absolute() and ".." not in name.parts
                        and (str(name).startswith("lib/aarch64-linux-gnu")
                             or str(name) == "usr/share/doc/libc6/copyright"),
                        f"Unexpected compatibility path: {name}")
                if member.isdir():
                    continue
                require(member.isfile() and str(name) not in files, f"Nonregular compatibility file: {name}")
                content = archive.extractfile(member).read()
                official = subprocess.check_output(
                    ["tar", "-xOf", str(payload), "./" + str(name)], timeout=30)
                require(content == official, f"Compatibility file differs from official deb: {name}")
                if str(name).startswith("lib/"):
                    native_header(content[:20], str(name), required=True)
                files[str(name)] = hashlib.sha256(content).hexdigest()
    require({"lib/aarch64-linux-gnu/libc.so.6", "lib/aarch64-linux-gnu/ld-linux-aarch64.so.1",
             "usr/share/doc/libc6/copyright"} <= files.keys(), "Incomplete renderer compatibility payload")
    return {"official_deb": LIBC_DEB, "official_deb_sha256": LIBC_SHA256, "files": files,
            "scope": "Project-private loader/libraries used solely for untimed t_renderer code generation; not linked into timed planners or installed system-wide"}


def dependency_inventory(downloads, legacy):
    origins = json.loads((downloads / "origins.json").read_text())
    entries = {entry["file"]: entry for entry in origins["files"]}
    require(len(entries) == len(origins["files"]), "Duplicate download origins")
    wheel_names = {str(p.relative_to(downloads)) for p in (downloads / "wheels").glob("*.whl")}
    require(set(entries) == wheel_names | {"python-aarch64.tar.gz", "t_renderer", LIBC_DEB,
                                         "renderer-compat.tar.gz"},
            "Download origin census differs from local artifact census")
    require(entries["python-aarch64.tar.gz"]["sha256"] == PYTHON_SHA256
            and entries["t_renderer"]["sha256"] == RENDERER_SHA256, "Pinned ARM runtime differs")
    native_objects = 0
    for name, entry in entries.items():
        path = relative_file(downloads, name)
        require((entry.get("url", "").startswith("https://")
                 or (name == "renderer-compat.tar.gz" and entry.get("derived_from") == LIBC_DEB))
                and sha256(path) == entry["sha256"],
                f"Downloaded artifact differs from recorded upstream hash: {name}")
        if name.endswith(".whl"):
            require("aarch64" in name or name.endswith("-any.whl"), f"Non-ARM wheel: {name}")
            with zipfile.ZipFile(path) as wheel:
                require(wheel.testzip() is None, f"Corrupt wheel: {name}")
                for member in wheel.infolist():
                    if not member.is_dir():
                        with wheel.open(member) as stream:
                            native_objects += native_header(stream.read(20), f"{name}:{member.filename}")
    native_header((downloads / "t_renderer").read_bytes()[:20], "t_renderer", required=True)
    with tarfile.open(downloads / "python-aarch64.tar.gz", "r:gz") as archive:
        executable_seen = version_seen = False
        for member in archive:
            path = PurePosixPath(member.name)
            require(not path.is_absolute() and ".." not in path.parts and path.parts[0] == "python",
                    "Unsafe standalone Python archive path")
            if member.isfile():
                stream = archive.extractfile(member)
                header = stream.read(20)
                native_objects += native_header(header, member.name)
                if member.name == "python/bin/python3.12":
                    executable_seen = native_header(header, member.name, required=True)
                if member.name == "python/include/python3.12/patchlevel.h":
                    data = header + stream.read()
                    version_seen = b'#define PY_VERSION              "3.12.15"' in data
        require(executable_seen and version_seen, "Standalone Python is not the pinned ARM 3.12.15 install")
    for name, expected, url in (
        ("acados-source.tar.gz", ACADOS_SHA256, "https://github.com/acados/acados/tree/" + ACADOS_COMMIT),
        ("hop.bundle", HOP_SHA256, "https://github.com/rap-lab-org/public_HOP_horizon_optimal_tutorial/tree/" + HOP_COMMIT)):
        entries[name] = {"file": name, "sha256": expected, "url": url,
                         "origin_kind": "Existing local Git-source archive; URL identifies pinned upstream revision, not a downloaded tarball URL"}
    return entries, {"arm_native_objects_checked": native_objects,
                     "renderer_compat": verify_renderer_compat(downloads),
                     "source_git": verify_legacy_sources(legacy)}


def make_kit(root, downloads, legacy, out, *, check=False):
    root, downloads, legacy, out = map(lambda p: Path(p).resolve(), (root, downloads, legacy, out))
    # A preliminary source snapshot can start native compilation; --check also
    # requires the current complete adapter sources before the final run freeze.
    source = verify_source_bundle(root, out, current=check)
    entries, validation = dependency_inventory(downloads, legacy)
    for name, entry in entries.items():
        target = out / name
        origin = (legacy if name in {"acados-source.tar.gz", "hop.bundle"} else downloads) / name
        if not check and (not target.is_file() or sha256(target) != entry["sha256"]):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)
        require(target.is_file() and sha256(target) == entry["sha256"], f"Kit dependency missing or altered: {name}")
    files = {name: {"sha256": entry["sha256"], "bytes": (out / name).stat().st_size,
                    "origin": entry} for name, entry in sorted(entries.items())}
    for name in ("repo-source.tar.gz", "repo.SHA256SUMS", "source_manifest.json", "numerical_sources.json"):
        files[name] = {"sha256": sha256(out / name), "bytes": (out / name).stat().st_size,
                       "origin": "Locally generated checksum-bound source snapshot"}
    files["download-origins.json"] = {"sha256": sha256(downloads / "origins.json"),
                                      "bytes": (downloads / "origins.json").stat().st_size,
                                      "origin": "Recorded upstream URLs and verified download hashes"}
    manifest = {"schema": 1, "kind": "offline_aarch64_python312_kit", "files": files,
                "source_files": source["files"], "validation": validation,
                "scope": "Local packaging only. No downloads, native compilation, target login, simulator or benchmark."}
    manifest_text = dumps(manifest)
    sha_files = {name: entry["sha256"] for name, entry in files.items()}
    sha_files["kit_manifest.json"] = hashlib.sha256(manifest_text.encode()).hexdigest()
    if check:
        require((out / "kit_manifest.json").read_text() == manifest_text, "Kit manifest changed")
        require((out / "SHA256SUMS").read_text() == checksums(sha_files), "Kit checksum census changed")
        require(sha256(out / "download-origins.json") == sha_files["download-origins.json"], "Download origin manifest changed")
    else:
        shutil.copyfile(downloads / "origins.json", out / "download-origins.json")
        (out / "kit_manifest.json").write_text(manifest_text)
        (out / "SHA256SUMS").write_text(checksums(sha_files))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("source", "kit"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--downloads", type=Path, default=ROOT / "build/onboard-20261122/downloads")
    parser.add_argument("--legacy", type=Path, default=ROOT / "build/clean-rental-500f8f6/ready-x86")
    args = parser.parse_args()
    if args.action == "kit":
        manifest = make_kit(args.root, args.downloads, args.legacy, args.out, check=args.check)
        print(dumps({"verified": True, "kit_files": len(manifest["files"]),
                     "bytes": sum(x["bytes"] for x in manifest["files"].values()),
                     "output": str(args.out.resolve())}))
        return
    manifest = verify_source_bundle(args.root, args.out) if args.check else make_source_bundle(args.root, args.out)
    print(dumps({"verified": True, "files": len(manifest["files"]),
                 "registered_sources": manifest["registered_source_count"],
                 "uncompressed_bytes": sum(manifest["file_sizes"].values()),
                 "archive_sha256": manifest["archive_sha256"], "output": str(args.out.resolve())}))


if __name__ == "__main__":
    main()
