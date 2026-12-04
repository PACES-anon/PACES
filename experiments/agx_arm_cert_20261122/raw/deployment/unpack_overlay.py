"""Verify and install a nine-file additive overlay; never replace existing bytes."""
from pathlib import Path
import hashlib
import json
import sys
import tarfile

base = Path("/home/zzxnb/paces-onboard/20261122")
repo = base / "runtime/repo"
archive = base / "hotspot-arm-cert-deploy/source-overlay.tar.gz"
old_manifest_sha256 = "891642aac1eb48d2ccb89c55cd2ffa1b03da956024d96ee80d75b524999cb886"
prefix = "experiments/agx_arm_cert_20261122/"
overlay_names = {prefix + name for name in (
    "PROTOCOL.md", "replay.py", "worker.py", "test_replay.py", "kernels.py",
    "arm_interval.c", "native_probe.py", "probe_environment.c", "endpoint_worker.py")}
extras = {"agx-arm-cert-source-manifest.json", "agx-arm-cert-run-stage.sh"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


require(len(sys.argv) == 2 and len(sys.argv[1]) == 64, "Pass expected archive SHA-256")
require(sha(archive.read_bytes()) == sys.argv[1], "Archive SHA differs")
old = json.loads((repo / "agx-proposal-only-source-manifest.json").read_text())
require(len(old) == 766 and sha(json.dumps(old, sort_keys=True, separators=(",", ":"),
                                        allow_nan=False).encode()) == old_manifest_sha256,
        "Predecessor manifest differs")
for name, expected in old.items():
    require(sha((repo / name).read_bytes()) == expected, "Predecessor changed: " + name)

with tarfile.open(archive) as tar:
    members = tar.getmembers()
    names = [m.name for m in members]
    require(len(names) == len(set(names)) and set(names) == overlay_names | extras,
            "Missing, duplicate or unexpected overlay members")
    pending = {}
    for member in members:
        name = Path(member.name)
        require(member.isfile() and not name.is_absolute() and ".." not in name.parts,
                "Unsafe tar member")
        path = repo / name
        require(all(not p.is_symlink() for p in (path, *path.parents)), "Symlink in target path")
        data = tar.extractfile(member).read()
        require(not path.exists() or path.read_bytes() == data, "Would replace existing bytes: " + str(path))
        pending[member.name] = data
    sources = json.loads(pending["agx-arm-cert-source-manifest.json"])
    require(len(sources) == 775 and set(sources) == set(old) | overlay_names,
            "New source closure differs")
    require(all(sources.get(name) == h for name, h in old.items()), "Old source hashes changed")
    for name in overlay_names:
        require(sha(pending[name]) == sources[name], "Overlay source hash differs: " + name)
    # Complete validation precedes any file creation. Identical preexisting files
    # are accepted for a safe retry, but different files are never overwritten.
    for name, data in pending.items():
        path = repo / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)

for name, expected in sources.items():
    require(sha((repo / name).read_bytes()) == expected, "Installed source hash differs: " + name)
print(json.dumps({"verified_sources": len(sources), "preserved_sources": len(old),
                  "new_sources": len(overlay_names)}), flush=True)
