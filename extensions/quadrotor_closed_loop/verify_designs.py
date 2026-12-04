"""Verify registered kits and their starting states using Python's standard library."""
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
KITS = ("matrix_large_scheduled_50", "matrix_other_seven", "large_scheduled_phase4")


def conditions(registration):
    return Counter((e["family"], e["deadline_ms"], e["queue_timing"], e["arm"])
                   for e in registration["episodes"])


def verify(name):
    kit = ROOT / name
    for line in (kit / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        if hashlib.sha256((kit / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name}/{filename}: source or input checksum mismatch")
    spec = importlib.util.spec_from_file_location("design_" + name, kit / "design.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    registry = json.loads((kit / "registration.json").read_bytes())
    if module.design(kit / "original-registration.json") != registry:
        raise ValueError(f"{name}: design and registration disagree")
    print(f"{name}: {len(registry['starts'])} starts, {len(registry['episodes'])} episodes.")
    return conditions(registry)


def main():
    sys.dont_write_bytecode = True
    first, remaining, focused = (verify(name) for name in KITS)
    if first.keys() & remaining.keys() or len(first + remaining) != 16:
        raise ValueError("Eight conditions and two arms per condition expected")
    if set((first + remaining).values()) != {12} or len(focused) != 4 or set(focused.values()) != {12}:
        raise ValueError("Twelve starts per condition/arm expected")
    with gzip.open(ROOT / KITS[-1] / "reference_requests.jsonl.gz", "rt") as stream:
        ids = [json.loads(line)["id"] for line in stream]
    if len(ids) != 478 or len(set(ids)) != 478:
        raise ValueError("Expected 478 distinct registered request cases")
    print("Checksums, eight-condition pairing, focused registration and 478 replay cases verified.")


if __name__ == "__main__":
    main()
