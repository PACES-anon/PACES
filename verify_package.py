"""Check the delivery inventory and the correspondence between both hover input representations."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def main():
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink():
            raise ValueError(f"Unsafe archive path: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"File digest differs: {name}")
    audit = "experiments/gc_lifetime_confirmation/rental/audit"
    records = load(f"{audit}/inputs.json")
    exported = load("examples/archived_hover/data/inputs.json")
    fields = ("state", "previous_controls", "elapsed_stages")
    if len(records) != 144 or len(exported) != 144:
        raise ValueError("Expected 144 records")
    for i, (raw, portable) in enumerate(zip(records, exported)):
        if portable["id"] != i or any(raw[k] != portable[k] for k in fields):
            raise ValueError(f"Canonical and portable inputs differ at record {i}")
    first = sum(row["previous_controls"] is None for row in records)
    unique = len({row["input_sha256"] for row in records})
    if (first, unique) != (48, 120):
        raise ValueError("Frozen input population differs")
    print(f"Verified {len(lines)} files, 144 matched hover inputs, {first} first, "
          f"{len(records)-first} history-restored, {unique} distinct payloads.")


if __name__ == "__main__":
    main()
