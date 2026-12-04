"""Extract the largest measured request from verified, SHA-bound native archives."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def extract(data, archive, mode):
    manifest = read(data / "flight-manifest.json")
    registration = read(data / "flight-registration.json")
    audit = read(data / "verification.json")
    manifest_sha = digest(data / "flight-manifest.json")
    registration_sha = digest(data / "flight-registration.json")
    csv_sha = digest(data / "requests.csv")
    require(audit["verified"] is True
            and audit["manifest_sha256"] == manifest_sha
            and audit["registration_sha256"] == registration_sha
            and manifest["registration_sha256"] == registration_sha
            and audit["requests_csv_sha256"] == csv_sha,
            "Unverified or unbound compact data")
    with (data / "requests.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = [r for r in rows if r["mode"] == mode and r["wall_ns"]]
    require(bool(selected), "No measured requests for the selected mode")
    peak = max(selected, key=lambda r: int(r["wall_ns"]))
    keys = ("phase", "budget_ms", "mode", "case_id")
    matches = [i for i, task in enumerate(registration["tasks"])
               if all(str(task[k]) == peak[k] for k in keys)]
    require(len(matches) == 1, "Measured flight is not unique in the registration")
    offset = matches[0]
    entry = None
    for candidate in manifest["archives"]:
        if offset < candidate["episodes"]:
            entry = candidate
            break
        offset -= candidate["episodes"]
    require(entry is not None, "Registered flight is absent from the archive manifest")
    path = archive / entry["file"]
    require(path.name == entry["file"] and digest(path) == entry["sha256"],
            "Native archive SHA mismatch")
    with gzip.open(path, "rt") as stream:
        episodes = [json.loads(line) for line in stream]
    require(len(episodes) == entry["episodes"], "Incomplete native archive")
    episode = episodes[offset]
    require(all(str(episode[k]) == peak[k] for k in keys), "Wrong archived flight")
    plans = [p for p in episode["plans"] if p["cycle"] == int(peak["cycle"])]
    require(len(plans) == 1 and plans[0]["wall_ns"] == int(peak["wall_ns"]),
            "Archived request and verified request table disagree")
    plan = plans[0]
    comparison_keys = ("phase", "budget_ms", "case_id", "cycle")
    return dict(
        archive=entry["file"], archive_sha256=entry["sha256"], record_index=offset,
        case_id=episode["case_id"], cycle=plan["cycle"],
        gc={k: v for k, v in plan.items() if k.startswith("gc_")},
        certificate_reuse=plan.get("certificate_reuse"), component_ns=plan.get("component_ns"),
        policy_component_ns=plan.get("policy_component_ns"),
        request_rows=[r for r in rows if all(r[k] == peak[k] for k in comparison_keys)],
        flight_manifest_sha256=manifest_sha, requests_csv_sha256=csv_sha,
        source_sha256=digest(Path(__file__)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--mode", default="optimized")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = extract(args.data, args.archive, args.mode)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Extracted {args.mode}: {result['case_id']} cycle {result['cycle']}")
