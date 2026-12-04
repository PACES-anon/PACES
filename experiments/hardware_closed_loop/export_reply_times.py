"""Rebuild the Fig. 5 request-level timing data from the formal-48 board archive.

Usage: python export_reply_times.py /path/to/formal-48 [--check]

Episode is the registered start number within its family. Request is the one-based
ordinal among submissions in that episode. Durations include invalid replies.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from math import isclose
from pathlib import Path
from statistics import quantiles
from tempfile import NamedTemporaryFile


DATA = Path(__file__).resolve().parent / "data" / "orangepi_paired_48"
FIELDS = ("family", "deadline_ms", "episode", "request", "cohort", "elapsed_ns")
COHORTS = {
    "first": "first_request",
    "restored": "history_restored",
    "later_without_history": "subsequent_without_history",
}


def export(archive):
    summary = json.loads((DATA / "summary.json").read_bytes())
    registration = (DATA / "registration.json").read_bytes()
    if hashlib.sha256(registration).hexdigest() != summary["registration_sha256"]:
        raise ValueError("registration digest differs from the verified summary")

    rows = []
    samples = defaultdict(list)
    submitted = Counter()
    episode_counts = Counter()
    for assignment in json.loads(registration)["episodes"]:
        if assignment["queue_timing"] != "fixed_activation":
            continue
        name = assignment["episode_id"]
        packed = (archive / "measure" / "episodes" / name / "trace.json.gz").read_bytes()
        if hashlib.sha256(packed).hexdigest() != summary["trace_sha256"][name]:
            raise ValueError(f"{name}: raw trace digest differs from the verified summary")
        trace = json.loads(gzip.decompress(packed))
        if trace["episode_id"] != name or trace["registration_sha256"] != summary["registration_sha256"]:
            raise ValueError(f"{name}: trace does not match the registered episode")
        family, deadline = assignment["family"], assignment["deadline_ms"]
        start = int(assignment["start_id"].rsplit("-", 1)[1])
        episode_counts[family, deadline] += 1
        plans = (plan for plan in trace["plans"] if "history" in plan)
        for request, plan in enumerate(plans, 1):
            if request == 1:
                cohort = "first"
            elif plan["history"] is None:
                cohort = "later_without_history"
            else:
                cohort = "restored"
            key = (family, deadline, cohort)
            submitted[key] += 1
            if "reply_received_ns" in plan:
                elapsed = plan["reply_received_ns"] - plan["release_ns"]
                samples[key].append(elapsed)
                rows.append((family, deadline, start, request, cohort, elapsed))

    for condition in summary["conditions"]:
        family, deadline = condition["family"], condition["deadline_ms"]
        if episode_counts[family, deadline] != condition["planned_pairs"]:
            raise ValueError(f"{family}/{deadline}: unexpected episode count")
        timings = condition["arms"]["fixed_activation"]["request_timing"]
        for cohort, report_name in COHORTS.items():
            key = (family, deadline, cohort)
            report = timings[report_name]
            expected = report["release_to_reply_ms"]
            values = samples[key]
            if submitted[key] != report["submitted"] or len(values) != expected["n"]:
                raise ValueError(f"{key}: submission or reply count mismatch")
            if values:
                percentiles = quantiles(values, n=100, method="inclusive")
                for index in (50, 95):
                    ms = percentiles[index - 1] / 1e6
                    if not isclose(ms, expected[f"p{index}_ms"], rel_tol=0, abs_tol=1e-10):
                        raise ValueError(f"{key}: P{index} differs from the archived value")

    content = io.StringIO()
    writer = csv.writer(content, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(sorted(rows))
    return content.getvalue().encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=DATA / "reply_times.csv")
    parser.add_argument("--check", action="store_true", help="compare with the existing CSV")
    args = parser.parse_args()
    data = export(args.archive)
    if args.check:
        if args.output.read_bytes() != data:
            parser.exit(1, "CSV differs from the verified board traces\n")
    else:
        with NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
            staged = Path(f.name)
            try:
                f.write(data)
                f.flush()
                staged.replace(args.output)
            finally:
                staged.unlink(missing_ok=True)
    print(f"{args.output}: {len(data.splitlines()) - 1} replies")


if __name__ == "__main__":
    main()
