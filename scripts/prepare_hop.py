"""Fetch or validate the pinned public HOP tutorial for baseline reproduction."""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reproduce_paces import HOP_COMMIT, fetch_hop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out.resolve()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        fetch_hop(path)
    revision = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if revision != HOP_COMMIT or dirty:
        raise ValueError("HOP_SOURCE must be a clean checkout at " + HOP_COMMIT)
    print(path)


if __name__ == "__main__":
    main()
