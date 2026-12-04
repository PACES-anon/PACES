"""Re-register the original two large-offset scheduled cells in adjacent balanced pairs."""
from collections import Counter
from hashlib import sha256
import json

ARCHIVE_SHA = "9d0a3dfe3433869be7d6ebb0283efffeb28a1cf408f5d0fdb042e876038fb622"
ARMS = ("optimized_paces", "fixed30")


def design(registration):
    raw = registration.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Different starting-state registration")
    original = json.loads(raw)
    rows = [r for r in original["episodes"] if r["family"] == "registered"
            and r["queue_timing"] == "fixed_activation" and r["deadline_ms"] in (50, 100)]
    by_ms = {ms: {r["start_id"] for r in rows if r["deadline_ms"] == ms} for ms in (50, 100)}
    if len(rows) != 24 or len(by_ms[50]) != 12 or by_ms[50] != by_ms[100]:
        raise ValueError("Expected the same original 12 starts at each deadline")
    episodes = []
    counts = Counter()
    for block, row in enumerate(rows):
        ms = row["deadline_ms"]
        n = counts[ms]
        counts[ms] += 1
        for within, arm in enumerate(ARMS if n % 2 == 0 else reversed(ARMS)):
            episodes.append(dict(row, original_order=row["order"], original_episode_id=row["episode_id"],
                                 arm=arm, order=len(episodes), block=block, group_block=n,
                                 within_pair=within, episode_id=arm + "-" + row["episode_id"]))
    return dict(original_registration_sha256=ARCHIVE_SHA, arms=list(ARMS),
                starts=[s for s in original["starts"] if s["start_id"] in by_ms[50]], episodes=episodes,
                analysis=original["analysis"], cycle=original["cycle"],
                execution="Separate live HOP feedback episodes; four-motor values go to memory on the board.",
                schedule="Original start/condition order, adjacent pairs, alternating arm order within deadline (6 AB and 6 BA).")
