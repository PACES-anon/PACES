"""Register the seven remaining conditions with counterbalanced, adjacent planner pairs."""

from collections import Counter
import hashlib
import json

ARCHIVE_SHA = "9d0a3dfe3433869be7d6ebb0283efffeb28a1cf408f5d0fdb042e876038fb622"
ARMS = ("optimized_paces", "fixed30")
PREVIOUS = ("registered", 50, "fixed_activation")


def cell(row):
    return row["family"], row["deadline_ms"], row["queue_timing"]


def design(registration):
    raw = registration.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Original registration fingerprint changed")
    original = json.loads(raw)
    counts = Counter()
    episodes = []
    for row in original["episodes"]:
        group = cell(row)
        if group == PREVIOUS:
            continue
        block = len(episodes) // 2
        group_block = counts[group]
        counts[group] += 1
        for within, arm in enumerate(ARMS if group_block % 2 == 0 else reversed(ARMS)):
            episodes.append(dict(row, original_order=row["order"], original_episode_id=row["episode_id"],
                                 arm=arm, order=len(episodes), block=block, group_block=group_block,
                                 within_pair=within, episode_id=arm + "-" + row["episode_id"]))
    if len(counts) != 7 or set(counts.values()) != {12} or len(episodes) != 168:
        raise ValueError(f"Unexpected registered cell sizes: {counts}")
    return dict(original_registration_sha256=ARCHIVE_SHA, arms=list(ARMS),
                starts=original["starts"], episodes=episodes, analysis=original["analysis"],
                cycle=original["cycle"], execution="Separate live HOP feedback episodes; four-motor values go to memory on the board.",
                schedule="Archived start/condition order, with adjacent planner pairs and alternating first planner within each cell; six AB and six BA pairs per cell.")
