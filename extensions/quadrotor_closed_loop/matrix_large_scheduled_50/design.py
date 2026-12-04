"""Predeclare 12 interleaved matched pairs from the original Orange Pi registration."""
import hashlib
import json

ARCHIVE_SHA = "9d0a3dfe3433869be7d6ebb0283efffeb28a1cf408f5d0fdb042e876038fb622"
ARMS = ("optimized_paces", "fixed30")


def design(registration):
    raw = registration.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Original formal-48 registration hash mismatch")
    original = json.loads(raw)
    starts = {s["start_id"]: s for s in original["starts"]}
    selected = [r for r in original["episodes"] if
                (r["family"], r["deadline_ms"], r["queue_timing"]) == ("registered", 50, "fixed_activation")]
    if len(selected) != 12 or len({r["start_id"] for r in selected}) != 12:
        raise ValueError("Expected twelve distinct large-offset starts")
    episodes = []
    for block, original_row in enumerate(selected):
        for within, arm in enumerate(ARMS if block % 2 == 0 else reversed(ARMS)):
            episodes.append(dict(original_row, original_order=original_row["order"],
                                 original_episode_id=original_row["episode_id"], arm=arm,
                                 order=len(episodes), block=block, within_pair=within,
                                 episode_id=arm + "-" + original_row["episode_id"]))
    return dict(original_registration_sha256=ARCHIVE_SHA, arms=list(ARMS),
                starts=[starts[r["start_id"]] for r in selected], episodes=episodes,
                analysis=original["analysis"], cycle=original["cycle"],
                execution="Separate live HOP feedback episodes; four-motor values go to memory on the board.",
                schedule="In archived start order, consecutive AB/BA pairs with six of each order; no retries.")
