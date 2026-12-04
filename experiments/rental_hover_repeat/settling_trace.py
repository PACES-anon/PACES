"""Recover sustained hover entry times from the recorded 5-ms plant states."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


MODES = ("full", "paces", "fixed_refined")


def _verified_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed campaign source: {path}")
    return data


def _settling_time(episode, physical):
    """First successful tick after the last excursion, with all four limits met."""
    last_tick = physical["period_ticks"] * physical["releases"]
    states = np.asarray(episode["states"], dtype=float)
    if episode["completed"] and states.shape != (last_tick + 1, 12):
        raise ValueError("Recorded complete flight has the wrong state count")
    if not episode["completed"]:
        if episode["success"] or episode["endpoint_capture"]:
            raise ValueError("Incomplete flight marked as a capture")
        return None

    # The benchmark hovers at (0, 0, 1) with zero velocity, attitude and rate.
    states[:, 2] -= 1.
    states[:, 6:9] = (states[:, 6:9] + np.pi) % (2 * np.pi) - np.pi
    errors = np.linalg.norm(states.reshape(-1, 4, 3), axis=2)
    np.testing.assert_allclose(errors[-1], episode["endpoint_errors"], rtol=0, atol=2e-10)
    inside = (errors <= physical["success_limits"]).all(axis=1)
    valid = not episode["invalid_requests"] and not episode["applied_violating_motor_samples"]
    if inside[-1] != episode["endpoint_capture"] or bool(inside[-1] and valid) != episode["success"]:
        raise ValueError("Endpoint outcome disagrees with the recorded flight")
    if not episode["success"]:
        return None
    excursions = np.flatnonzero(~inside)
    entry = int(excursions[-1] + 1) if excursions.size else 0
    return entry * physical["tick_ns"] / 1e9


def load_curves(campaign, phase="primary", budget_ms=50):
    """Sorted finite settling times per method; unsuccessful flights stay in the 48-case denominator."""
    campaign = Path(campaign)
    data = campaign / "data"
    publication = json.loads((campaign / "report/publication.json").read_text())
    completion = json.loads((data / "completion.json").read_text())
    if not publication["ready"] or not completion["run_completed"]:
        raise ValueError("An incomplete hover campaign cannot supply the settling curves")
    registration = json.loads(_verified_bytes(data / "registration.json", publication["registration_sha256"]))
    measured = data / "measured"
    manifest = json.loads(_verified_bytes(measured / "manifest.json", completion["files"]["measured/manifest.json"]))
    if manifest["registration_sha256"] != publication["registration_sha256"] or not manifest["run_completed"]:
        raise ValueError("Measured archive and hover registration differ")
    plot = json.loads(_verified_bytes(campaign / "report/plot_data.json", publication["files"]["plot_data.json"]))
    published = next((g["methods"] for g in plot["measured_groups"]
                      if (g["phase"], g["budget_ms"]) == (phase, budget_ms)), None)
    if published is None:
        raise ValueError(f"No measured group for {phase}, {budget_ms} ms")
    physical = registration["inputs"]["physical_task"]
    schedule = registration["schedules"]["measured"]
    samples = {mode: {} for mode in MODES}
    offset = 0
    for shard in manifest["archives"]:
        tasks = schedule[offset:offset + shard["episodes"]]
        offset += len(tasks)
        selected = [task["phase"] == phase and task["budget_ms"] == budget_ms
                    and task["mode"] in samples for task in tasks]
        if not any(selected):
            continue
        blob = _verified_bytes(measured / shard["file"], shard["sha256"])
        lines = gzip.decompress(blob).splitlines()
        for task, line, include in zip(tasks, lines, selected, strict=True):
            if not include:
                continue
            episode = json.loads(line)
            mode, case = task["mode"], task["case_id"]
            if case in samples[mode] or any(episode[k] != v for k, v in task.items()):
                raise ValueError(f"Duplicate or mismatched flight for {mode}, {case}")
            samples[mode][case] = _settling_time(episode, physical)

    if offset != len(schedule) or len(samples["full"]) != 48:
        raise ValueError("Incomplete 48-flight hover cohort")
    curves = {}
    for mode, cases in samples.items():
        times = tuple(sorted(t for t in cases.values() if t is not None))
        statistics = published[mode]["statistics"]
        if (cases.keys() != samples["full"].keys() or len(cases) != statistics["episodes"]
                or len(times) != statistics["success"]):
            raise ValueError(f"Flight outcomes differ from the published cohort for {mode}")
        curves[mode] = times
    return curves
