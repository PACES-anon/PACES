"""Summarize the prospectively paired Scout turning trials from the measured queues."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MODES = ("baseline", "arc", "capture", "arc_capture")
LABELS = ("Original", "Arc", "Capture", "Arc + capture")
BUDGETS = (50, 100)
CONTRASTS = ((0, 1), (0, 2), (2, 3), (1, 3), (0, 3))
LIMITS = (("position_m", .12), ("heading_rad", .15), ("speed_mps", .15), ("yaw_rate_radps", .15))


def read_episodes(data):
    raw = data / "episodes.jsonl.gz"
    manifest = json.loads((data / "protocol.json").read_text())
    if hashlib.sha256(raw.read_bytes()).hexdigest() != manifest["archive_sha256"]:
        raise ValueError(f"Raw archive digest mismatch in {data}")
    with gzip.open(raw, "rt") as fp:
        rows = list(map(json.loads, fp))
    return rows


def indexed(rows):
    starts = json.loads(Path(__file__).with_name("starts.json").read_text())
    cohorts = {r["cohort"] for r in rows}
    if len(cohorts) != 1 or not cohorts.issubset(starts):
        raise ValueError("Expected exactly one prespecified cohort")
    frozen = {s["seed"]: s for s in starts[cohorts.pop()]}
    index = {(r["seed"], r["budget_ms"], r["mode"]): r for r in rows}
    expected = {(s, b, m) for s in frozen for b in BUDGETS for m in MODES}
    if set(index) != expected or len(rows) != len(index):
        raise ValueError("Each start needs one observation for every paired cell")
    for row in rows:
        start = frozen[row["seed"]]
        if (row["start"], row["family"]) != (start["pose"], start["family"]):
            raise ValueError("Recorded start or turn direction differs from the frozen pose")
        plans = row["plans"]
        if [p["cycle"] for p in plans] != list(range(40)):
            raise ValueError("Missing or misordered releases")
        busy_until_ns = 0
        for p in plans:
            release_ns = p["cycle"] * 200_000_000
            if release_ns < busy_until_ns:
                if p["status"] != "busy" or "wall_ns" in p:
                    raise ValueError("Busy release has an attempted request or timer")
                continue
            elapsed = p.get("wall_ns")
            if type(elapsed) is not int or elapsed <= 0:
                raise ValueError("Attempted request lacks positive integer wall time")
            busy_until_ns = release_ns + elapsed
            status = ("error" if "error" in p else
                      "late" if elapsed > row["budget_ms"] * 1_000_000 else "on_time")
            if p["status"] != status:
                raise ValueError("Attempted request status differs from measured latency or error")
        end = row["ending"]
        if any(not math.isfinite(end[k]) or end[k] < 0 for k, _ in LIMITS):
            raise ValueError("Invalid absolute terminal error or speed")
        success = all(end[k] <= cap for k, cap in LIMITS) and all(p["status"] != "error" for p in plans)
        if success != row["success"]:
            raise ValueError("Logged strict success disagrees with endpoint")
    return index, sorted(frozen)


def metric(r, name):
    if name == "position_cm":
        return 100 * r["ending"]["position_m"]
    if name == "heading_deg":
        return math.degrees(r["ending"]["heading_rad"])
    raise ValueError(name)


def summarize(index, seeds):
    results, contrasts = [], []
    for side in ("all", "left", "right"):
        selected = [s for s in seeds if side == "all" or index[s, 50, "baseline"]["family"] == side]
        for budget in BUDGETS:
            for mode in MODES:
                runs = [index[s, budget, mode] for s in selected]
                plans = [p for r in runs for p in r["plans"]]
                wall = [p["wall_ns"] / 1e6 for p in plans if "wall_ns" in p]
                row = dict(side=side, budget_ms=budget, mode=mode, starts=len(runs),
                           successes=sum(r["success"] for r in runs), releases=len(plans),
                           timed_requests=len(wall))
                for name, limit in LIMITS:
                    row["outside_" + name] = sum(r["ending"][name] > limit for r in runs)
                for status in ("on_time", "late", "busy", "error"):
                    row[status] = sum(p["status"] == status for p in plans)
                if sum(row[k] for k in ("on_time", "late", "busy", "error")) != len(plans):
                    raise ValueError("Unknown release status")
                for name in ("position_cm", "heading_deg"):
                    values = [metric(r, name) for r in runs]
                    for p in (25, 50, 75, 95):
                        row[f"{name}_p{p}"] = float(np.percentile(values, p))
                for p in (50, 95, 99):
                    row[f"latency_ms_p{p}"] = float(np.percentile(wall, p))
                results.append(row)
            for a, b in CONTRASTS:
                before = [index[s, budget, MODES[a]] for s in selected]
                after = [index[s, budget, MODES[b]] for s in selected]
                gained = sum(y["success"] and not x["success"] for x, y in zip(before, after))
                lost = sum(x["success"] and not y["success"] for x, y in zip(before, after))
                contrast = dict(side=side, budget_ms=budget, reference=MODES[a], comparison=MODES[b],
                                starts=len(selected), gained=gained, lost=lost,
                                success_delta_pp=100 * (gained-lost) / len(selected))
                for name in ("position_cm", "heading_deg"):
                    contrast[f"paired_median_delta_{name}"] = float(np.median([
                        metric(y, name) - metric(x, name) for x, y in zip(before, after)]))
                contrasts.append(contrast)
    return results, contrasts


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_table(path, results):
    lines = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Turning ablation with the Scout horizon search fixed. Each cell uses the same 16 left and 16 right starts. Position and heading are terminal medians over all 32 starts. P95 covers all timed planning requests.}",
        r"\label{tab:scout-turn}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}llrrrr@{}}\toprule",
        r"Budget & Guidance & Docked & Pos. & Yaw & P95 \\",
        r"(ms) & & /32 & (cm) & ($^\circ$) & (ms) \\\midrule",
    ]
    for r in results:
        if r["side"] != "all":
            continue
        i = MODES.index(r["mode"])
        if r["budget_ms"] == 100 and i == 0:
            lines.append(r"\midrule")
        lines.append(" & ".join([str(r["budget_ms"]) if i == 0 else "", LABELS[i], str(r["successes"]),
                                f'{r["position_cm_p50"]:.1f}', f'{r["heading_deg_p50"]:.1f}',
                                f'{r["latency_ms_p95"]:.2f}']) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("\n".join(lines) + "\n")


def run(data, out, table=None, figure=None):
    rows = read_episodes(data)
    index, seeds = indexed(rows)
    results, contrasts = summarize(index, seeds)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "aggregate.csv", results)
    write_csv(out / "paired_contrasts.csv", contrasts)
    if table or figure:
        if rows[0]["cohort"] != "heldout":
            raise ValueError("Publication outputs require the held-out cohort")
        if table:
            write_table(table, results)
        if figure:
            from .figure import draw
            draw(figure, index, seeds, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--table", type=Path)
    p.add_argument("--figure", type=Path)
    args = p.parse_args()
    run(args.data, args.out, args.table, args.figure)
