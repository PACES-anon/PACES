"""Rebuild seed-paired outcomes and request-level timing from the refinement trials."""
import argparse
import json
import math
from pathlib import Path

from .run import ARMS, BUDGETS, orders
from experiments.scout_turn.results import LIMITS, metric, read_episodes, write_csv
import numpy as np

LABELS = {"capture": "Phased capture", "guidance": "Braking preview",
          "search": "Dual bank", "both": "Preview + bank"}
PAIRS = (("capture","guidance"), ("capture","search"), ("capture","both"),
         ("guidance","both"), ("search","both"))


def request_stats(plans):
    timed = [p for p in plans if "wall_ns" in p]
    qps = [p["qps"] for p in timed if "qps" in p]
    stats = dict(releases=len(plans), attempted=len(timed), qps=sum(qps),
                 returned_queues=len(qps))
    for status in ("on_time", "late", "error", "busy"):
        stats[status] = sum(p["status"] == status for p in plans)
    if stats["attempted"] + stats["busy"] != stats["releases"]:
        raise ValueError("Unaccounted release or timing")
    for percentile in (50, 95, 99):
        stats[f"latency_ms_p{percentile}"] = (float(np.percentile(
            [p["wall_ns"]/1e6 for p in timed], percentile)) if timed else None)
    return stats


def checked_rows(data):
    rows = read_episodes(data)
    manifest = json.loads((data/"protocol.json").read_text())
    cohort = manifest["cohort"]
    observed = [(r["seed"],r["budget_ms"],r["mode"]) for r in rows]
    if list(orders(cohort)) != observed:
        raise ValueError("Incomplete, unpaired or reordered factorial archive")
    starts = {p["seed"]:p for p in json.loads(Path(__file__).with_name("starts.json").read_text())[cohort]}
    for row in rows:
        p = starts[row["seed"]]
        if (row["start"], row["family"], row["cohort"]) != (p["pose"],p["family"],cohort):
            raise ValueError("Run differs from frozen start")
        ending = row["ending"]
        if any(not math.isfinite(ending[k]) or ending[k] < 0 for k,_ in LIMITS):
            raise ValueError("Invalid terminal measurement")
        passed = all(ending[k]<=limit for k,limit in LIMITS) and all(p["status"]!="error" for p in row["plans"])
        if row["success"] != passed or [p["cycle"] for p in row["plans"]] != list(range(40)):
            raise ValueError("Terminal outcome or release index mismatch")
        busy_until = 0
        for p in row["plans"]:
            release_ns = 200_000_000*p["cycle"]
            if release_ns < busy_until:
                if p["status"] != "busy" or "wall_ns" in p:
                    raise ValueError("Inconsistent busy release")
                continue
            elapsed = p["wall_ns"]
            if type(elapsed) != int or elapsed<=0:
                raise ValueError("Invalid elapsed time")
            busy_until = release_ns + elapsed
            expected_status = ("error" if "error" in p else "late" if elapsed > row["budget_ms"]*1e6 else "on_time")
            if expected_status != p["status"]:
                raise ValueError("Reported delivery disagrees with elapsed time")
    return rows


def outcome_stats(runs):
    plans = [p for row in runs for p in row["plans"]]
    stats = dict(starts=len(runs), successes=sum(r["success"] for r in runs))
    stats.update(request_stats(plans))
    for name in ("position_cm", "heading_deg"):
        for q in (50, 95):
            stats[f"{name}_p{q}"] = float(np.percentile([metric(r,name) for r in runs],q))
    for name, limit in LIMITS:
        stats["outside_"+name] = sum(r["ending"][name] > limit for r in runs)
    first = []
    for r in runs:
        align = next((p for p in r["plans"] if p.get("phase")=="align"),None)
        if align is not None:
            first.append(align)
    stats["entered_align"] = len(first)
    stats["first_align_s_p50_given_entry"] = (float(np.median([.2*p["cycle"] for p in first])) if first else None)
    stats["first_align_deg_p50_given_entry"] = (float(np.median([
        abs(math.degrees(p["observation"][2])) for p in first])) if first else None)
    return stats


def summarize(rows):
    aggregate, contrasts, by_phase = [], [], []
    for side in ("all", *sorted({r["family"] for r in rows})):
        group = [r for r in rows if side == "all" or r["family"] == side]
        for budget in BUDGETS:
            arms = {}
            for mode in ARMS:
                runs = sorted((r for r in group if r["budget_ms"]==budget and r["mode"]==mode),
                              key=lambda r:r["seed"])
                arms[mode] = runs
                row = dict(side=side,budget_ms=budget,mode=mode)
                aggregate.append(row | outcome_stats(runs))
                if side == "all":
                    plans = [p for r in runs for p in r["plans"] if "phase" in p]
                    for phase in ("approach","acquire","align"):
                        by_phase.append(row | dict(phase=phase) |
                                        request_stats([p for p in plans if p["phase"]==phase]))
            for previous, current in PAIRS:
                pairs = list(zip(arms[previous],arms[current],strict=True))
                if any(a["seed"] != b["seed"] for a,b in pairs):
                    raise ValueError("Unpaired contrast")
                gains = sum(b["success"] and not a["success"] for a,b in pairs)
                losses = sum(a["success"] and not b["success"] for a,b in pairs)
                contrast = dict(side=side,budget_ms=budget,reference=previous,comparison=current,
                                starts=len(pairs),gained=gains,lost=losses,
                                success_delta_pp=100*(gains-losses)/len(pairs))
                discordant = gains + losses
                contrast["paired_exact_p_unadjusted"] = min(1., 2. * sum(
                    math.comb(discordant,i) for i in range(min(gains,losses)+1)) / (2**discordant))
                for name in ("position_cm","heading_deg"):
                    contrast["paired_median_delta_"+name] = float(np.median([
                        metric(b,name)-metric(a,name) for a,b in pairs]))
                contrasts.append(contrast)
    return aggregate, contrasts, by_phase


def write_table(path, aggregate):
    # Two disjoint cohorts at the same 50 ms budget, each compared within cohort.
    import csv
    prior_file = Path(__file__).resolve().parents[1]/"scout_turn/heldout/aggregate.csv"
    with prior_file.open(newline="") as f:
        old = [r for r in csv.DictReader(f) if r["side"]=="all" and int(r["budget_ms"])==50]
    prior_labels = {"baseline":"Original", "arc":"Arc", "capture":"Phased capture", "arc_capture":"Arc + capture"}
    lines = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Scout turning at 50~ms. Each cohort has 16 left and 16 right starts. Errors are medians at 8~s. P95 covers all attempted requests.}",
        r"\label{tab:scout-turn}\label{tab:scout-refine}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}llrrrr@{}}\toprule",
        r"Starts & Configuration & Docked & Pos. & Yaw & P95 \\",
        r" & & /32 & (cm) & ($^\circ$) & (ms) \\\midrule"]
    new = [r for r in aggregate if r["side"]=="all" and r["budget_ms"]==50]
    for label, records, names in (("First",old,prior_labels),("New",new,LABELS)):
        if label=="New":
            lines.append(r"\midrule")
        for i,r in enumerate(records):
            lines.append(" & ".join([label if i==0 else "",names[r["mode"]],str(r["successes"]),
                         f'{float(r["position_cm_p50"]):.1f}',f'{float(r["heading_deg_p50"]):.1f}',
                         f'{float(r["latency_ms_p95"]):.2f}']) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}",r"\end{table}"])
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    rows = checked_rows(args.data)
    args.out.mkdir(parents=True,exist_ok=True)
    aggregate, contrasts, by_phase = summarize(rows)
    for name, records in (("aggregate",aggregate),("paired_contrasts",contrasts),("phase_timing",by_phase)):
        write_csv(args.out/(name+".csv"),records)
    if (args.table or args.figure) and rows[0]["cohort"] != "heldout":
        parser.error("The publication table and figure require the held-out cohort")
    if args.table:
        write_table(args.table,aggregate)
    if args.figure:
        from .figure import draw
        draw(args.figure,rows)
