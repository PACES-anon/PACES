"""Paired terminal, settling and request-level metrics on the frozen Scout cohorts."""
import argparse
import csv
import math
from pathlib import Path

from experiments.scout_refine.results import outcome_stats, request_stats
from experiments.scout_turn.results import metric, write_csv
from . import run

LABELS = {"reference":"Previous", "control":"Turn allocation", "search":"Affine cuts", "both":"Both"}
PAIRS = (("reference","control"), ("reference","search"), ("reference","both"),
         ("control","both"), ("search","both"))


def summarize(data,out,table=None,primary=None,settling=None):
    manifest, rows = run.load_archive(data,primary)
    with ((settling or data)/"settling.csv").open(newline="") as f:
        settled = {(int(r["seed"]),int(r["budget_ms"]),r["mode"]):r for r in csv.DictReader(f)}
    if set(settled) != {(r["seed"],r["budget_ms"],r["mode"]) for r in rows}:
        raise ValueError("Settling replay and archive differ")
    available = [m for m in run.ARMS if any(r["mode"]==m for r in rows)]
    budgets = [b for b in run.BUDGETS if any(r["budget_ms"]==b for r in rows)]
    aggregate, contrasts, phases = [], [], []
    for side in ("all",*sorted({r["family"] for r in rows})):
        side_rows = [r for r in rows if side=="all" or r["family"]==side]
        for b in budgets:
            paired = {}
            for m in available:
                s = sorted((r for r in side_rows if r["mode"]==m and r["budget_ms"]==b),key=lambda r:r["seed"])
                paired[m] = s
                key = dict(cohort=manifest["cohort"],side=side,budget_ms=b,mode=m)
                times = [settled[r["seed"],b,m] for r in s]
                if any((x["success"]=="True")!=r["success"] for r,x in zip(s,times)):
                    raise ValueError("Replayed strict outcome changed")
                aggregate.append(key | outcome_stats(s) | dict(settled_by_6s=sum(
                    x["settled_by_6s"]=="True" for x in times),restricted_mean_settling_s=float(
                        run.np.mean([float(x["restricted_time_s"]) for x in times]))))
                if side=="all":
                    for phase in ("approach","acquire","align"):
                        plans = [p for r in s for p in r["plans"] if p.get("phase")==phase]
                        phases.append(key | dict(phase=phase) | request_stats(plans))
            for old,new in PAIRS:
                if old not in paired or new not in paired:
                    continue
                pairs = list(zip(paired[old],paired[new],strict=True))
                if any(a["seed"]!=z["seed"] for a,z in pairs):
                    raise ValueError("Mismatched seeds")
                won = sum(z["success"] and not a["success"] for a,z in pairs)
                lost = sum(a["success"] and not z["success"] for a,z in pairs)
                n = won + lost
                p = min(1.,2.*sum(math.comb(n,k) for k in range(min(won,lost)+1))/(2**n))
                change = dict(cohort=manifest["cohort"],side=side,budget_ms=b,reference=old,comparison=new,
                             starts=len(pairs),gained=won,lost=lost,delta_pp=100*(won-lost)/len(pairs),
                             exact_p_unadjusted=p)
                for name in ("position_cm","heading_deg"):
                    change["paired_median_delta_"+name] = float(run.np.median([
                        metric(z,name)-metric(a,name) for a,z in pairs]))
                contrasts.append(change)
    out.mkdir(parents=True,exist_ok=True)
    for name,items in (("aggregate",aggregate),("paired_contrasts",contrasts),("phase_timing",phases)):
        write_csv(out/(name+".csv"),items)
    if table:
        if manifest["cohort"]!="heldout":
            raise ValueError("Manuscript requires primary cohort")
        make_table(table,aggregate)


def make_table(path,aggregate):
    by = {(r["budget_ms"],r["mode"]):r for r in aggregate if r["side"]=="all"}
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Ablation on 64 Scout turns. Docked counts strict successes at 8~s under each budget (ms). At 50~ms we report runs settled by 6~s, median position and yaw errors, and P95 latency (ms).}",
             r"\label{tab:scout-settle}\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule",
             r"& \multicolumn{3}{c}{Docked /64} & \multicolumn{4}{c}{50 ms budget}\\",
             r"Method & 20 & 50 & 100 & By 6 s & cm & $^\circ$ & P95\\\midrule"]
    for mode in run.ARMS:
        r = by[50,mode]
        successes = [str(by[budget,mode]["successes"]) for budget in (20,50,100)]
        values = [LABELS[mode], *successes, str(r["settled_by_6s"]),
                  f'{r["position_cm_p50"]:.2f}', f'{r["heading_deg_p50"]:.2f}',
                  f'{r["latency_ms_p95"]:.2f}']
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}",r"\end{table}"])
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","out"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("settling","primary","table"):
        p.add_argument("--"+name,type=Path)
    a = p.parse_args()
    summarize(a.data,a.out,a.table,a.primary,a.settling)
