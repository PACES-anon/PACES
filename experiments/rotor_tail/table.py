"""Format the verified new-cohort rotor ablation for the manuscript."""
import argparse
import csv
from pathlib import Path


def render(data, out):
    with (data/"summary.csv").open() as f:
        modes = {r["mode"]:r for r in csv.DictReader(f) if r["price"]=="all"}
    labels=(("full","Full scan"),("previous","Previous suffix"),("tightened","Motor-face suffix"),
            ("restart_full","Full scan with restart"),("window_old","Window, previous bounds"),
            ("window","Window, new bounds"))
    lines=[r"\begin{table}[t]\centering\small",
           r"\caption{Difficult rotor inputs (24 starts, two prices). Candidate counts cover one sweep per input. P95 (ms) is over input medians of four orders. Dispatch adds a fresh solve at the selected horizon.}",
           r"\label{tab:hard-rotor}\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{@{}lrrr@{}}\toprule",
           r"Policy & QPs & Search P95 & Dispatch P95\\\midrule"]
    for mode,label in labels:
        r=modes[mode]
        lines.append(" & ".join((label,f"{int(r['qps']):,}",f"{float(r['p95_ms']):.1f}",
                                 f"{float(r['p95_dispatch_ms']):.1f}")) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}",r"\end{table}"])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    render(args.data,args.out)
