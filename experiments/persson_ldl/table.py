"""Manuscript table built from verified matched-backend timing records."""
import argparse
import csv
from pathlib import Path


def render(data, out):
    with (data / "summary.csv").open() as f:
        by = {(r["platform"],r["mode"]):r for r in csv.DictReader(f) if r["family"]=="all"}
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Increasing-horizon search on the same recursive LDL backend. Counts are QPs solved once per input. P95 (ms) is computed over input-wise medians of four timed sweeps, including certification and feasible control recovery.}",
             r"\label{tab:persson-ldl}\setlength{\tabcolsep}{3.8pt}",
             r"\begin{tabular}{@{}lrrrr@{}}\toprule",
             r" & \multicolumn{2}{c}{Rotor (48)} & \multicolumn{2}{c}{Scout (66)}\\",
             r"Search & QPs & P95 & QPs & P95\\\midrule"]
    for key, name in (("full","Full scan"),("paces","PACES prefix"),("strengthened","PACES + model bounds")):
        cells = [name]
        for plant in ("rotor","scout"):
            r = by[plant,key]
            cells.extend((f"{int(r['qps']):,}",f"{float(r['p95_ms']):.1f}"))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend((r"\bottomrule\end{tabular}",r"\end{table}"))
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    render(args.data,args.out)
