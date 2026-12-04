"""Render the four-way deadline comparison from the verified fixed-input measurements."""
import argparse
import csv
from pathlib import Path


def render(data,out):
    with (data/'summary.csv').open() as f:
        rows={r['mode']:r for r in csv.DictReader(f)}
    labels=(("full","Full sweep"),("window","Certified window"),
            ("ordering","Lowest bound first"),("fast","Ordering + motor faces"))
    lines=[r"\begin{table}[t]\centering\small",
           r"\caption{New difficult rotor inputs (24 starts, two prices). QPs include every solve used for dispatch, counted once per input. Times (ms) include certification and the checked motor queue. On-time counts span four orders.}",
           r"\label{tab:rotor-deadline}\setlength{\tabcolsep}{3.5pt}",
           r"\begin{tabular}{@{}lrrrr@{}}\toprule",
           r"Method & QPs & P50 & P95 & $\leq$50 ms /192\\\midrule"]
    for mode,label in labels:
        r=rows[mode]
        lines.append(" & ".join((label, f"{int(r['dispatch_qps']):,}", f"{float(r['p50_ms']):.2f}",
                                 f"{float(r['p95_ms']):.2f}",r['within_50ms']))+r" \\")
    lines.extend([r"\bottomrule\end{tabular}",r"\end{table}"])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    render(args.data,args.out)
