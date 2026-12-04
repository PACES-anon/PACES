"""Typeset the screened rotor benchmark directly from the verified per-arm CSVs."""
import argparse
import csv
from pathlib import Path

ROWS = (("full","Full scan"),("combined_fresh","Fresh solver"),("combined_reused","Reused solver"),
        ("combined_condensed","Four-step blocks"),("combined_canonical","Blocks + fresh winner"))


def render(data, out):
    with (data/"summary.csv").open() as f:
        metrics = {r["mode"]:r for r in csv.DictReader(f) if r["family"]=="all"}
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Rotor planning on 48 fixed inputs. Screened methods use the same actuator and affine bounds. Times summarize per-input medians over two opposite orders. The last row includes a fresh solve at the winning horizon.}",
             r"\label{tab:rotor-backend}",
             r"\begin{tabular}{@{}lrrr@{}}\toprule",
             r"Method & QP solves & P50 (ms) & P95 (ms)\\\midrule"]
    for arm, label in ROWS:
        m = metrics[arm]
        lines.append(" & ".join([label,f"{int(m['qps']):,}",f"{float(m['p50_ms']):.2f}",
                                 f"{float(m['p95_ms']):.2f}"]) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}",r"\end{table}"])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    render(args.data,args.out)
