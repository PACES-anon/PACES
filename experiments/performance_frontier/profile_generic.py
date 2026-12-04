"""Locate remaining work inside the accelerated solver. Run outside timing campaigns."""
import argparse
import cProfile
import csv
import os
from pathlib import Path
import pstats
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.solver_performance.benchmark import COMMIT, get_fixtures


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hop", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    hop=args.hop.resolve()
    if subprocess.check_output(["git","-C",hop,"rev-parse","HEAD"],text=True).strip()!=COMMIT:
        p.error("Wrong upstream revision")
    sys.path[:0]=[str(hop),str(ROOT/"reproduction"),str(ROOT/"experiments/bounded_quad"),str(ROOT/"experiments/closed_loop")]
    import bounded_quad, ddp, docking_mpc, prefix_compiled
    groups=get_fixtures(ddp,bounded_quad,docking_mpc)
    rows=[]
    with TemporaryDirectory() as build:
        if not prefix_compiled.prepare_native(Path(build)):
            raise RuntimeError("No compiled backend")
        for cases in groups:
            profiler=cProfile.Profile()
            for f in cases:
                with patch.object(ddp,"linearize_trajectory",f.jac):
                    profiler.runcall(prefix_compiled.solve_prefix_compiled,f.model,*f.args,
                                     max_iter=f.passes-1,wrap_idx=f.wrap,stopping="prefix")
            stats=pstats.Stats(profiler)
            for (path,line,fn),(nc,cc,own,cumulative,_) in sorted(stats.stats.items(),key=lambda item:-item[1][2]):
                label=Path(path).name if path!="~" else "<builtin>"
                rows.append(dict(workload=cases[0].group,module=label,function=fn,line=line,
                                 calls=cc,own_ms=round(own*1000,5),cumulative_ms=round(cumulative*1000,5),
                                 own_pct=round(100*own/stats.total_tt,4)))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":
    main()
