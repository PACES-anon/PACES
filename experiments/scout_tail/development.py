"""Check the state-cover screen against archived queries on the other historical seeds."""
from dataclasses import replace
from pathlib import Path
import argparse
import csv

import numpy as np

from experiments.scout_refine.paired import vector_hash
from experiments.scout_turn.closed_loop import make_template
from .generate import episodes
from .planner import TailPrepared


def replay(out):
    _,validation = episodes()
    template = make_template()
    solver = TailPrepared(template)
    rows = []
    for episode in validation:
        for p in episode['plans']:
            case = replace(template,x0=np.array(p['requested_x0']))
            result = solver.plan(case)
            if ((result['T'],result['J'],vector_hash(result['queue'])) !=
                    (p['T'],p['J'],vector_hash(p['queue']))):
                raise ValueError('The optimized screen changed the archived decision')
            rows.append(dict(seed=episode['seed'],cycle=p['cycle'],phase=p['phase'],
                             previous_qps=p['qps'],state_cover_qps=result['qps']))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for phase in ('approach','acquire','align'):
        a=[r for r in rows if r['phase']==phase]
        print(phase,len(a),sum(r['previous_qps'] for r in a),sum(r['state_cover_qps'] for r in a))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    replay(cli.parse_args().out)
