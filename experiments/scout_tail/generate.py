"""Compile equality-dual witnesses covering wheel states seen during docking acquisition."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.adaptive_reach.planner import model_key
from experiments.scout_screen.planner import ScreenPrepared
from experiments.scout_settle.affine import canonical
from experiments.scout_settle.affine_cuts import compile_witness
from experiments.scout_turn.closed_loop import make_template
from experiments.scout_refine.paired import digest

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / 'scout_settle' / 'heldout'
ARCHIVE_DIGEST = '9942074490f7ea25135e79dea18d9be664ee2d2835ff360fe16b59bfe75ebb74'
# Distances approximate the physical ranges of the four effective QP coordinates.
SCALES = np.array([.35, 1., .75, .75])


def episodes():
    raw = ARCHIVE / 'episodes.jsonl.gz'
    expected = json.loads((ARCHIVE / 'protocol.json').read_text())['archive_sha256']
    if digest(raw) != expected or expected != ARCHIVE_DIGEST:
        raise ValueError('Previous Scout episodes changed')
    with gzip.open(raw, 'rt') as stream:
        rows = [r for r in map(json.loads,stream) if r['mode']=='both' and r['budget_ms']==50]
    grouped = {side:sorted((r for r in rows if r['family']==side), key=lambda r:r['seed'])
               for side in ('left','right')}
    if any(len(s)!=32 for s in grouped.values()):
        raise ValueError('Expected 32 starts per turn direction')
    train = [r for s in grouped.values() for r in s[::2]]
    validation = [r for s in grouped.values() for r in s[1::2]]
    return train, validation


def cover(states, count):
    """Farthest-first state cover, starting at the state closest to rest."""
    coordinates = states[:,:4] / SCALES
    first = int(np.argmin(np.sum(coordinates**2,axis=1)))
    chosen = [first]
    distance = np.sum((coordinates-coordinates[first])**2,axis=1)
    for _ in range(1, min(len(states), count)):
        index = int(np.argmax(distance))
        if distance[index] == 0.:
            break
        chosen.append(index)
        distance = np.minimum(distance,np.sum((coordinates-coordinates[index])**2,axis=1))
    return states[chosen]


def anchors(rows):
    # The extra cover concentrates on physical wheel speed mismatches at acquisition.
    result = []
    for phase, count in [('acquire',96),('approach',48),('align',24)]:
        states = [canonical(np.array(p['requested_x0'])) for r in rows for p in r['plans']
                  if p['phase']==phase]
        result.extend(cover(np.unique(states,axis=0), count))
    return np.unique(result,axis=0)


def generate(out):
    train,_ = episodes()
    states = anchors(train)
    template = make_template()
    planner = ScreenPrepared(template)
    multipliers = []
    # Only the candidate right-hand side depends on the state.
    for x in states:
        rhs = template.A @ x
        trajectories = []
        for horizon in planner.horizons:
            sol = planner.templates.raw_solution(template,int(horizon),rhs)
            trajectories.append(np.asarray(sol.z[:6*horizon]).reshape(horizon,6))
        multipliers.append(np.concatenate(trajectories))

    coordinates = states[:,:4] / SCALES
    edges = set()
    for index,x in enumerate(coordinates):
        nearest = np.argsort(np.sum((coordinates-x)**2,axis=1),kind='stable')
        for neighbor in nearest[1:5]:
            edges.add(tuple(sorted((index,int(neighbor)))))
    constants, coefficients = [], []
    def append(y):
        c,b = compile_witness(template,planner.horizons,y)
        constants.append(c)
        coefficients.append(b)
    for y in multipliers:
        append(y)
    for i,j in sorted(edges):
        append((multipliers[i]+multipliers[j])*.5)
    centers = np.vstack([coordinates,[(coordinates[i]+coordinates[j])*.5 for i,j in sorted(edges)]])
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out, model_key=model_key(template), constants=constants,
                        coefficients=coefficients, states=states, centers=centers, scales=SCALES,
                        training_seeds=sorted(r['seed'] for r in train))
    print(json.dumps(dict(anchors=len(states),extra_qps=len(states)*len(planner.horizons),
                          midpoint_witnesses=len(edges),planes=len(constants),bytes=out.stat().st_size)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    generate(cli.parse_args().out)
