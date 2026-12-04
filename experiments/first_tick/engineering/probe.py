"""Original-development implementation ablation; no retained-case selection.

The single formal implementation is predetermined. These paired engineering
measurements attribute changes to the bounds kernel and public SQP I/O bridge;
they cannot tune constraints, objectives, tolerances, scheduling or the winner.
"""
import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np
from experiments.execution_tail import audit, controller as old, run
from experiments.first_tick import controller as new
from experiments.first_tick.backend import Refiner
from experiments.first_tick.native_bounds import NativeBounds

ARMS = ('preceding', 'batch_io', 'multirhs', 'combined')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--generated', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    samples = []
    for episode in run.load_episodes(args.archive):
        if episode['mode'] != 'paces' or episode['phase'] != 'primary' or episode['budget_ms'] != 50:
            continue
        assert episode['cohort'] == 'development'
        for record in episode['plans']:
            samples.append((episode['start_id'], episode['case_id'], record))
    assert len(samples) == 320 and len({s[0] for s in samples}) == 8
    controllers = {}
    for mode in ARMS:
        instance = old.Controller('paces', new.PREVIOUS_CONFIG, args.generated)
        if mode in ('batch_io', 'combined'):
            instance.refiners = {
                n:Refiner(n, generated=args.generated/'refinement', native=instance.native,
                          config=new.PREVIOUS_CONFIG['refiner'], io_mode='batched',
                          pointer_mode='address', output_mode='arrays') for n in instance.horizons}
        if mode in ('multirhs', 'combined'):
            instance.bounder = NativeBounds(args.generated, bound_engine='multirhs',
                                            stop_on_exclusion=True, pointer_mode='address')
        controllers[mode] = instance
    all_rows, failures = [], []
    with gzip.open(args.out/'observations.jsonl.gz', 'wt') as stream:
        for phase, sequence in (('primary', samples), ('reverse', list(reversed(samples)))):
            for index, (start, case, source) in enumerate(sequence):
                shift = index % len(ARMS)
                order = ARMS[shift:]+ARMS[:shift]
                if phase == 'reverse':
                    order = order[::-1]
                answers = {}
                for arm in order:
                    instance = controllers[arm]
                    instance.reset()
                    instance.previous = (None if source['previous_controls'] is None else
                                         np.array(source['previous_controls'], dtype=float))
                    answers[arm] = run.timed_request(instance, source['state'], source['elapsed_stages'])
                for arm in ARMS:
                    record = answers[arm]
                    comparison = audit.compare(source, record)
                    row = {'phase':phase, 'arm':arm, 'start_id':start, 'case_id':case,
                           'cycle':source['cycle'], 'run_order':list(order),
                           'source_match':comparison['bitwise'],
                           'T':record.get('T'), 'proposal_qps':record.get('proposal_qps'),
                           'refinement_qps':record.get('refinement_qps')}
                    row.update({k:v for k,v in record.items() if k.endswith('_ns') or k.startswith('gc_')})
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                    all_rows.append(row)
                    if not comparison['bitwise']:
                        failures.append({'phase':phase, 'arm':arm, 'case':case,
                                         'cycle':source['cycle'], 'comparison':comparison})
    groups = []
    for phase in ('primary', 'reverse'):
        for arm in ARMS:
            rows = [r for r in all_rows if r['phase'] == phase and r['arm'] == arm]
            first = [r for r in rows if r['cycle'] == 0]
            groups.append({'phase':phase, 'arm':arm, 'requests':len(rows),
                           'wall_ms':audit.quantiles([r['wall_ns']/1e6 for r in rows]),
                           'first_ms':audit.quantiles([r['wall_ns']/1e6 for r in first]),
                           'first_above_5_ms':sum(r['wall_ns'] > 5e6 for r in first),
                           'certificate_ms':audit.quantiles([r.get('certificate_ns', 0)/1e6 for r in rows]),
                           'gc_requests':sum(r['gc_collection_ns'] > 0 for r in rows)})
    summary = {'scope':'Engineering ablation on the original eight development starts; no configuration selection',
               'archive_manifest_sha256':run.digest(args.archive/'manifest.json'),
               'sources':{str(p):run.digest(p) for p in sorted(Path('experiments/first_tick').glob('*'))
                          if p.is_file() and p.suffix in ('.py', '.c', '.json', '.md')},
               'cpu_affinity':sorted(os.sched_getaffinity(0)), 'normal_gc':True,
               'records':len(all_rows), 'source_bitwise_matches':sum(r['source_match'] for r in all_rows),
               'groups':groups, 'failures':failures}
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'records':len(all_rows), 'matches':summary['source_bitwise_matches'],
                      'failures':len(failures), 'groups':groups}, indent=2), flush=True)
    if failures:
        raise ArithmeticError('Original-development source identity failed')


if __name__ == '__main__':
    main()
