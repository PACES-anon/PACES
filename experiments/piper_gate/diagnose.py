"""Explain the original full-work motion cohort using the previously published archive."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.piper_screening.frozen import DATA, inputs_from, read_lines
from experiments.piper_transfer import screening
from experiments.piper_transfer.run import ROOT, digest, save_json


def diagnose():
    original = ROOT / 'experiments/piper_screening/data/frozen'
    calls = read_lines(original/'calls.jsonl.gz')
    records = read_lines(DATA/'replans.jsonl.gz')
    phase_end = json.loads((DATA/'protocol.json').read_text())['reference_duration_s']
    index = {(c['round'], c['release'], c['method']): c for c in calls}
    ids = [i for i,r in enumerate(records) if r['time_s'] < phase_end and
           index[0,i,'paces']['solved'] == len(r['input']['horizons'])]
    differences = []
    eligible = Counter()
    floor_calls = upper_calls = 0
    for i in ids:
        record = records[i]
        # Instrument the original code off-clock. Timing below comes solely from
        # the earlier uninstrumented, balanced benchmark.
        with patch.object(screening, '_prefix_floor', wraps=screening._prefix_floor) as floors, \
             patch.object(screening, '_upper', wraps=screening._upper) as upper:
            plan, diag = screening.solve('paces', inputs_from(record))
        if diag['stop_before'] is not None or plan.horizon != record['horizon']:
            raise ValueError(f'Historical full-work cohort did not replay at {i}')
        floor_calls += floors.call_count
        upper_calls += upper.call_count
        eligible[plan.horizon] += 1
        for j in range(6):
            original_call = index[j,i,'paces']
            if original_call['solved'] != len(plan.candidates):
                raise ValueError('Historical membership changed between rounds')
            differences.append(original_call['wall_ns'] - index[j,i,'full']['wall_ns'])
    return dict(original_calls_sha256=digest(original/'calls.jsonl.gz'),
                inputs_sha256=digest(DATA/'replans.jsonl.gz'), releases=ids, count=len(ids),
                winner_counts=dict(sorted(eligible.items())), original_prefix_evaluations=floor_calls,
                original_feasible_upper_evaluations=upper_calls,
                original_median_paired_overhead_us=float(np.median(differences)/1000))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = diagnose()
    if args.out:
        save_json(args.out, result)
    print(json.dumps({k:v for k,v in result.items() if k != 'releases'}, indent=2))
