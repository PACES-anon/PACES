"""Compare previous and new optimized second-only PACES directly, after numerical replay."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


ARMS = ('second_30', 'optimized')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def index_table(path, release=False):
    pairs = defaultdict(dict)
    with path.open(newline='') as stream:
        for r in csv.DictReader(stream):
            if r['mode'] not in ARMS:
                continue
            key = (r['phase'], int(r['budget_ms']), r['case_id'])
            if release:
                key += (int(r['cycle']),)
            check(r['mode'] not in pairs[key], f'Duplicate {key}, {r["mode"]}')
            pairs[key][r['mode']] = r
    check(pairs and all(set(pair)==set(ARMS) for pair in pairs.values()), f'Unpaired rows in {path}')
    return pairs


def verify(data):
    report = json.loads((data/'verification.json').read_text())
    check(report['verified'] and report['errored']==0 and report['busy_releases']==0,
          'Requires completed, independently replayed requests')
    for name in ('episodes','requests'):
        check(digest(data/(name+'.csv'))==report[name+'_csv_sha256'], f'Changed {name}.csv')
    episodes = index_table(data/'episodes.csv')
    requests = index_table(data/'requests.csv', release=True)
    count = Counter()
    groups = defaultdict(Counter)
    different_schedules = []
    differences = []
    for key, pair in sorted(episodes.items()):
        a, b = (pair[arm] for arm in ARMS)
        group = groups[f'{key[0]}-{key[1]}ms']
        n = int(a['scheduled'])
        check(n==int(b['scheduled'])==int(a['submitted'])==int(b['submitted'])==20, f'Incomplete episode {key}')
        shifted = []
        for cycle in range(n):
            ra, rb = (requests[key+(cycle,)][arm] for arm in ARMS)
            check(ra['release_tick']==rb['release_tick'], f'Unpaired release clock at {key}/{cycle}')
            check(all(r['actual_decision_sha256'] and r['actual_decision_sha256']==r['reference_decision_sha256']
                      and r['input_sha256'] and r['T'] and math.isfinite(float(r['J'])) for r in (ra,rb)),
                  f'Missing verified numerical decision at {key}/{cycle}')
            if cycle==1:
                check(ra['T']==rb['T']=='30', f'Unexpected second-release horizon {key}')
            domain = 'singleton' if cycle==1 else 'full_grid'
            group['request_pairs'] += 1
            same_input = ra['input_sha256']==rb['input_sha256']
            if same_input:
                group[domain+'_same_input'] += 1
                equal = all(ra[k]==rb[k] for k in ('T','J','actual_decision_sha256','original_grid_T'))
                group[domain+'_equal_on_same_input'] += int(equal)
                if not equal:
                    differences.append(dict(phase=key[0],budget_ms=key[1],case=key[2],cycle=cycle,why='same input, different decision'))
            else:
                group['different_inputs'] += 1
                if not shifted:
                    differences.append(dict(phase=key[0],budget_ms=key[1],case=key[2],cycle=cycle,why='input diverged before first changed installation'))
            if ra['install_tick']!=rb['install_tick']:
                shifted.append(dict(cycle=cycle,previous=ra['install_tick'],optimized=rb['install_tick']))
        group['episode_pairs'] += 1
        if shifted:
            different_schedules.append(dict(phase=key[0],budget_ms=key[1],case=key[2],changed_installs=shifted))
        else:
            group['identical_schedules'] += 1
            for name, col in [('executed_motors','physical_motor_trace_sha256'),
                              ('plant_states','physical_state_trace_sha256'),('four_second_cost','observed_cost')]:
                matches = bool(a[col] and b[col] and a[col]==b[col])
                group['matching_'+name+'_on_identical_schedule'] += int(matches)
                if not matches:
                    differences.append(dict(phase=key[0],budget_ms=key[1],case=key[2],why='same schedule, different '+name))
    check(sum(g['request_pairs'] for g in groups.values())==len(requests), 'Orphaned request rows')
    for group in groups.values():
        count.update(group)
    return dict(passed=not differences, verification_sha256=digest(data/'verification.json'),
                manifest_sha256=report['manifest_sha256'], source_sha256=digest(Path(__file__)),
                inputs='Actual predicted state, previous control sequence and elapsed-stage shift.',
                decision='Verified output hash includes horizon, objective, complete raw and recovered controls, state trajectories, SQP seed and residuals. Optional certificate schedules can vary.',
                pairs_by_order_and_deadline=dict(groups), total=dict(count),
                unequal_installation_schedules=different_schedules, violations=differences)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True,help='directory containing verified CSVs and verification.json')
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    result = verify(args.data)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['total'])
    check(result['passed'], 'Paired output mismatch: see '+str(args.out))


if __name__=='__main__':
    main()
