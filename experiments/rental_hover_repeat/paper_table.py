"""Render the four primary-order latency columns for the main manuscript."""
import argparse
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

from experiments.runtime_allocation.diagnostics.latency_bootstrap import LABELS


ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / 'experiments/gc_lifetime_confirmation/rental'
GOLD_REPORT = ROOT / 'experiments/runtime_allocation/diagnostics/latency_bootstrap'
STRATA = (('first', 'First request'), ('later', 'Later requests'))
BUDGETS = (50, 100)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, description):
    if not condition:
        raise ValueError(description)


def official(campaign, cpu):
    registration = campaign / 'data/registration.json'
    report = campaign / 'report'
    publication = read(report / 'publication.json')
    model = read(campaign / 'resources_before.json')['cpu_model']
    timing = report / 'timing_components.json'
    check(cpu in model, f'Expected CPU {cpu}; archive identifies {model}')
    check(publication['ready'] and publication['registration_sha256'] == digest(registration)
          and digest(timing) == publication['files'][timing.name], 'Native timing evidence changed')
    return {(r['mode'], r['budget_ms'], r['cohort']): r for r in read(timing)['rows']
            if r['kind'] == 'measured' and r['phase'] == 'primary' and r['component'] == 'complete_request'}


def validate(cells, expected):
    keys = {(arm, budget, group) for arm in LABELS for budget in BUDGETS for group, _ in STRATA}
    check(set(cells) == keys, 'Incomplete primary order table')
    for key, (count, p50, p95) in cells.items():
        ref = expected[key]
        check(count == ref['available'] == ref['requests'] and ref['missing'] == 0,
              f'Request population differs from native report for {key}')
        check(count == 48 if key[-1] == 'first' else 0 < count <= 912,
              f'Request population outside registered schedule for {key}')
        check(isclose(p50, ref['median_ms'], abs_tol=1e-9, rel_tol=0)
              and isclose(p95, ref['p95_ms'], abs_tol=1e-9, rel_tol=0),
              f'P50/P95 differs from native report for {key}')
    return cells


def reference_cells():
    csv_file = GOLD_REPORT / 'group_statistics.csv'
    registry = read(GOLD_REPORT / 'report.json')
    publication = GOLD / 'report/publication.json'
    check(digest(csv_file) == registry['files'][csv_file.name]
          and digest(publication) == registry['bindings'][str(publication.relative_to(ROOT))],
          'Reference publication or verified quantile table changed')
    with csv_file.open() as stream:
        cells = {(r['mode'], int(r['budget_ms']), 'first' if r['stratum'] == 'first' else 'later'):
                 (int(r['requests']), float(r['p50_ms']), float(r['p95_ms']))
                 for r in csv.DictReader(stream) if r['phase'] == 'primary' and r['stratum'] in ('first', 'subsequent')}
    return validate(cells, official(GOLD, '6430'))


def repeat_cells(campaign, report, cpu):
    summary = read(report / 'summary.json')
    check(cpu in summary['platform']['cpu_model']
          and summary['report_sha256'] == digest(campaign / 'report/publication.json')
          and summary['registration_sha256'] == digest(campaign / 'data/registration.json'),
          'Repeat table and native campaign do not match')
    with (report / 'groups.csv').open() as stream:
        cells = {(r['mode'], int(r['budget_ms']), s): (int(r[f'{s}_requests']),
                 float(r[f'{s}_p50_ms']), float(r[f'{s}_p95_ms']))
                 for r in csv.DictReader(stream) if r['phase'] == 'primary' for s, _ in STRATA}
    return validate(cells, official(campaign, cpu))


def render(reference, repeat, second_label):
    lines = [r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
             r' & \multicolumn{2}{c}{Gold 6430} & \multicolumn{2}{c}{' + second_label + r'} \\',
             r'Method & 50 ms & 100 ms & 50 ms & 100 ms \\', r'\midrule']
    for s, label in STRATA:
        counts = [host[arm, b, s][0] for host in (reference, repeat) for arm in LABELS for b in BUDGETS]
        population = str(min(counts)) if min(counts) == max(counts) else f'{min(counts)}\\text{{--}}{max(counts)}'
        lines.append(r'\multicolumn{5}{@{}l}{\itshape ' + label + ' ($n=' + population + r'$)} \\')
        for arm, name in LABELS.items():
            values = [host[arm, b, s] for host in (reference, repeat) for b in BUDGETS]
            lines.append(' & '.join([name, *(f'{p50:.2f}/{p95:.2f}' for _, p50, p95 in values)]) + r' \\')
    return '\n'.join(lines + [r'\bottomrule', r'\end{tabular}', ''])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', required=True, type=Path, help='Native repeat campaign directory')
    parser.add_argument('--report', required=True, type=Path, help='Verified repeat report with groups.csv')
    parser.add_argument('--out', type=Path, help='Write tabular fragment to this file (default stdout)')
    args = parser.parse_args()
    table = render(reference_cells(), repeat_cells(args.campaign, args.report, '8358'), 'Platinum 8358')
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table)
    else:
        print(table, end='')
