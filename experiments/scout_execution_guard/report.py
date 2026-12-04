"""Admitted reporting for the separately registered guarded execution study.

The predecessor's physical and timing definitions remain unchanged. Guard
counts distinguish computed proposals, accepted restoration, uncertified
fallback holds, and actual application; scheduler holds are a separate mode.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from experiments.scout_actuation import report as previous
from experiments.scout_execution_reuse import report as reuse

KEYS = previous.KEYS
COUNTS = previous.COUNTS
VIOLATIONS = previous.VIOLATIONS
EXCESSES = previous.EXCESSES
GUARD_FIELDS = (
    'computed_calls', 'proposal_infeasible_calls', 'proposal_hold_infeasible_calls',
    'proposal_unconverged_calls', 'rejected_calls', 'restoration_attempted_calls',
    'restoration_succeeded_calls', 'exhausted_calls', 'failed_hold_calls',
    'held_fallback_infeasible_calls', 'final_infeasible_calls',
    'final_unconverged_calls', 'applied_calls', 'applied_failed_hold_calls',
    'applied_infeasible_calls', 'applied_unconverged_calls')
GUARD_SCOPE = (
    'Computed calls include proposals discarded on low-level overrun; applied calls exclude '
    'scheduler overrun/skip holds. Proposal/final infeasibility is the raw current one-step '
    'test; proposal_hold_infeasible is the complete registered L-step admission test. '
    'A failed_hold is an explicitly uncertified guard fallback and may have a feasible '
    'first step while failing the L-step test. Such a fresh fallback prediction is in '
    'feedback_updated, not feedback_held. Scheduler-held commands have no fresh inverse '
    'status. Nonconvergence, rejection, task success and physical violations are distinct.')


def _guard_counts(row):
    """Check the complete frozen status census without suppressing failures."""
    counts = row.get('guard_counts')
    ticks = row['physics_ticks']
    calls = ticks - row['control_skipped']
    held = row['control_overruns'] + row['control_skipped'] if row['phase'] == 'measured' else 0
    applied = ticks - held
    if (row['interface'] != 'feedback' or not isinstance(counts, dict)
            or set(counts) != set(GUARD_FIELDS)
            or any(type(value) is not int or not 0 <= value <= calls for value in counts.values())
            or counts['computed_calls'] != calls or counts['applied_calls'] != applied
            or counts['final_infeasible_calls'] != row['inverse_infeasible']
            or counts['final_unconverged_calls'] != row['inverse_unconverged']):
        raise ValueError('Incomplete guarded execution status census')
    if (counts['rejected_calls'] != counts['proposal_hold_infeasible_calls']
            or counts['restoration_attempted_calls'] != counts['rejected_calls']
            or counts['restoration_succeeded_calls'] + counts['exhausted_calls'] != counts['rejected_calls']
            or counts['failed_hold_calls'] != counts['exhausted_calls']
            or counts['final_infeasible_calls'] != counts['held_fallback_infeasible_calls']):
        raise ValueError('Guard rejection/restoration/fallback partition differs')
    for smaller, larger in (
            ('proposal_infeasible_calls', 'proposal_hold_infeasible_calls'),
            ('held_fallback_infeasible_calls', 'failed_hold_calls'),
            ('applied_failed_hold_calls', 'failed_hold_calls'),
            ('applied_infeasible_calls', 'final_infeasible_calls'),
            ('applied_infeasible_calls', 'applied_failed_hold_calls'),
            ('applied_unconverged_calls', 'final_unconverged_calls')):
        if counts[smaller] > counts[larger]:
            raise ValueError('Impossible guard status relationship')
    if any(counts[key] > applied for key in GUARD_FIELDS if key.startswith('applied_')):
        raise ValueError('Guard applications exceed physical application census')
    return counts


def validate_guard_proof(rows, replay):
    """Bind grouped independent guard verification to every original row.

    Per-call diagnostics/cache identity is established by the archived full
    physical proof. These grouped checks additionally prevent a stale or partial
    proof from supporting a report. Zero failures are not required for admission.
    """
    expected = {}
    for row in rows:
        key = tuple(row[field] for field in KEYS)
        total = expected.setdefault(key, dict.fromkeys(GUARD_FIELDS, 0))
        for field, value in _guard_counts(row).items():
            total[field] += value
    groups = replay.get('attribution_groups')
    if not isinstance(groups, list) or len(groups) != len(expected):
        raise ValueError('Complete guard attribution groups are required')
    seen = set()
    for group in groups:
        key = tuple(group.get(field) for field in KEYS)
        if key in seen or key not in expected:
            raise ValueError('Duplicate or unexpected guard proof group')
        seen.add(key)
        counts = group.get('guard_counts')
        if (not isinstance(counts, dict) or set(counts) != set(GUARD_FIELDS)
                or any(type(value) is not int for value in counts.values())
                or counts != expected[key]
                or type(group.get('guard_identity_checks')) is not int
                or group['guard_identity_checks'] != counts['computed_calls']
                or group.get('audited_feedback_calls') != counts['computed_calls']
                or group.get('cache_identity_checks') != counts['computed_calls']):
            raise ValueError('Guard proof differs from complete raw status census')
        updated = group['attribution']['feedback_updated']
        if updated['physics_ticks'] != counts['applied_calls'] or any(
                updated[field] != counts[field]
                for field in ('applied_infeasible_calls', 'applied_unconverged_calls')):
            raise ValueError('Guard applications disagree with physical execution attribution')
    return expected


def summarize(rows, cases):
    result = previous.summarize(rows, cases)
    by_episode = {}
    by_group = defaultdict(lambda: dict.fromkeys(GUARD_FIELDS, 0))
    for row in rows:
        key = tuple(row[field] for field in KEYS)
        counts = _guard_counts(row)
        by_episode[key + (row['case_id'],)] = counts
        for field, value in counts.items():
            by_group[key][field] += value
    for group in result['groups']:
        key = tuple(group[field] for field in KEYS)
        group.update({'guard_' + field: value for field, value in by_group[key].items()})
    for item in result['per_episode']:
        key = tuple(item[field] for field in KEYS) + (item['case_id'],)
        item.update({'guard_' + field: value for field, value in by_episode[key].items()})
    result['guard_status_scope'] = GUARD_SCOPE
    return result


def immediate_execution_identity(rows):
    check = reuse.immediate_execution_identity(rows)
    keyed = {(row['interface'], row['case_id'], row['method']): row for row in rows}
    for pair in check['pairs']:
        key = (pair['interface'], pair['case_id'])
        a, b = (keyed[key + (method,)] for method in ('full', 'paces'))
        counts_a, counts_b = _guard_counts(a), _guard_counts(b)
        pair['checks']['complete_guard_counts_equal'] = counts_a == counts_b
        pair['passed'] = all(pair['checks'].values())
    check['failures'] = [dict(interface=p['interface'], case_id=p['case_id'],
        failed_checks=[key for key, passed in p['checks'].items() if not passed])
        for p in check['pairs'] if not p['passed']]
    check['passed'] = not check['failures']
    check['matched_pairs'] = sum(p['passed'] for p in check['pairs'])
    check['matched_successful_pairs'] = sum(p['passed'] and p['full_success'] is True for p in check['pairs'])
    check['matched_failed_task_pairs'] = sum(p['passed'] and p['full_success'] is False for p in check['pairs'])
    check['scope'] += ' Guard proposal/restoration/fallback/application counters also match exactly.'
    return check


def retain_immediate_execution_check(rows, path, archive_sha256):
    check = immediate_execution_identity(rows)
    check.update(archive_sha256=archive_sha256,
                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(path).write_text(json.dumps(check, indent=2, allow_nan=False) + '\n')
    if not check['passed']:
        raise ValueError(f"Immediate execution mismatch retained in {path}: {len(check['failures'])} pairs")
    return check


def load_admitted(data, registration=None):
    from . import run
    path = Path(data)
    registry = Path(registration) if registration else run.HERE / 'registration.json'
    frozen, meta, rows = run.load_archive(path, registry)
    phase = meta['phase']
    expected = {'development': 24, 'immediate': 144, 'measured': 576}
    if phase not in expected or len(rows) != expected[phase]:
        raise ValueError('Incomplete guarded execution campaign census')
    if any(row['phase'] != phase or row['interface'] != 'feedback' for row in rows):
        raise ValueError('Guard campaign requires only the registered feedback interface')
    replay = run.read(path / 'verification.json')
    previous.validate_physics_proof(rows, replay, meta['archive_sha256'], require_cache=True)
    validate_guard_proof(rows, replay)
    identity = None
    if phase != 'development':
        identity = run.read(path / 'same_input_check.json')
        attempts = sum('requested_x0' in plan for row in rows for plan in row['plans'])
        if (identity.get('passed') is not True or identity.get('failures') != []
                or identity.get('archive_sha256') != meta['archive_sha256']
                or identity.get('audited_requests') != attempts
                or identity.get('audit_sha256') != run.digest(path / 'same_input.jsonl.gz')):
            raise ValueError('Complete raw-bound same-input audit is required')
    execution_identity = None
    if phase == 'immediate':
        check_path = path / 'immediate_execution_check.json'
        checked = retain_immediate_execution_check(rows, check_path, meta['archive_sha256'])
        execution_identity = {key: value for key, value in checked.items() if key not in ('pairs', 'failures')}
        execution_identity['check_sha256'] = run.digest(check_path)
    result = summarize(rows, {case['case_id']: case for case in frozen['cases']})
    result['controller_scope'] = (
        'Common guarded execution with a registered finite-step hold-admission check, '
        'bounded restoration and explicitly uncertified fallback hold. Full, PACES and '
        'Fixed share this controller. The original QP, certificate policy, physical limits, '
        'precision, task thresholds, scheduler and retained Fixed N=12 are unchanged. '
        'Any physical-constraint benefit belongs to the shared executor, not PACES horizon filtering.')
    result['held_command_scope'] = GUARD_SCOPE
    result['guard_configuration'] = meta['guard_configuration']
    result['provenance'] = dict(phase=phase, raw_sha256=meta['archive_sha256'],
        registration_sha256=run.digest(registry), script_sha256=run.digest(__file__),
        statistics_script_sha256=run.digest(previous.__file__),
        identity_script_sha256=run.digest(reuse.__file__),
        physics=replay, identity=identity, immediate_execution_identity=execution_identity,
        guard_configuration=meta['guard_configuration'],
        runtime_before=meta['runtime_before'], runtime_after=meta['runtime_after'],
        shared_host=meta['shared_host'], exclusive_timing=meta['exclusive_timing'], scheduling=meta['scheduling'],
        admission_scope='Engineering development admission only' if phase == 'development' else
            'Complete registered census, physical/cache/event/guard proof, same-input audit and immediate full execution identity where applicable')
    return result


write_report = previous.write_report

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--registration', type=Path)
    args = parser.parse_args()
    result = load_admitted(args.data, args.registration)
    write_report(result, args.out)
    print(json.dumps(dict(groups=len(result['groups']), episodes=len(result['per_episode']),
                          scope=result['provenance']['admission_scope'])))
