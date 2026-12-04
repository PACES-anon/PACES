"""Complete parallel physical replay; never run alongside formal measurement.

Each spawned process owns its MuJoCo model, data and template. It calls the
unchanged registered episode replay, recomputing every four-wheel action while
using archived timers only for scheduling. This is untimed verification, not
performance data. Output is separate from the immutable measurement archive.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import inspect
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import scout_fixed_audit_parallel as original

KEYS = ('phase', 'case_id', 'method', 'horizon', 'budget_ms', 'order', 'interface')
DIAGNOSTIC = 'maximum_replay_observation_error'
STUDY_MODULES = ('experiments.scout_actuation.run', 'experiments.scout_execution_reuse.run',
                 'experiments.scout_execution_guard.run')
DEFAULT_STUDY = STUDY_MODULES[0]
VIOLATIONS = ('side_speed', 'side_acceleration', 'motor_speed', 'motor_acceleration')
CATEGORIES = ('legacy_step', 'feedback_updated', 'feedback_held')
EXCESS_FIELDS = dict(side_speed='max_wheel_speed_excess',
    side_acceleration='max_wheel_acceleration_excess',
    motor_speed='max_individual_wheel_speed_excess',
    motor_acceleration='max_individual_wheel_acceleration_excess')
GROUP_KEYS = ('phase', 'order', 'budget_ms', 'interface', 'method')
GUARD_STUDY = 'experiments.scout_execution_guard.run'
GUARD_FIELDS = ('computed_calls','proposal_infeasible_calls','proposal_hold_infeasible_calls','proposal_unconverged_calls',
    'rejected_calls','restoration_attempted_calls','restoration_succeeded_calls','exhausted_calls',
    'failed_hold_calls','held_fallback_infeasible_calls','final_infeasible_calls',
    'final_unconverged_calls','applied_calls','applied_failed_hold_calls',
    'applied_infeasible_calls','applied_unconverged_calls')


def empty_attribution():
    return {category: dict(physics_ticks=0, violation_ticks=dict.fromkeys(VIOLATIONS, 0),
                          maximum_excess=dict.fromkeys(VIOLATIONS, 0.),
                          applied_infeasible_calls=0, applied_unconverged_calls=0)
            for category in CATEGORIES}


def attributed_probe_type(base):
    """Audit-only subclass; do not alter registered commands, rows or timings."""
    import copy
    import numpy as np

    class AttributedProbe(base):
        def reset(self, case):
            super().reset(case)
            self._attribution = empty_attribution()

        def physical_step(self, command, prediction=None):
            if self._interface == 'step':
                category = 'legacy_step'
            elif self._interface == 'feedback':
                category = 'feedback_updated' if prediction is not None else 'feedback_held'
            else:
                raise ValueError('Physical attribution needs a known execution interface')
            before_counts = self.counts.copy()
            side_before = self.observe()[3:].copy()
            motor_before = self.robot.data.qvel[self.robot._wheels].copy()*self.robot.radius
            super().physical_step(command, prediction)
            side_after = self.observe()[3:]
            motor_after = self.robot.data.qvel[self.robot._wheels].copy()*self.robot.radius
            excesses = dict(side_speed=max(0.,float(np.max(np.abs(side_after)))-.75),
                side_acceleration=max(0.,float(np.max(np.abs(side_after-side_before)))/self.dt-1.),
                motor_speed=max(0.,float(np.max(np.abs(motor_after)))-.75),
                motor_acceleration=max(0.,float(np.max(np.abs(motor_after-motor_before)))/self.dt-1.))
            cell = self._attribution[category]
            cell['physics_ticks'] += 1
            for key in VIOLATIONS:
                delta = self.counts[key]-before_counts[key]
                if delta not in (0, 1) or bool(delta) != (excesses[key] > 0):
                    raise ValueError('Physical violation counter and sampled excess disagree')
                cell['violation_ticks'][key] += delta
                cell['maximum_excess'][key] = max(cell['maximum_excess'][key],excesses[key])
            if prediction is not None:
                cell['applied_infeasible_calls'] += int(not prediction.feasible)
                cell['applied_unconverged_calls'] += int(not prediction.converged)

        def execution_audit_result(self):
            return super().execution_audit_result() | dict(
                violation_attribution=copy.deepcopy(self._attribution),
                attribution_scope='Every actual physical tick; original four violation counters differenced before/after integration. feedback_held means feedback interface with no applied fresh prediction (overrun/skip); updated means a fresh prediction is actually applied. Per-category raw sampled maxima use unchanged limits. Applied infeasible/unconverged counts refer only to applied fresh prediction statuses, not a safety classification of held commands.')

    return AttributedProbe


def load_study(name=DEFAULT_STUDY):
    if name not in STUDY_MODULES:
        raise ValueError('Unsupported Scout study module')
    return importlib.import_module(name)


def audit_probe_type(run):
    probe = getattr(run, 'AUDIT_PROBE', None)
    if probe is None:
        if run.__name__ != DEFAULT_STUDY:
            raise ValueError('The selected study must explicitly supply its audited Probe')
        from scripts.scout_actuation_execution import AuditedProbe
        probe = AuditedProbe
    if not isinstance(probe, type):
        raise ValueError('AUDIT_PROBE must be a concrete audited Probe class')
    return probe


def value_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def comparable(row):
    # The frozen runner treats this recomputed diagnostic separately too.
    return {k: v for k, v in row.items() if k != DIAGNOSTIC}


def verify_events(row):
    """Reconstruct archived event boundaries without episode/service_slot calls.

    This verifies the sampled scheduling contract, not an independent physics
    simulator or actual concurrent operating-system execution.
    """
    quantum = 2_000_000
    measured = row['phase'] == 'measured'
    expected, pending, work, debt = {}, None, 0, 0
    overruns = skipped = 0
    for tick, elapsed in enumerate(row['control_wall_ns']):
        if type(elapsed) is not int or elapsed < 0:
            raise ValueError('Invalid archived control wall service')
        if tick % 100 == 0:
            cycle = tick//100
            plan = row['plans'][cycle]
            if pending is not None:
                expected[cycle] = dict(status='busy')
            else:
                for key in ('wall_ns', 'reference_wall_ns', 'service_wall_ns'):
                    if type(plan.get(key)) is not int or plan[key] < 0:
                        raise ValueError('Invalid archived planner/reference service')
                if plan['service_wall_ns'] != plan['wall_ns']+plan['reference_wall_ns']:
                    raise ValueError('Planner/reference service sum differs')
                if measured:
                    pending, work = cycle, plan['service_wall_ns']
                else:
                    expected[cycle] = dict(status='error' if 'error' in plan else 'on_time',
                        completed_ns=tick*quantum, modeled_duration_ns=0)
                    if 'error' not in plan:
                        expected[cycle]['installed_tick'] = tick
        if not measured:
            if elapsed == 0:
                raise ValueError('Immediate control service cannot be a scheduler skip')
            continue
        if debt:
            if elapsed != 0 or row['control_cpu_ns'][tick] != 0:
                raise ValueError('Control debt interval must skip new control work')
            skipped += 1
            occupied = debt
        else:
            if elapsed == 0:
                raise ValueError('Zero control work lacks a prior debt interval')
            occupied = elapsed
            overruns += int(elapsed > quantum)
        start = min(occupied, quantum)
        capacity = quantum-start
        debt = max(0, occupied-quantum)
        if pending is not None:
            if work <= capacity:
                plan = row['plans'][pending]
                finished = tick*quantum+start+work
                duration = finished-plan['release_ns']
                status = ('error' if 'error' in plan else
                          'late' if duration > row['budget_ms']*1_000_000 else 'on_time')
                event = dict(status=status, completed_ns=finished, modeled_duration_ns=duration)
                if status == 'on_time':
                    event['installed_tick'] = max(tick+1, (finished+quantum-1)//quantum)
                expected[pending] = event
                pending, work = None, 0
            else:
                work -= capacity
    if pending is not None:
        expected[pending] = dict(status='unfinished')
    if len(expected) != len(row['plans']):
        raise ValueError('Incomplete independently reconstructed event census')
    fields = ('status', 'completed_ns', 'modeled_duration_ns', 'installed_tick')
    for cycle, plan in enumerate(row['plans']):
        actual = {k: plan[k] for k in fields if k in plan}
        if actual != expected[cycle]:
            raise ValueError(f'Independent sampled scheduling events differ at release {cycle}')
    if row['control_overruns'] != overruns or row['control_skipped'] != skipped:
        raise ValueError('Independent overrun/debt accounting differs')
    return dict(passed=True, releases=len(expected), physics_ticks=len(row['control_wall_ns']),
                control_overruns=overruns, control_skipped=skipped,
                events_sha256=value_digest(expected))


def make_jobs(rows, study_module=DEFAULT_STUDY):
    if study_module not in STUDY_MODULES:
        raise ValueError('Unsupported Scout study module')
    jobs, seen = [], set()
    for index, row in enumerate(rows):
        key = {k: row[k] for k in KEYS}
        identity = tuple(key.values())
        if identity in seen:
            raise ValueError('Duplicate physical episode identity')
        seen.add(identity)
        if (row.get('completed') is not True or type(row.get('scheduled_releases')) is not int
                or row['scheduled_releases'] != 40 or type(row.get('physics_ticks')) is not int
                or row['physics_ticks'] != 4000 or len(row['plans']) != 40
                or len(row['control_wall_ns']) != 4000 or len(row['control_cpu_ns']) != 4000):
            raise ValueError('Physical replay requires complete 8 s episodes and release/tick census')
        if row['interface'] not in ('step', 'feedback'):
            raise ValueError('Unknown execution interface')
        for cycle, plan in enumerate(row['plans']):
            if (type(plan.get('cycle')) is not int or plan['cycle'] != cycle
                    or plan.get('release_ns') != cycle*200_000_000):
                raise ValueError('Physical release census or clock differs')
        jobs.append(dict(index=index, key=key, episode_sha256=value_digest(row),
                         expected_replay_sha256=value_digest(comparable(row)), row=row))
        if study_module != DEFAULT_STUDY:
            jobs[-1]['study_module'] = study_module
    if not jobs:
        raise ValueError('Empty physical replay census')
    return jobs


def validate_execution_audit(row, audit, *, require_cache=False, require_guard=False):
    calls = row['physics_ticks']-row['control_skipped']
    feedback = calls if row['interface'] == 'feedback' else 0
    expected = dict(audited_control_calls=feedback, eligible_control_calls=feedback,
        feedback_calls=feedback, exact_feedback_calls=feedback,
        step_calls=calls-feedback, skipped_calls=row['control_skipped'],
        skipped_control_ticks=row['control_skipped'], live_state_checks=2*feedback,
        clone_state_checks=feedback, independent_next_step_checks=feedback,
        inverse_infeasible_calls=row['inverse_infeasible'],
        inverse_unconverged_calls=row['inverse_unconverged'])
    if require_cache or 'cache_identity_checks' in audit:
        expected['cache_identity_checks'] = feedback
    if (audit.get('passed') is not True or audit.get('errors') != []
            or audit.get('maximum_independent_next_step_error_mps') != 0.
            or any(type(audit.get(k)) is not int or audit[k] != v for k,v in expected.items())):
        raise ValueError('Incomplete or failed same-state four-wheel execution audit')
    digest = audit.get('computed_feedback_command_sha256')
    if (not isinstance(digest,str) or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('Missing computed four-wheel command trace hash')
    validate_attribution(row,audit.get('violation_attribution'))
    if require_guard or 'guard_counts' in row or 'guard_counts' in audit:
        validate_guard(row,audit)


def validate_guard(row, audit):
    counts=row.get('guard_counts')
    calls=row['physics_ticks']-row['control_skipped']
    held=row['control_overruns']+row['control_skipped'] if row['phase']=='measured' else 0
    applied=row['physics_ticks']-held
    if (row['interface']!='feedback' or not isinstance(counts,dict)
            or set(counts)!=set(GUARD_FIELDS) or audit.get('guard_counts')!=counts
            or type(audit.get('guard_identity_checks')) is not int
            or audit['guard_identity_checks']!=calls
            or any(type(v) is not int or not 0<=v<=calls for v in counts.values())
            or counts['computed_calls']!=calls or counts['applied_calls']!=applied
            or counts['final_infeasible_calls']!=row['inverse_infeasible']
            or counts['final_unconverged_calls']!=row['inverse_unconverged']):
        raise ValueError('Incomplete guarded execution status census')
    for smaller,larger in (
        ('proposal_infeasible_calls','proposal_hold_infeasible_calls'),
        ('restoration_succeeded_calls','restoration_attempted_calls'),
        ('restoration_attempted_calls','rejected_calls'),
        ('exhausted_calls','rejected_calls'),('failed_hold_calls','exhausted_calls'),
        ('held_fallback_infeasible_calls','failed_hold_calls'),
        ('applied_failed_hold_calls','failed_hold_calls'),
        ('applied_infeasible_calls','final_infeasible_calls'),
        ('applied_unconverged_calls','final_unconverged_calls')):
        if counts[smaller]>counts[larger]:
            raise ValueError('Impossible guarded execution status relationship')
    if (counts['rejected_calls']!=counts['proposal_hold_infeasible_calls']
            or counts['restoration_attempted_calls']!=counts['rejected_calls']
            or counts['failed_hold_calls']!=counts['exhausted_calls']
            or counts['restoration_succeeded_calls']+counts['failed_hold_calls']!=counts['rejected_calls']
            or counts['held_fallback_infeasible_calls']!=counts['final_infeasible_calls']
            or counts['applied_infeasible_calls']>counts['applied_failed_hold_calls']):
        raise ValueError('Guard acceptance, rejection and exhaustion census is inconsistent')
    updated=audit['violation_attribution']['feedback_updated']
    for field in ('applied_infeasible_calls','applied_unconverged_calls'):
        if counts[field]!=updated[field]:
            raise ValueError('Guard status and physical application attribution differ')
    if any(counts[key]>applied for key in GUARD_FIELDS if key.startswith('applied_')):
        raise ValueError('Guard applications exceed complete tick census')
    digest=audit.get('guard_diagnostics_sha256')
    if (not isinstance(digest,str) or len(digest)!=64
            or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('Missing complete guarded diagnostics trace hash')


def validate_attribution(row, attribution):
    if not isinstance(attribution,dict) or set(attribution) != set(CATEGORIES):
        raise ValueError('Incomplete physical violation attribution categories')
    held = row['control_overruns']+row['control_skipped'] if row['phase']=='measured' else 0
    expected = (dict(legacy_step=row['physics_ticks'],feedback_updated=0,feedback_held=0)
                if row['interface']=='step' else
                dict(legacy_step=0,feedback_updated=row['physics_ticks']-held,feedback_held=held))
    for category, cell in attribution.items():
        ticks=cell.get('physics_ticks')
        if type(ticks) is not int or ticks != expected[category]:
            raise ValueError('Applied/held physical tick attribution census differs')
        for field in ('violation_ticks','maximum_excess'):
            if not isinstance(cell.get(field),dict) or set(cell[field]) != set(VIOLATIONS):
                raise ValueError('Incomplete physical attribution metric census')
        for key in VIOLATIONS:
            count,peak=cell['violation_ticks'][key],cell['maximum_excess'][key]
            if (type(count) is not int or not 0 <= count <= ticks
                    or type(peak) not in (float,int) or not math.isfinite(peak) or peak < 0
                    or bool(count) != (peak > 0)):
                raise ValueError('Invalid category violation count or raw peak')
        for field,maximum in (('applied_infeasible_calls',row['inverse_infeasible']),
                              ('applied_unconverged_calls',row['inverse_unconverged'])):
            value=cell.get(field)
            if type(value) is not int or not 0 <= value <= min(ticks,maximum):
                raise ValueError('Invalid applied inverse-status attribution')
            if category != 'feedback_updated' and value:
                raise ValueError('Held or legacy commands have no fresh applied inverse status')
    for key in VIOLATIONS:
        if sum(c['violation_ticks'][key] for c in attribution.values()) != row['violation_ticks'][key]:
            raise ValueError('Attributed violations do not sum to the original physical record')
        if max(c['maximum_excess'][key] for c in attribution.values()) != row[EXCESS_FIELDS[key]]:
            raise ValueError('Attributed raw maximum differs from the original physical record')


def replay_record(job, probe, template, case, episode_fn):
    row = job['row']
    result = dict(index=job['index'], key=job['key'], episode_sha256=job['episode_sha256'],
                  expected_replay_sha256=job['expected_replay_sha256'])
    try:
        if value_digest(row) != job['episode_sha256']:
            raise ValueError('Worker episode differs from parent archive')
        events = verify_events(row)
        replay = episode_fn(probe, None, template, case, job['key'], replay_row=row)
        error = replay[DIAGNOSTIC]
        if (type(error) not in (float, int) or not math.isfinite(error)
                or not 0 <= error <= 1e-8):
            raise ValueError('Replayed observation error exceeds frozen tolerance')
        actual_hash = value_digest(comparable(replay))
        if set(replay) != set(row) or actual_hash != job['expected_replay_sha256']:
            raise ValueError('Replay fields, command/physical hashes or complete episode differ')
        execution = probe.execution_audit_result()
        validate_execution_audit(row, execution,
                                 require_cache=job.get('study_module', DEFAULT_STUDY) != DEFAULT_STUDY,
                                 require_guard=job.get('study_module') == GUARD_STUDY)
        result.update(passed=True, replay_sha256=actual_hash,
                      maximum_observation_error=error,
                      event_audit=events,
                      execution_audit=execution,
                      physics_trace_sha256=replay['physics_trace_sha256'],
                      applied_trace_sha256=replay['applied_trace_sha256'])
    except Exception as exc:
        result.update(passed=False, error=repr(exc), traceback=traceback.format_exc())
    return result


def validate_record(job, record):
    for key in ('index', 'key', 'episode_sha256', 'expected_replay_sha256'):
        if record.get(key) != job[key]:
            raise ValueError('Missing, duplicated, reordered or changed physical episode')
    if type(record.get('index')) is not int or type(record.get('passed')) is not bool:
        raise ValueError('Invalid replay status or index')
    if record['passed']:
        error = record.get('maximum_observation_error')
        if (record.get('replay_sha256') != job['expected_replay_sha256']
                or type(error) not in (int, float) or not math.isfinite(error)
                or not 0 <= error <= 1e-8
                or any(record.get(key) != job['row'][key]
                       for key in ('physics_trace_sha256', 'applied_trace_sha256'))):
            raise ValueError('Replay proof or trace hash differs from the archive')
        if record.get('event_audit') != verify_events(job['row']):
            raise ValueError('Independent event reconstruction proof differs')
        validate_execution_audit(job['row'], record.get('execution_audit', {}),
                                 require_cache=job.get('study_module', DEFAULT_STUDY) != DEFAULT_STUDY,
                                 require_guard=job.get('study_module') == GUARD_STUDY)
    elif not isinstance(record.get('error'), str) or not record['error']:
        raise ValueError('Failed replay must preserve its error')


def accumulate_attribution(groups, job, record):
    row=job['row']
    key=tuple(row[k] for k in GROUP_KEYS)
    if key not in groups:
        groups[key]={k:row[k] for k in GROUP_KEYS} | dict(
            episodes=0,verified_episodes=0,failed_episodes=0,scheduled_physics_ticks=0,
            verified_physics_ticks=0,raw_violation_ticks=dict.fromkeys(VIOLATIONS,0),
            raw_maximum_excess=dict.fromkeys(VIOLATIONS,0.),
            audited_feedback_calls=0,
            cache_identity_checks=(0 if job.get('study_module',DEFAULT_STUDY)!=DEFAULT_STUDY else None),
            attribution=empty_attribution())
        if job.get('study_module')==GUARD_STUDY:
            groups[key].update(guard_counts=dict.fromkeys(GUARD_FIELDS,0),guard_identity_checks=0)
    group=groups[key]
    group['episodes']+=1
    group['scheduled_physics_ticks']+=row['physics_ticks']
    for category in VIOLATIONS:
        group['raw_violation_ticks'][category]+=row['violation_ticks'][category]
        group['raw_maximum_excess'][category]=max(group['raw_maximum_excess'][category],row[EXCESS_FIELDS[category]])
    if not record['passed']:
        group['failed_episodes']+=1
        return
    group['verified_episodes']+=1
    group['verified_physics_ticks']+=row['physics_ticks']
    audit=record['execution_audit']
    group['audited_feedback_calls']+=audit['audited_control_calls']
    if group['cache_identity_checks'] is not None:
        group['cache_identity_checks']+=audit['cache_identity_checks']
    if 'guard_counts' in group:
        group['guard_identity_checks']+=audit['guard_identity_checks']
        for field in GUARD_FIELDS:
            group['guard_counts'][field]+=audit['guard_counts'][field]
    for category,source in audit['violation_attribution'].items():
        destination=group['attribution'][category]
        for field in ('physics_ticks','applied_infeasible_calls','applied_unconverged_calls'):
            destination[field]+=source[field]
        for field in VIOLATIONS:
            destination['violation_ticks'][field]+=source['violation_ticks'][field]
            destination['maximum_excess'][field]=max(destination['maximum_excess'][field],source['maximum_excess'][field])


def merge_shards(jobs, paths, output):
    failures, maximum, count, groups = [], 0., 0, {}
    with gzip.open(output, 'xt') as target:
        for path in paths:
            with gzip.open(path, 'rt') as source:
                for line in source:
                    if count >= len(jobs):
                        raise ValueError('Extra physical replay result')
                    record = json.loads(line)
                    validate_record(jobs[count], record)
                    accumulate_attribution(groups,jobs[count],record)
                    if record['passed']:
                        maximum = max(maximum, record['maximum_observation_error'])
                    else:
                        failures.append(dict(index=count, key=record['key'], error=record['error']))
                    target.write(original.encoded(record).decode()+'\n')
                    count += 1
    if count != len(jobs):
        raise ValueError('Incomplete physical replay result census')
    for group in groups.values():
        group['complete_attribution']=group['failed_episodes']==0
        cells=group['attribution'].values()
        if sum(cell['physics_ticks'] for cell in cells)!=group['verified_physics_ticks']:
            raise ValueError('Grouped attribution has incomplete verified tick census')
        if group['complete_attribution']:
            if group['verified_physics_ticks']!=group['scheduled_physics_ticks']:
                raise ValueError('Grouped attribution misses scheduled physical ticks')
            for key in VIOLATIONS:
                if (sum(cell['violation_ticks'][key] for cell in cells)!=group['raw_violation_ticks'][key]
                        or max(cell['maximum_excess'][key] for cell in cells)!=group['raw_maximum_excess'][key]):
                    raise ValueError('Grouped attribution differs from original raw counts or maxima')
    return dict(passed=not failures, episodes=count, failures=failures,
                maximum_observation_error=maximum,
                attribution_groups=[groups[key] for key in sorted(groups)])


def source_hashes(data, registration, study_module=DEFAULT_STUDY):
    run = load_study(study_module)
    return dict(archive_sha256=original.digest(data/'episodes.jsonl.gz'),
                protocol_sha256=original.digest(data/'protocol.json'),
                registration_sha256=original.digest(registration),
                script_sha256=original.digest(__file__),
                study_module_sha256=original.digest(run.__file__),
                execution_audit_sha256=original.digest(inspect.getfile(audit_probe_type(run))),
                base_execution_audit_sha256=original.digest(Path(__file__).with_name('scout_actuation_execution.py')),
                borrowed_driver_sha256=original.digest(original.__file__))


def worker(number, jobs, config):
    directory = Path(config['out'])/'shards'/f'worker-{number:02d}'
    directory.mkdir()
    try:
        for name in original.THREAD_VARIABLES:
            os.environ[name] = '1'
        core = config['cores'][number] if config['cores'] is not None else None
        if core is not None:
            os.sched_setaffinity(0, {core})
        study_module = config.get('study_module', DEFAULT_STUDY)
        run = load_study(study_module)
        AuditedProbe = attributed_probe_type(audit_probe_type(run))
        registration = Path(config['registration'])
        _, frozen = run.check_registration(registration)
        before = run.runtime()
        original._runtime_equal(before, config['runtime'])
        if source_hashes(Path(config['data']), registration, study_module) != config['source_hashes']:
            raise ValueError('Replay inputs or registered sources changed before worker start')
        probe, template = AuditedProbe(Path(config['model'])), run.make_template()
        if probe.manifest != config['model_manifest']:
            raise ValueError('Replay model manifest differs from measured plant')
        cases = {c['case_id']: c for c in frozen['cases']}
        records = directory/'records.jsonl.gz'
        with gzip.open(records, 'xt') as stream:
            for job in jobs:
                result = replay_record(job, probe, template, cases[job['key']['case_id']], run.episode)
                validate_record(job, result)
                stream.write(original.encoded(result).decode()+'\n')
                stream.flush()
        run.check_registration(registration)
        after = run.runtime()
        original._runtime_equal(after, before)
        if (source_hashes(Path(config['data']), registration, study_module) != config['source_hashes']
                or before['affinity'] != after['affinity']):
            raise ValueError('Replay inputs or affinity changed during worker execution')
        original.save_new(directory/'manifest.json', dict(worker=number, pid=os.getpid(), core=core,
            episodes=len(jobs), first_index=jobs[0]['index'], last_index=jobs[-1]['index'],
            jobs_sha256=value_digest(jobs), records_sha256=original.digest(records),
            runtime_before=before, runtime_after=after, model_manifest=probe.manifest,
            source_hashes=config['source_hashes'], study_module=study_module))
    except BaseException:
        original.save_new(directory/'failure.json', dict(worker=number, traceback=traceback.format_exc()))
        raise


def validate_worker(evidence, jobs, number, pid, config, records):
    expected_core = config['cores'][number] if config['cores'] is not None else None
    if (evidence.get('worker') != number or evidence.get('pid') != pid
            or evidence.get('core') != expected_core or evidence.get('episodes') != len(jobs)
            or evidence.get('first_index') != jobs[0]['index']
            or evidence.get('last_index') != jobs[-1]['index']
            or evidence.get('jobs_sha256') != value_digest(jobs)
            or evidence.get('records_sha256') != original.digest(records)
            or evidence.get('source_hashes') != config['source_hashes']
            or evidence.get('study_module') != config.get('study_module', DEFAULT_STUDY)
            or evidence.get('model_manifest') != config['model_manifest']):
        raise ValueError('Physical worker manifest or shard binding differs')
    before, after = evidence['runtime_before'], evidence['runtime_after']
    original._runtime_equal(before, config['runtime'])
    original._runtime_equal(after, before)
    if (before['affinity'] != after['affinity']
            or (expected_core is not None and before['affinity'] != [expected_core])):
        raise ValueError('Physical replay worker affinity differs')


def run_parallel(args):
    for name in original.THREAD_VARIABLES:
        os.environ[name] = '1'
    study_module = getattr(args, 'study_module', DEFAULT_STUDY)
    run = load_study(study_module)
    AuditedProbe = attributed_probe_type(audit_probe_type(run))
    data, out = args.data.resolve(), args.out.resolve()
    registration, model = args.registration.resolve(), args.model.resolve()
    if out == data or out in data.parents or data in out.parents:
        raise ValueError('Replay output must be separate from its measurement archive')
    if out.exists():
        raise FileExistsError(out)
    _, meta, rows = run.load_archive(data, registration)
    if any(row['phase'] != meta['phase'] for row in rows):
        raise ValueError('Episode phase differs from the registered archive')
    jobs = make_jobs(rows, study_module)
    if not 1 <= args.workers <= len(jobs):
        raise ValueError('Each physical replay worker needs at least one episode')
    if args.cores is not None and (len(args.cores) != args.workers
            or len(set(args.cores)) != args.workers or min(args.cores) < 0
            or not hasattr(os, 'sched_setaffinity')):
        raise ValueError('Supply one distinct nonnegative Linux CPU per worker')
    runtime = run.runtime()
    original._runtime_equal(runtime, meta['runtime_before'])
    original._runtime_equal(meta['runtime_after'], meta['runtime_before'])
    probe = AuditedProbe(model)
    if probe.manifest != meta['model_manifest']:
        raise ValueError('Replay model manifest differs from measured plant')
    hashes = source_hashes(data, registration, study_module)
    out.mkdir(parents=True)
    (out/'shards').mkdir()
    config = dict(out=str(out), data=str(data), registration=str(registration), model=str(model),
                  cores=args.cores, runtime=runtime, model_manifest=probe.manifest, source_hashes=hashes,
                  study_module=study_module)
    manifest = dict(schema=1, source_data=str(data), phase=meta['phase'], workers=args.workers,
        start_method='spawn', numerical_threads=1, cores=args.cores, expected_episodes=len(jobs),
        study_module=study_module,
        episode_census_sha256=value_digest([{k: v for k, v in j.items() if k != 'row'} for j in jobs]),
        source_hashes=hashes, runtime=runtime, model_manifest=probe.manifest,
        scope='Untimed independent-process physical replay; no performance measurement')
    original.save_new(out/'launch_manifest.json', manifest)
    processes = []
    try:
        parts = [jobs[len(jobs)*i//args.workers:len(jobs)*(i+1)//args.workers]
                 for i in range(args.workers)]
        context = multiprocessing.get_context('spawn')
        processes = [context.Process(target=worker, args=(i, part, config)) for i, part in enumerate(parts)]
        for process in processes:
            process.start()
        for process in processes:
            process.join()
        if any(p.exitcode != 0 for p in processes):
            raise ValueError(f'Physical replay worker failed: {[p.exitcode for p in processes]}')
        paths, workers = [], []
        for number, part in enumerate(parts):
            directory = out/'shards'/f'worker-{number:02d}'
            path = directory/'records.jsonl.gz'
            evidence = original.read(directory/'manifest.json')
            validate_worker(evidence, part, number, processes[number].pid, config, path)
            paths.append(path)
            workers.append(evidence)
        result_path = out/'physical_replay.jsonl.gz'
        result = merge_shards(jobs, paths, result_path)
        run.check_registration(registration)
        original._runtime_equal(run.runtime(), runtime)
        if hashes != source_hashes(data, registration, study_module):
            raise ValueError('Physical replay sources changed during verification')
        result.update(archive_sha256=hashes['archive_sha256'])
        original.save_new(out/'verification.json', result)
        original.save_new(out/'manifest.json', manifest | dict(passed=result['passed'], workers_evidence=workers,
            replay_sha256=original.digest(result_path), verification_sha256=original.digest(out/'verification.json')))
        if not result['passed']:
            raise ValueError(f'{len(result["failures"])} physical episode replay failures')
        return result
    except BaseException:
        for process in processes:
            if process.pid is not None and process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join()
        original.save_new(out/'failure.json', dict(passed=False, traceback=traceback.format_exc()))
        raise


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'out', 'registration', 'model'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--cores', type=lambda text: [int(x) for x in text.split(',')])
    parser.add_argument('--study-module', choices=STUDY_MODULES, default=DEFAULT_STUDY)
    return parser


def main():
    args = argument_parser().parse_args()
    print(json.dumps(run_parallel(args), indent=2), flush=True)


if __name__ == '__main__':
    main()
