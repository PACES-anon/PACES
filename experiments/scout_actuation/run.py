"""Frozen Scout execution-interface regression; no changes to the horizon QP."""
import argparse
import gzip
import json
import os
from pathlib import Path
import time

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
from experiments.scout_fixed_mpc import design
from experiments.scout_fixed_mpc.backend import Controller, make_template
from experiments.scout_fixed_mpc.run import (request, sources as old_sources, runtime,
    read, save, digest, resource_gate, check_registration as old_check, ERRORS)
from experiments.scout_settle.guidance import SettlingGuidance
from .plant import Probe, Reference, TICK_NS, LIMITS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT/'experiments/scout_fixed_mpc'
RAW = 'episodes.jsonl.gz'
KEYS = ('case_id','method','horizon','budget_ms','order','interface')


def sources():
    result = old_sources()
    for name in ('run.py','plant.py','actuator.py','actuator_smoke.py'):
        p = HERE/name
        result[str(p.relative_to(ROOT))] = digest(p)
    result[str((HERE/'protocol.md').relative_to(ROOT))] = digest(HERE/'protocol.md')
    return result


def registration(path):
    if path.exists():
        raise FileExistsError(path)
    old_check(OLD/'registration.json', OLD/'inputs.json')
    save(path, dict(schema=1,sources=sources(), input_sha256=digest(OLD/'inputs.json'),
        old_registration_sha256=digest(OLD/'registration.json'),
        fixed_selection_sha256=digest(OLD/'data/selection.json'), fixed_horizon=12,
        limits=dict(wheel_speed_mps=.75,wheel_acceleration_mps2=1.),
        success_limits=LIMITS, scope='same old 48 starts; repeated regression, not a new holdout'))


def check_registration(path):
    reg = read(path)
    if (reg['sources'] != sources() or reg['input_sha256'] != digest(OLD/'inputs.json')
        or reg['fixed_selection_sha256'] != digest(OLD/'data/selection.json')
        or reg['old_registration_sha256'] != digest(OLD/'registration.json')):
        raise ValueError('Frozen code, design or fixed selection changed')
    old_check(OLD/'registration.json', OLD/'inputs.json')
    return reg, design.load_design(OLD/'inputs.json')


def schedule(frozen, phase):
    if phase == 'development':
        return [dict(case_id=c['case_id'],method='fixed',horizon=12,budget_ms=0,
                     order='primary',interface=i,phase=phase)
                for c in design.cases(frozen,'development') for i in ('step','feedback')]
    jobs = design.schedule(frozen,phase,dict(selected_horizon=12))
    # Counterbalance interface order within each original episode and reverse
    # the entire order in the second measured block.
    primary = [j for j in jobs if j['order'] == 'primary']
    result = []
    for index, job in enumerate(primary):
        interfaces = ('step','feedback') if index%2 == 0 else ('feedback','step')
        result.extend(job | dict(interface=i,phase=phase) for i in interfaces)
    if phase == 'measured':
        result += [j | {'order':'reverse'} for j in reversed(result)]
    return result


def service_slot(remaining, control_ns, debt_ns):
    """Preemptive planner work with one priority control call each 2 ms.

    This is a sampled single-core scheduling MODEL, not an OS real-time trace.
    A control overrun occupies subsequent slots, whose command is held.
    Return planner remainder, control debt, and within-slot ready offset.
    """
    occupied = debt_ns if debt_ns else control_ns
    available = max(0,TICK_NS-occupied)
    debt = max(0,occupied-TICK_NS)
    ready = None
    if remaining is not None and remaining <= available:
        ready = min(occupied,TICK_NS)+remaining
    return (None if remaining is None else max(0,remaining-available)), debt, ready


def episode(probe, controller, template, case, job, replay_row=None, releases=40):
    probe.reset(case)
    active = Reference.initial(case)
    guidance = SettlingGuidance()
    plans, pending, remaining, debt = [], None, None, 0
    measured = job['phase'] == 'measured'
    max_obs = 0.
    for tick in range(releases*100):
        if tick%100 == 0:
            cycle = tick//100
            obs = probe.observe()
            log = dict(cycle=cycle,release_ns=tick*TICK_NS,observation=obs.tolist())
            if pending is not None:
                log['status'] = 'busy'
            else:
                if replay_row is None:
                    start, start_cpu = time.perf_counter_ns(), time.process_time_ns()
                    log.update(request(controller,template,guidance,obs))
                    if 'error' not in log:
                        reference = Reference(log['queue'],log['requested_x0'][2:4],tick)
                    log['reference_wall_ns'] = time.perf_counter_ns()-start-log['wall_ns']
                    log['service_wall_ns'] = log['wall_ns']+log['reference_wall_ns']
                    log['service_cpu_ns'] = time.process_time_ns()-start_cpu
                else:
                    old = replay_row['plans'][cycle]
                    max_obs = max(max_obs,float(np.max(np.abs(obs-old['observation']))))
                    try:
                        x = guidance(obs)
                    except ERRORS as exc:
                        if ('requested_x0' in old or repr(exc) != old.get('error')
                            or f'{type(exc).__module__}.{type(exc).__qualname__}' != old.get('error_type')):
                            raise ValueError('Guidance failure differs on physical replay') from exc
                    else:
                        if 'requested_x0' not in old or not np.array_equal(x,old['requested_x0']):
                            raise ValueError('Frozen guidance input differs on physical replay')
                    log = dict(old)
                    for key in ('status','installed_tick','completed_ns','modeled_duration_ns'):
                        log.pop(key,None)
                    if 'error' not in log:
                        reference = Reference(log['queue'],log['requested_x0'][2:4],tick)
                if measured:
                    pending, remaining = log, log['service_wall_ns']
                    log['status'] = 'pending'
                else:
                    log.update(status='error' if 'error' in log else 'on_time',
                               completed_ns=tick*TICK_NS,modeled_duration_ns=0)
                    if 'error' not in log:
                        active = reference
                        log['installed_tick'] = tick
            plans.append(log)

        # An accepted plan is installed at the first 2 ms boundary after its
        # service has completed. The high-level reference keeps release age.
        for old in plans[-3:]:
            if old.get('installed_tick') == tick and measured:
                active = Reference(old['queue'],old['requested_x0'][2:4],old['release_ns']//TICK_NS)
        archived = None if replay_row is None else (
            replay_row['control_wall_ns'][tick],replay_row['control_cpu_ns'][tick])
        command, elapsed, prediction = probe.control(active,job['interface'],
            recorded_ns=archived,skip=measured and debt>0)
        if measured and (debt>0 or elapsed>TICK_NS):
            if elapsed>TICK_NS:
                probe.control_overruns += 1
            command = probe.robot.data.ctrl[probe.robot._drives].copy()*probe.robot.radius
            prediction = None
        remaining, debt, ready = service_slot(remaining,elapsed,debt) if measured else (None,0,None)
        if pending is not None and ready is not None:
            finished = tick*TICK_NS+ready
            duration = finished-pending['release_ns']
            pending.update(completed_ns=finished,modeled_duration_ns=duration)
            pending['status'] = 'error' if 'error' in pending else (
                'late' if duration>job['budget_ms']*1_000_000 else 'on_time')
            if pending['status'] == 'on_time':
                pending['installed_tick'] = (finished+TICK_NS-1)//TICK_NS
                # Control for the current tick was already evaluated above.
                pending['installed_tick'] = max(tick+1,pending['installed_tick'])
            pending, remaining = None, None
        probe.physical_step(command,prediction)
    if pending is not None:
        pending['status'] = 'unfinished'
    planning_ok = all(p['status'] not in ('error','unfinished') for p in plans)
    metrics = probe.result(planning_ok)
    row = {k:case[k] for k in ('case_id','split','stratum','distance','side','speed_mps')} | job | metrics | dict(
        initial=probe.initial,plans=plans,completed=True,scheduled_releases=releases,
        success=planning_ok and all(metrics['ending'][k]<=v for k,v in LIMITS.items()),
        control_wall_ns=probe.control_wall_ns,control_cpu_ns=probe.control_cpu_ns,
        maximum_replay_observation_error=max_obs)
    if replay_row is not None:
        ignored = {'maximum_replay_observation_error'}
        if any(row[k] != replay_row[k] for k in row if k not in ignored) or max_obs>1e-8:
            unequal = [k for k in row if k not in ignored and row[k]!=replay_row[k]]
            raise ValueError(f'Physical/command/timing replay differs: {unequal}, {max_obs}')
    return row


def load_archive(path, registration_path=HERE/'registration.json'):
    reg, frozen = check_registration(registration_path)
    meta = read(path/'protocol.json')
    if (meta['registration_sha256'] != digest(registration_path)
        or meta['archive_sha256'] != digest(path/RAW)):
        raise ValueError('Archive lineage differs')
    with gzip.open(path/RAW,'rt') as stream:
        rows = list(map(json.loads,stream))
    jobs = schedule(frozen,meta['phase'])
    if [[r[k] for k in KEYS] for r in rows] != [[j[k] for k in KEYS] for j in jobs]:
        raise ValueError('Incomplete or altered campaign census')
    cases = {c['case_id']:c for c in frozen['cases']}
    for row in rows:
        original = cases[row['case_id']]
        if (row['phase'] != meta['phase'] or row['scheduled_releases'] != 40
            or not row['completed'] or row['physics_ticks'] != 4000
            or len(row['plans']) != 40 or len(row['control_wall_ns']) != 4000
            or len(row['control_cpu_ns']) != 4000
            or any(row[k] != original[k] for k in ('split','stratum','distance','side','speed_mps'))):
            raise ValueError('Population, physical duration or release/control census changed')
    return frozen,meta,rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('register','measure','verify','smoke'))
    parser.add_argument('--registration',type=Path,default=HERE/'registration.json')
    parser.add_argument('--model',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--phase',choices=('development','immediate','measured'))
    parser.add_argument('--shared-host-confirmed',action='store_true')
    args = parser.parse_args()
    if args.action == 'register':
        registration(args.registration)
        return
    if args.action == 'smoke':
        frozen = design.load_design(OLD/'inputs.json')
    else:
        _,frozen = check_registration(args.registration)
    template,probe = make_template(),Probe(args.model)
    if args.action in ('measure','smoke'):
        if args.action == 'measure':
            resource_gate(False,args.shared_host_confirmed)
        phase = args.phase or 'development'
        jobs = schedule(frozen,phase)
        if args.action == 'smoke':
            jobs = jobs[:2]
        args.out.mkdir(parents=True,exist_ok=False)
        cases = {c['case_id']:c for c in frozen['cases']}
        controllers = {m:Controller(template,m,12 if m=='fixed' else None) for m in design.METHODS}
        before = runtime()
        with gzip.open(args.out/RAW,'xt') as stream:
            for index,job in enumerate(jobs):
                row = episode(probe,controllers[job['method']],template,cases[job['case_id']],job)
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                stream.flush()
                print(json.dumps(dict(done=index+1,total=len(jobs),case=job['case_id'],
                    method=job['method'],interface=job['interface'],success=row['success'],
                    acceleration=row['max_wheel_acceleration_excess'],motor_acceleration=row['max_individual_wheel_acceleration_excess'],
                    infeasible=row['inverse_infeasible'])),flush=True)
        after = runtime()
        if before['native_sha256'] != after['native_sha256'] or before['affinity'] != after['affinity']:
            raise ValueError('Native runtime or affinity changed; incomplete evidence retained')
        if args.action == 'measure':
            check_registration(args.registration)
        save(args.out/'protocol.json',dict(phase=phase,archive_sha256=digest(args.out/RAW),
            registration_sha256=digest(args.registration) if args.registration.exists() else None,
            runtime_before=before,runtime_after=after,model_manifest=probe.manifest,
            shared_host=True,exclusive_timing=False,
            scheduling='sampled preemptive single-core model; measured services; 2 ms priority control; overrun holds previous command',
            fixed_horizon=12,selection='unchanged prior development choice; no tuning on regression outcomes'))
    else:
        frozen,meta,rows = load_archive(args.data,args.registration)
        if probe.manifest != meta['model_manifest']:
            raise ValueError('Physical model differs from measured archive')
        cases = {c['case_id']:c for c in frozen['cases']}
        failures,max_obs = [],0.
        for index,row in enumerate(rows):
            job = {k:row[k] for k in (*KEYS,'phase')}
            try:
                replay = episode(probe,None,template,cases[row['case_id']],job,replay_row=row)
                max_obs = max(max_obs,replay['maximum_replay_observation_error'])
            except (ValueError,ArithmeticError,RuntimeError) as exc:
                failures.append(dict(index=index,error=repr(exc)))
            if (index+1)%24 == 0:
                print(f'{index+1}/{len(rows)}',flush=True)
        save(args.data/'verification.json',dict(passed=not failures,episodes=len(rows),
            failures=failures,maximum_observation_error=max_obs,archive_sha256=meta['archive_sha256']))
        if failures:
            raise ValueError(f'{len(failures)} physical replay failures')


if __name__ == '__main__':
    main()
