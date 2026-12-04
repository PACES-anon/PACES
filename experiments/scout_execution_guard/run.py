"""Separately registered guard study: fixed QP and unchanged sampled scheduler."""
import argparse
import gzip
import inspect
import json
import math
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

from experiments.scout_execution_reuse import run as base
from experiments.scout_actuation import run as scheduler
from experiments.scout_fixed_mpc.backend import Controller, make_template
from .plant import Probe, GUARD_COUNT_FIELDS
from .actuator import GuardedWheelGovernor
from .execution_audit import AuditedGuardProbe

HERE = Path(__file__).resolve().parent
ROOT, OLD, RAW, KEYS = base.ROOT, base.OLD, base.RAW, base.KEYS
runtime, read, save, digest, episode = base.runtime, base.read, base.save, base.digest, base.episode
AUDIT_PROBE = AuditedGuardProbe


def selection_evidence(selection):
    declared=selection.get('evidence_sha256')
    if not isinstance(declared,dict) or not declared:
        raise ValueError('Complete engineering selection evidence is required')
    evidence_root=(HERE/'development_evidence').resolve()
    actual={}
    for name,expected in declared.items():
        path=(ROOT/name).resolve()
        if (not path.is_relative_to(evidence_root) or not path.is_file()
            or path.name=='selection.json' or digest(path)!=expected):
            raise ValueError('Engineering evidence path or hash differs from selection')
        actual[name]=expected
    observed={str(p.relative_to(ROOT.resolve())) for p in evidence_root.rglob('*')
        if p.is_file() and p.suffix in ('.json','.py','.md') and p.name!='selection.json'}
    if set(actual)!=observed:
        raise ValueError('Engineering evidence census differs from selection')
    for name,key in (('actuator.py','selected_actuator_sha256'),
                     ('development.py','development_entrypoint_sha256')):
        if selection.get(key)!=digest(HERE/name):
            raise ValueError('Selected actuator or development entrypoint differs')
    return actual


def guard_configuration(governor=None):
    selection_path=HERE/'development_evidence/selection.json'
    selection=read(selection_path)
    selection_evidence(selection)
    defaults=inspect.signature(GuardedWheelGovernor.__init__).parameters
    actual={key:defaults[key].default for key in ('hold_steps','restoration_iterations')}
    if (selection.get('chosen_hold_steps')!=actual['hold_steps']
        or selection.get('restoration_iterations')!=actual['restoration_iterations']
        or selection.get('constructor_reference_speed_reserve')!=defaults['reference_speed_reserve'].default
        or not selection.get('engineering_scope')):
        raise ValueError('Guard defaults must match the completed engineering selection')
    reserve=selection.get('reference_speed_reserve_mps')
    policy=selection.get('reference_reserve_policy')
    if (type(reserve) not in (int,float) or not math.isfinite(reserve) or not 0<reserve<.75
        or not isinstance(policy,str) or not policy):
        raise ValueError('Guard selection must disclose its physical reference reserve and policy')
    actual.update(reference_speed_reserve_mps=reserve,reference_reserve_policy=policy)
    if governor is not None and (
        governor.hold_steps!=actual['hold_steps']
        or governor.restoration_iterations!=actual['restoration_iterations']
        or governor.reference_speed_reserve!=reserve
        or governor.reference_reserve_policy!=policy):
        raise ValueError('Actual physical governor differs from the selected registered configuration')
    return actual | dict(selection_sha256=digest(selection_path))


def sources():
    files = base.sources()
    for name in ('actuator.py','plant.py','execution_audit.py','run.py','development.py','protocol.md'):
        p = HERE/name
        files[str(p.relative_to(ROOT))] = digest(p)
    p = ROOT/'scripts/scout_actuation_execution.py'
    files[str(p.relative_to(ROOT))] = digest(p)
    for p in sorted((HERE/'development_evidence').glob('*.json')):
        files[str(p.relative_to(ROOT))] = digest(p)
    files.update(selection_evidence(read(HERE/'development_evidence/selection.json')))
    return files


def registration(path,model):
    if path.exists():
        raise FileExistsError(path)
    previous,frozen = base.check_registration(base.HERE/'registration.json')
    if model is None:
        raise ValueError('Register the guard against its actual physical model with --model')
    probe=Probe(model)
    configuration=guard_configuration(probe.governor)
    save(path,dict(schema=1,sources=sources(),guard_configuration=configuration,
        guard_model_manifest=probe.manifest,
        predecessor_registration_sha256=digest(base.HERE/'registration.json'),
        input_sha256=previous['input_sha256'],fixed_horizon=12,
        fixed_selection_sha256=previous['fixed_selection_sha256'],
        limits=previous['limits'],success_limits=previous['success_limits'],
        scope='same old 48 starts, shared guarded execution; no QP/threshold/precision/scheduler changes'))


def check_registration(path):
    reg = read(path)
    previous,frozen = base.check_registration(base.HERE/'registration.json')
    if (reg['sources'] != sources()
        or reg.get('guard_configuration') != guard_configuration()
        or not isinstance(reg.get('guard_model_manifest'),dict)
        or reg.get('fixed_horizon') != 12
        or reg['predecessor_registration_sha256'] != digest(base.HERE/'registration.json')
        or reg['input_sha256'] != previous['input_sha256']
        or reg['fixed_selection_sha256'] != previous['fixed_selection_sha256']
        or reg['limits'] != previous['limits'] or reg['success_limits'] != previous['success_limits']):
        raise ValueError('Executor, inherited solver, inputs, limits or selection changed')
    return reg,frozen


def schedule(frozen,phase):
    # Removing the old-interface arms preserves the original counterbalanced
    # planner/budget order and exact reversal. N=12 is never reselected here.
    return [job for job in base.schedule(frozen,phase) if job['interface']=='feedback']


def load_archive(path,registration_path=HERE/'registration.json'):
    path = Path(path)
    reg,frozen = check_registration(registration_path)
    meta = read(path/'protocol.json')
    if (meta['registration_sha256'] != digest(registration_path)
        or meta['archive_sha256'] != digest(path/RAW)
        or meta.get('guard_configuration') != reg['guard_configuration']
        or meta.get('model_manifest') != reg['guard_model_manifest']):
        raise ValueError('Archive lineage differs')
    with gzip.open(path/RAW,'rt') as stream:
        rows = list(map(json.loads,stream))
    jobs = schedule(frozen,meta['phase'])
    if [[r[k] for k in KEYS] for r in rows] != [[j[k] for k in KEYS] for j in jobs]:
        raise ValueError('Incomplete or altered guarded-executor campaign')
    cases = {c['case_id']:c for c in frozen['cases']}
    for row in rows:
        original = cases[row['case_id']]
        if (row['phase'] != meta['phase'] or row['scheduled_releases'] != 40
            or not row['completed'] or row['physics_ticks'] != 4000
            or len(row['plans']) != 40 or len(row['control_wall_ns']) != 4000
            or len(row['control_cpu_ns']) != 4000
            or any(row[k] != original[k] for k in ('split','stratum','distance','side','speed_mps'))):
            raise ValueError('Population, duration or release/control census changed')
        counts=row.get('guard_counts')
        if (not isinstance(counts,dict) or set(counts)!=set(GUARD_COUNT_FIELDS)
            or any(type(v) is not int or not 0<=v<=4000 for v in counts.values())
            or counts['computed_calls']!=4000-row['control_skipped']
            or counts['final_infeasible_calls']!=row['inverse_infeasible']
            or counts['final_unconverged_calls']!=row['inverse_unconverged']):
            raise ValueError('Guard accounting differs from the complete physical census')
    return frozen,meta,rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('register','measure','smoke'))
    parser.add_argument('--registration',type=Path,default=HERE/'registration.json')
    parser.add_argument('--model',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--phase',choices=('development','immediate','measured'))
    parser.add_argument('--shared-host-confirmed',action='store_true')
    args = parser.parse_args()
    if args.action=='register':
        registration(args.registration,args.model)
        return
    if args.action=='measure':
        scheduler.resource_gate(False,args.shared_host_confirmed)
        reg,frozen = check_registration(args.registration)
    else:
        frozen = scheduler.design.load_design(OLD/'inputs.json')
    phase = args.phase or 'development'
    jobs = schedule(frozen,phase)
    if args.action=='smoke':
        jobs=jobs[:2]
    args.out.mkdir(parents=True,exist_ok=False)
    template,probe = make_template(),Probe(args.model)
    if args.action=='measure':
        if (guard_configuration(probe.governor)!=reg['guard_configuration']
            or probe.manifest!=reg['guard_model_manifest']):
            raise ValueError('Measured physical model or guard defaults differ from registration')
    cases = {c['case_id']:c for c in frozen['cases']}
    controllers = {m:Controller(template,m,12 if m=='fixed' else None) for m in scheduler.design.METHODS}
    before = runtime()
    with gzip.open(args.out/RAW,'xt') as stream:
        for index,job in enumerate(jobs):
            row = episode(probe,controllers[job['method']],template,cases[job['case_id']],job)
            stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            stream.flush()
            print(json.dumps(dict(done=index+1,total=len(jobs),case=job['case_id'],method=job['method'],
                success=row['success'],acceleration=row['max_wheel_acceleration_excess'],
                motor_acceleration=row['max_individual_wheel_acceleration_excess'],
                guard=row['guard_counts'],infeasible=row['inverse_infeasible'],overruns=row['control_overruns'],
                skipped=row['control_skipped'])),flush=True)
    after = runtime()
    if before['native_sha256'] != after['native_sha256'] or before['affinity'] != after['affinity']:
        raise ValueError('Native runtime or affinity changed; incomplete evidence retained')
    if args.action=='measure':
        check_registration(args.registration)
    save(args.out/'protocol.json',dict(phase=phase,archive_sha256=digest(args.out/RAW),
        registration_sha256=digest(args.registration) if args.registration.exists() else None,
        runtime_before=before,runtime_after=after,model_manifest=probe.manifest,
        shared_host=True,exclusive_timing=False,
        scheduling='same frozen sampled preemptive single-core model; measured service; 2 ms priority control; overrun holds previous command',
        fixed_horizon=12,selection='unchanged original development N=12; guard parameters selected on disclosed engineering inputs; original test starts remain repeated validation',
        guard_configuration=guard_configuration(probe.governor) if args.action=='measure' else None,
        executor='bounded guarded wheel proposals; rejected proposals, restored commands and unaccepted held fallbacks recorded separately'))


if __name__=='__main__':
    main()
