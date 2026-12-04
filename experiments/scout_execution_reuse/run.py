"""Final shared Scout executor: frozen QP and scheduler, reused inverse guesses."""
import argparse
import gzip
import json
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

from experiments.scout_actuation import run as base
from experiments.scout_fixed_mpc.backend import Controller, make_template
from .plant import Probe
from .execution_audit import AuditedWarmProbe

HERE = Path(__file__).resolve().parent
ROOT, OLD, RAW, KEYS = base.ROOT, base.OLD, base.RAW, base.KEYS
runtime, read, save, digest, episode = base.runtime, base.read, base.save, base.digest, base.episode
AUDIT_PROBE = AuditedWarmProbe


def sources():
    files = base.sources()
    for name in ('actuator.py','plant.py','execution_audit.py','run.py','development.py','protocol.md'):
        p = HERE/name
        files[str(p.relative_to(ROOT))] = digest(p)
    p = ROOT/'scripts/scout_actuation_execution.py'
    files[str(p.relative_to(ROOT))] = digest(p)
    for p in sorted((HERE/'development_evidence').glob('*.json')):
        files[str(p.relative_to(ROOT))] = digest(p)
    return files


def registration(path):
    if path.exists():
        raise FileExistsError(path)
    previous,frozen = base.check_registration(base.HERE/'registration.json')
    save(path,dict(schema=1,sources=sources(),
        predecessor_registration_sha256=digest(base.HERE/'registration.json'),
        input_sha256=previous['input_sha256'],fixed_horizon=12,
        fixed_selection_sha256=previous['fixed_selection_sha256'],
        limits=previous['limits'],success_limits=previous['success_limits'],
        scope='same old 48 starts, shared reused-derivative execution; no QP/threshold/precision changes'))


def check_registration(path):
    reg = read(path)
    previous,frozen = base.check_registration(base.HERE/'registration.json')
    if (reg['sources'] != sources()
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
        or meta['archive_sha256'] != digest(path/RAW)):
        raise ValueError('Archive lineage differs')
    with gzip.open(path/RAW,'rt') as stream:
        rows = list(map(json.loads,stream))
    jobs = schedule(frozen,meta['phase'])
    if [[r[k] for k in KEYS] for r in rows] != [[j[k] for k in KEYS] for j in jobs]:
        raise ValueError('Incomplete or altered reused-executor campaign')
    cases = {c['case_id']:c for c in frozen['cases']}
    for row in rows:
        original = cases[row['case_id']]
        if (row['phase'] != meta['phase'] or row['scheduled_releases'] != 40
            or not row['completed'] or row['physics_ticks'] != 4000
            or len(row['plans']) != 40 or len(row['control_wall_ns']) != 4000
            or len(row['control_cpu_ns']) != 4000
            or any(row[k] != original[k] for k in ('split','stratum','distance','side','speed_mps'))):
            raise ValueError('Population, duration or release/control census changed')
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
        registration(args.registration)
        return
    if args.action=='measure':
        base.resource_gate(False,args.shared_host_confirmed)
        _,frozen = check_registration(args.registration)
    else:
        frozen = base.design.load_design(OLD/'inputs.json')
    phase = args.phase or 'development'
    jobs = schedule(frozen,phase)
    if args.action=='smoke':
        jobs=jobs[:2]
    args.out.mkdir(parents=True,exist_ok=False)
    template,probe = make_template(),Probe(args.model)
    cases = {c['case_id']:c for c in frozen['cases']}
    controllers = {m:Controller(template,m,12 if m=='fixed' else None) for m in base.design.METHODS}
    before = runtime()
    with gzip.open(args.out/RAW,'xt') as stream:
        for index,job in enumerate(jobs):
            row = episode(probe,controllers[job['method']],template,cases[job['case_id']],job)
            stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            stream.flush()
            print(json.dumps(dict(done=index+1,total=len(jobs),case=job['case_id'],method=job['method'],
                success=row['success'],acceleration=row['max_wheel_acceleration_excess'],
                motor_acceleration=row['max_individual_wheel_acceleration_excess'],
                infeasible=row['inverse_infeasible'],overruns=row['control_overruns'],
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
        fixed_horizon=12,selection='unchanged original development N=12; inverse reuse selected on separate engineering inputs',
        executor='validated Jacobian reuse with complete copied-state predictions and explicit stagnation status'))


if __name__=='__main__':
    main()
