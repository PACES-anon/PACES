"""Complete, untimed, process-isolated numerical audit of Scout actuation runs.

The parent admits the complete new archive and every release before spawning
workers.  Each attempted input is audited independently, including identical
states reached under different execution interfaces.  All control-queue entries
are retained.  Parallel execution is post-processing only, never timing evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import importlib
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

KEYS = ('phase','case_id','method','horizon','budget_ms','order','interface','cycle')
EXTRA_KEYS = tuple(k for k in KEYS if k not in original.KEYS)
STUDY_MODULES = ('experiments.scout_actuation.run', 'experiments.scout_execution_reuse.run',
                 'experiments.scout_execution_guard.run')
DEFAULT_STUDY = STUDY_MODULES[0]


def load_study(name=DEFAULT_STUDY):
    if name not in STUDY_MODULES:
        raise ValueError('Unsupported Scout study module')
    return importlib.import_module(name)


def make_jobs(rows):
    jobs, skipped, seen = [], [], set()
    for episode_index, episode in enumerate(rows):
        count = episode['scheduled_releases']
        if type(count) is not int or count <= 0 or episode.get('completed') is not True:
            raise ValueError('Numerical audit requires complete physical episodes')
        if len(episode['plans']) != count:
            raise ValueError('Missing or extra release in complete episode')
        if episode['interface'] not in ('step','feedback'):
            raise ValueError('Unknown execution interface')
        for plan_index, plan in enumerate(episode['plans']):
            if (type(plan.get('cycle')) is not int or plan['cycle'] != plan_index
                    or plan.get('release_ns') != plan_index*200_000_000):
                raise ValueError('Release census or release clock differs')
            key = {k:episode[k] for k in KEYS[:-1]} | dict(cycle=plan_index)
            identity = tuple(key.values())
            if identity in seen:
                raise ValueError('Duplicate episode/request identity')
            seen.add(identity)
            if 'requested_x0' not in plan:
                if plan.get('status') not in ('busy','error','unfinished'):
                    raise ValueError('Returned plan lacks a frozen numerical input')
                skipped.append(dict(key=key,status=plan.get('status'),reason='no_requested_x0'))
                continue
            x = plan['requested_x0']
            if (not isinstance(x,list) or len(x) != 6 or any(
                    type(v) not in (float,int) or not math.isfinite(v) for v in x)):
                raise ValueError('Invalid frozen numerical input')
            if plan.get('status') == 'busy':
                raise ValueError('Busy release cannot carry an attempted numerical input')
            fields = ('error','error_type') if 'error' in plan else ('T','J','queue')
            returned = {k:plan[k] for k in fields}
            job = dict(index=len(jobs),episode_index=episode_index,plan_index=plan_index,
                       key=key,requested_x0=x,returned=returned)
            job['request_sha256'] = original.value_digest(job)
            jobs.append(job)
    if not jobs:
        raise ValueError('No frozen numerical inputs')
    if len(jobs)+len(skipped) != sum(r['scheduled_releases'] for r in rows):
        raise ValueError('Incomplete release census')
    return jobs,skipped


def old_job(job):
    return job | dict(key={k:job['key'][k] for k in original.KEYS})


def audit_record(job, template, selected, controllers, backend, np):
    record = original.original_record(old_job(job),template,selected,controllers,backend,np)
    return {k:job['key'][k] for k in EXTRA_KEYS} | record


def validate_record(job, record, selected=None, model_key=None):
    if not original._same_json({k:record.get(k) for k in KEYS},job['key']):
        raise ValueError('Execution-interface request identity differs')
    original.validate_record(old_job(job),record,selected,model_key)


def merge_shards(jobs, paths, output, selected=None, model_key=None, serial_prefix=()):
    counts, failures, position = Counter(), [], 0
    with gzip.open(output,'xt') as target:
        for path in paths:
            with gzip.open(path,'rt') as source:
                for line in source:
                    envelope = json.loads(line)
                    if position >= len(jobs):
                        raise ValueError('Extra worker request')
                    job = jobs[position]
                    if (envelope['index'] != position
                            or envelope['request_sha256'] != job['request_sha256']):
                        raise ValueError('Missing, duplicate, reordered or changed worker request')
                    record = envelope['record']
                    validate_record(job,record,selected,model_key)
                    if position < len(serial_prefix) and not original._same_json(record,serial_prefix[position]):
                        raise ValueError('Spawned audit differs from serial numerical prefix')
                    counts[record.get('status','audit_error')] += 1
                    if not record['passed']:
                        failures.append(job['key'])
                    target.write(original.encoded(record).decode()+'\n')
                    position += 1
    if position != len(jobs):
        raise ValueError('Incomplete numerical request census')
    return dict(passed=bool(position) and not failures,complete_audit=True,
                audited_requests=position,status_counts=dict(counts),failures=failures,
                serial_prefix_exact_rows=len(serial_prefix))


def _source_hashes(data, registration, study_module=DEFAULT_STUDY):
    run = load_study(study_module)
    return dict(archive_sha256=original.digest(data/'episodes.jsonl.gz'),
        protocol_sha256=original.digest(data/'protocol.json'),
        registration_sha256=original.digest(registration),
        script_sha256=original.digest(__file__),
        study_module_sha256=original.digest(run.__file__),
        borrowed_driver_sha256=original.digest(original.__file__))


def _worker(number, jobs, config):
    directory = Path(config['out'])/'shards'/f'worker-{number:02d}'
    directory.mkdir()
    try:
        for name in original.THREAD_VARIABLES:
            os.environ[name] = '1'
        core = config['cores'][number] if config['cores'] is not None else None
        if core is not None:
            os.sched_setaffinity(0,{core})
        study_module = config.get('study_module', DEFAULT_STUDY)
        run = load_study(study_module)
        from experiments.scout_fixed_mpc import backend
        import numpy as np
        run.check_registration(Path(config['registration']))
        before = run.runtime()
        original._runtime_equal(before,config['runtime'])
        if _source_hashes(Path(config['data']),config['registration'],study_module) != config['source_hashes']:
            raise ValueError('Sources changed before numerical replay')
        template = backend.make_template()
        selected = config['selected']
        controllers = {m:backend.Controller(template,m,selected if m=='fixed' else None)
                       for m in original.METHODS}
        records = directory/'records.jsonl.gz'
        with gzip.open(records,'xt') as stream:
            for job in jobs:
                record = audit_record(job,template,selected,controllers,backend,np)
                validate_record(job,record,selected,config['model_key'])
                envelope = dict(index=job['index'],request_sha256=job['request_sha256'],record=record)
                stream.write(original.encoded(envelope).decode()+'\n')
        run.check_registration(Path(config['registration']))
        after = run.runtime()
        original._runtime_equal(after,before)
        if (_source_hashes(Path(config['data']),config['registration'],study_module) != config['source_hashes']
                or after['affinity'] != before['affinity']):
            raise ValueError('Sources or worker affinity changed')
        original.save_new(directory/'manifest.json',dict(worker=number,pid=os.getpid(),core=core,
            requests=len(jobs),first_index=jobs[0]['index'],last_index=jobs[-1]['index'],
            jobs_sha256=original.value_digest(jobs),records_sha256=original.digest(records),
            runtime_before=before,runtime_after=after,study_module=study_module,
            **{k:config[k] for k in ('registration_sha256','archive_sha256','script_sha256')}))
    except BaseException:
        original.save_new(directory/'failure.json',dict(worker=number,traceback=traceback.format_exc()))
        raise


def run_parallel(args):
    for name in original.THREAD_VARIABLES:
        os.environ[name] = '1'
    study_module = getattr(args, 'study_module', DEFAULT_STUDY)
    run = load_study(study_module)
    from experiments.scout_fixed_mpc import backend
    import numpy as np
    data,out,registration = args.data.resolve(),args.out.resolve(),args.registration.resolve()
    if out == data or data in out.parents or out in data.parents:
        raise ValueError('Audit output must be separate from source archive')
    if out.exists():
        raise FileExistsError(out)
    frozen,meta,rows = run.load_archive(data,registration)
    jobs,skipped = make_jobs(rows)
    if not 1 <= args.workers <= len(jobs):
        raise ValueError('Every worker needs at least one request')
    if args.cores is not None and (len(args.cores) != args.workers
            or len(set(args.cores)) != args.workers or min(args.cores) < 0
            or not hasattr(os,'sched_setaffinity')):
        raise ValueError('Use one distinct nonnegative Linux core per worker')
    source_hashes = _source_hashes(data,registration,study_module)
    reg = original.read(registration)
    selected = reg['fixed_horizon']
    model_key = original.read(run.OLD/'registration.json')['model_key']
    runtime = run.runtime()
    original._runtime_equal(runtime,meta['runtime_before'])
    out.mkdir(parents=True)
    (out/'shards').mkdir()
    config = dict(out=str(out),data=str(data),registration=str(registration),selected=selected,
                  model_key=model_key,cores=args.cores,runtime=runtime,study_module=study_module,
                  source_hashes=source_hashes,**source_hashes)
    manifest = dict(schema=1,source_data=str(data),phase=meta['phase'],workers=args.workers,
        start_method='spawn',numerical_threads=1,cores=args.cores,selected_horizon=selected,
        study_module=study_module,
        complete_audit=True,expected_episodes=len(rows),expected_releases=len(jobs)+len(skipped),
        expected_requests=len(jobs),request_census_sha256=original.value_digest(jobs),
        skipped_without_requested_x0=skipped,source_hashes=source_hashes,model_key=model_key,
        scope='Untimed parallel numerical post-processing; no latency or real-time performance claim')
    original.save_new(out/'launch_manifest.json',manifest)
    # A short exact serial-prefix admission checks the spawned execution path;
    # it does not replace complete per-request worker coverage.
    template = backend.make_template()
    controllers = {m:backend.Controller(template,m,selected if m=='fixed' else None)
                   for m in original.METHODS}
    serial = [audit_record(job,template,selected,controllers,backend,np) for job in jobs[:8]]
    with gzip.open(out/'serial_prefix.jsonl.gz','xt') as stream:
        for job,record in zip(jobs,serial):
            validate_record(job,record,selected,model_key)
            stream.write(original.encoded(record).decode()+'\n')
    parts = [jobs[len(jobs)*i//args.workers:len(jobs)*(i+1)//args.workers]
             for i in range(args.workers)]
    context = multiprocessing.get_context('spawn')
    processes = [context.Process(target=_worker,args=(i,part,config)) for i,part in enumerate(parts)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    if any(p.exitcode != 0 for p in processes):
        original.save_new(out/'failure.json',dict(reason='worker_failure',exitcodes=[p.exitcode for p in processes]))
        raise ValueError('Worker failure; raw evidence retained, no passing audit emitted')
    paths,evidence = [],[]
    for i,part in enumerate(parts):
        directory = out/'shards'/f'worker-{i:02d}'
        worker = original.read(directory/'manifest.json')
        path = directory/'records.jsonl.gz'
        original.validate_worker(worker,part,i,processes[i].pid,config,path)
        if worker.get('study_module') != study_module:
            raise ValueError('Numerical worker selected a different study module')
        paths.append(path)
        evidence.append(worker)
    output = out/'same_input.jsonl.gz'
    checked = merge_shards(jobs,paths,output,selected,model_key,serial)
    run.check_registration(registration)
    if source_hashes != _source_hashes(data,registration,study_module):
        raise ValueError('Sources changed during complete audit')
    original._runtime_equal(run.runtime(),runtime)
    checked.update(archive_sha256=source_hashes['archive_sha256'],audit_sha256=original.digest(output),
                   expected_releases=len(jobs)+len(skipped),skipped_requests=len(skipped))
    original.save_new(out/'same_input_check.json',checked)
    original.save_new(out/'manifest.json',manifest | dict(passed=checked['passed'],workers_evidence=evidence,
        audit_sha256=checked['audit_sha256'],check_sha256=original.digest(out/'same_input_check.json')))
    if not checked['passed']:
        raise ValueError('Numerical audit found failures; no positive equivalence claim')
    return checked


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data','out','registration'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--cores',type=lambda text:[int(x) for x in text.split(',')])
    parser.add_argument('--study-module',choices=STUDY_MODULES,default=DEFAULT_STUDY)
    return parser


def main():
    args = argument_parser().parse_args()
    print(json.dumps(run_parallel(args),indent=2),flush=True)


if __name__ == '__main__':
    main()
