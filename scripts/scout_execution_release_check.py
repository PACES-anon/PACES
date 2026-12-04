"""Bind the complete Scout publication evidence without rerunning experiments.

Checks registered sources, report admission, every worker shard and its ordered
merge, and all copied proof files. Numerical/physics kernels are never invoked.
Archived native-runtime hashes are checked for internal consistency; this does
not require the publishing computer to have the measurement host's binaries.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import importlib
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts import scout_actuation_audit as numerical
from scripts import scout_actuation_verify as physical
from scripts import scout_fixed_audit_parallel as original

STUDIES=dict(actuation='experiments.scout_actuation',reuse='experiments.scout_execution_reuse',
             guard='experiments.scout_execution_guard')
RELEASE_STUDIES=('actuation','reuse')
PHASES=('development','immediate','measured')


def equal(actual,expected,message):
    if not original._same_json(actual,expected):raise ValueError(message)


class ArtifactLedger:
    def __init__(self):self.items={}

    def bind(self,path,expected=None,label=None):
        path=Path(path).resolve()
        if not path.is_file():raise FileNotFoundError(path)
        actual=original.digest(path)
        if expected is not None and actual!=expected:
            raise ValueError(f'Artifact hash differs: {path}')
        previous=self.items.get(str(path))
        if previous is not None and previous['sha256']!=actual:
            raise ValueError(f'Artifact changed during release check: {path}')
        item=self.items.setdefault(str(path),dict(path=str(path),sha256=actual,
            bytes=path.stat().st_size,claims=[]))
        claim=dict(label=label or path.name,expected_sha256=expected)
        if claim not in item['claims']:item['claims'].append(claim)
        return actual

    def read(self,path,expected=None,label=None):
        self.bind(path,expected,label)
        def invalid(value):raise ValueError(f'Nonfinite JSON token {value}: {path}')
        return json.loads(Path(path).read_text(),parse_constant=invalid)

    def unchanged(self):
        for item in list(self.items.values()):self.bind(item['path'],item['sha256'],'final unchanged check')

    def result(self):return [self.items[key] for key in sorted(self.items)]


def records(path):
    with gzip.open(path,'rt') as stream:
        for line in stream:
            if not line.strip():raise ValueError(f'Blank record: {path}')
            yield json.loads(line)


def manifest_pair(directory,ledger):
    directory=Path(directory)
    if (directory/'failure.json').exists():raise ValueError(f'Failed attempt retained at {directory}')
    launch=ledger.read(directory/'launch_manifest.json',label='launch manifest')
    final=ledger.read(directory/'manifest.json',label='final manifest')
    equal({k:final.get(k) for k in launch},launch,'Final manifest differs from its launch declaration')
    if final.get('passed') is not True:raise ValueError('Final manifest is not passing')
    count=launch.get('workers')
    if type(count) is not int or count<1:raise ValueError('Invalid worker census')
    if launch.get('start_method')!='spawn' or launch.get('numerical_threads')!=1:
        raise ValueError('Unexpected worker process/thread configuration')
    evidence=final.get('workers_evidence')
    if not isinstance(evidence,list) or len(evidence)!=count:
        raise ValueError('Incomplete worker evidence list')
    cores=launch.get('cores')
    if cores is not None and (not isinstance(cores,list) or len(cores)!=count
            or len(set(cores))!=count or any(type(c) is not int or c<0 for c in cores)):
        raise ValueError('Invalid declared worker affinities')
    expected={f'worker-{i:02d}' for i in range(count)}
    observed={p.name for p in (directory/'shards').iterdir() if p.is_dir()}
    if observed!=expected:raise ValueError('Missing or extra worker shard directories')
    return launch,final


def source_bindings(kind,data,registration,run,declared,ledger):
    mapping=dict(archive_sha256=data/'episodes.jsonl.gz',protocol_sha256=data/'protocol.json',
        registration_sha256=registration,study_module_sha256=Path(run.__file__),
        borrowed_driver_sha256=Path(original.__file__))
    if kind=='physical':
        mapping.update(script_sha256=Path(physical.__file__),
            execution_audit_sha256=Path(inspect.getfile(physical.audit_probe_type(run))),
            base_execution_audit_sha256=ROOT/'scripts/scout_actuation_execution.py')
    else:mapping['script_sha256']=Path(numerical.__file__)
    if not isinstance(declared,dict) or set(declared)!=set(mapping):
        raise ValueError('Unmapped or missing source-hash declarations')
    for key,path in mapping.items():
        expected=declared[key]
        if key=='script_sha256' and original.digest(path)!=expected:
            # Only the two explicitly versioned orchestration tools may bind a
            # retained historical copy. Core, registry and borrowed numerical
            # code must still match their actual registered files exactly.
            if (not isinstance(expected,str) or len(expected)!=64
                    or any(c not in '0123456789abcdef' for c in expected)):
                raise ValueError('Invalid historical tool hash')
            snapshot=ROOT/'scripts/evidence_sources'/expected/path.name
            ledger.bind(snapshot,expected,f'{kind} historic tool binding: {path.relative_to(ROOT)}; original proof was not rerun with the current tool')
        else:
            ledger.bind(path,expected,f'{kind} source: {key}')


def worker_binding(directory,number,final,ledger):
    path=directory/'shards'/f'worker-{number:02d}'
    if (path/'failure.json').exists():raise ValueError(f'Worker failure evidence at {path}')
    evidence=ledger.read(path/'manifest.json',label='worker manifest')
    equal(evidence,final['workers_evidence'][number],'Worker manifest differs from embedded final evidence')
    if type(evidence.get('pid')) is not int or evidence['pid']<=0:
        raise ValueError('Invalid recorded worker process identity')
    record_path=path/'records.jsonl.gz'
    ledger.bind(record_path,evidence['records_sha256'],'complete worker raw records')
    return evidence,record_path


def common_launch(launch,module,phase,job_count):
    if launch.get('study_module')!=module or launch.get('phase')!=phase:
        raise ValueError('Evidence belongs to another study or phase')
    if Path(launch.get('source_data','')).name!=phase:
        raise ValueError('Recorded source directory is inconsistent with its phase')
    if launch['workers']>job_count:raise ValueError('More workers than replay jobs')


def check_physical(run,module,data,replay_dir,registration,meta,rows,ledger):
    jobs=physical.make_jobs(rows,module)
    launch,final=manifest_pair(replay_dir,ledger)
    common_launch(launch,module,meta['phase'],len(jobs))
    equal(launch.get('expected_episodes'),len(jobs),'Physical launch census differs')
    equal(launch.get('episode_census_sha256'),physical.value_digest([
        {k:v for k,v in job.items() if k!='row'} for job in jobs]),'Physical job digest differs')
    source_bindings('physical',data,registration,run,launch['source_hashes'],ledger)
    equal(launch['model_manifest'],meta['model_manifest'],'Physical proof model differs from measurement')
    original._runtime_equal(launch['runtime'],meta['runtime_before'])
    original._runtime_equal(meta['runtime_after'],meta['runtime_before'])
    config=dict(cores=launch['cores'],source_hashes=launch['source_hashes'],
        runtime=launch['runtime'],model_manifest=launch['model_manifest'],study_module=module)
    merged_path=replay_dir/'physical_replay.jsonl.gz'
    ledger.bind(merged_path,final['replay_sha256'],'merged physical replay')
    proof_path=replay_dir/'verification.json'
    proof=ledger.read(proof_path,final['verification_sha256'],'root physical proof')
    ledger.bind(data/'verification.json',original.digest(proof_path),'phase physical proof copy')
    position,maximum,groups=0,0.,{}
    merged=iter(records(merged_path))
    worker_counts=[]
    for number in range(launch['workers']):
        part=jobs[len(jobs)*number//launch['workers']:len(jobs)*(number+1)//launch['workers']]
        evidence,path=worker_binding(replay_dir,number,final,ledger)
        physical.validate_worker(evidence,part,number,evidence['pid'],config,path)
        count=0
        for record in records(path):
            if count>=len(part):raise ValueError('Extra physical worker record')
            physical.validate_record(part[count],record)
            if record.get('passed') is not True:raise ValueError('Physical replay contains a failed episode')
            equal(record,next(merged,None),'Physical merged sequence differs from ordered worker raw')
            physical.accumulate_attribution(groups,part[count],record)
            maximum=max(maximum,record['maximum_observation_error'])
            count+=1;position+=1
        if count!=len(part):raise ValueError('Incomplete physical worker record count')
        worker_counts.append(count)
    if next(merged,None) is not None:raise ValueError('Extra merged physical record')
    for group in groups.values():group['complete_attribution']=group['failed_episodes']==0
    expected=dict(passed=True,episodes=position,failures=[],maximum_observation_error=maximum,
        attribution_groups=[groups[key] for key in sorted(groups)],archive_sha256=meta['archive_sha256'])
    equal(proof,expected,'Physical proof is not the complete recomputed worker summary')
    return dict(passed=True,episodes=position,worker_records=worker_counts,
        maximum_observation_error=maximum,archive_sha256=meta['archive_sha256'],
        source_data_recorded=launch['source_data'],proof_sha256=original.digest(proof_path),
        merged_sha256=final['replay_sha256'])


def numerical_directory(root,phase):
    candidates=[root/f'audit_{phase}',root/'audits'/phase]
    found=[p for p in candidates if p.exists()]
    if len(found)!=1:raise ValueError(f'Expected one numerical audit directory, found {found}')
    return found[0]


def check_numerical(run,module,data,directory,registration,meta,rows,ledger):
    jobs,skipped=numerical.make_jobs(rows)
    launch,final=manifest_pair(directory,ledger)
    common_launch(launch,module,meta['phase'],len(jobs))
    source_bindings('numerical',data,registration,run,launch['source_hashes'],ledger)
    reg=ledger.read(registration,label='selected fixed horizon registration')
    original_reg=ledger.read(run.OLD/'registration.json',label='original numerical-model registration')
    selected,model_key=reg['fixed_horizon'],original_reg['model_key']
    expectations=dict(complete_audit=True,expected_episodes=len(rows),expected_requests=len(jobs),
        expected_releases=len(jobs)+len(skipped),selected_horizon=selected,model_key=model_key,
        request_census_sha256=original.value_digest(jobs),skipped_without_requested_x0=skipped)
    equal({k:launch.get(k) for k in expectations},expectations,'Numerical launch census/model differs')
    original._runtime_equal(meta['runtime_after'],meta['runtime_before'])
    config=dict(cores=launch['cores'],runtime=meta['runtime_before'],**launch['source_hashes'])
    merged_path=directory/'same_input.jsonl.gz'
    ledger.bind(merged_path,final['audit_sha256'],'merged complete numerical audit')
    check_path=directory/'same_input_check.json'
    check=ledger.read(check_path,final['check_sha256'],'root numerical audit check')
    ledger.bind(data/'same_input.jsonl.gz',final['audit_sha256'],'phase numerical audit copy')
    ledger.bind(data/'same_input_check.json',original.digest(check_path),'phase numerical check copy')
    prefix_path=directory/'serial_prefix.jsonl.gz'
    ledger.bind(prefix_path,label='serial numerical prefix')
    prefix=list(records(prefix_path))
    if len(prefix)!=min(8,len(jobs)):
        raise ValueError('Serial prefix does not match the registered audit driver census')
    position,counts,worker_counts=0,Counter(),[]
    merged=iter(records(merged_path))
    for number in range(launch['workers']):
        part=jobs[len(jobs)*number//launch['workers']:len(jobs)*(number+1)//launch['workers']]
        evidence,path=worker_binding(directory,number,final,ledger)
        original.validate_worker(evidence,part,number,evidence['pid'],config,path)
        if evidence.get('study_module')!=module:raise ValueError('Numerical worker study differs')
        count=0
        for envelope in records(path):
            if count>=len(part):raise ValueError('Extra numerical worker record')
            job=part[count]
            if envelope.get('index')!=position or envelope.get('request_sha256')!=job['request_sha256']:
                raise ValueError('Numerical worker order or frozen request differs')
            record=envelope['record']
            numerical.validate_record(job,record,selected,model_key)
            if record.get('passed') is not True:raise ValueError('Numerical audit contains a failed request')
            equal(record,next(merged,None),'Numerical merged sequence differs from ordered worker raw')
            if position<len(prefix):equal(record,prefix[position],'Serial numerical prefix differs')
            counts[record['status']]+=1
            position+=1;count+=1
        if count!=len(part):raise ValueError('Incomplete numerical worker record count')
        worker_counts.append(count)
    if next(merged,None) is not None:raise ValueError('Extra merged numerical record')
    expected=dict(passed=True,complete_audit=True,audited_requests=position,status_counts=dict(counts),
        failures=[],serial_prefix_exact_rows=len(prefix),archive_sha256=meta['archive_sha256'],
        audit_sha256=final['audit_sha256'],expected_releases=len(jobs)+len(skipped),skipped_requests=len(skipped))
    equal(check,expected,'Numerical check is not the complete recomputed worker census')
    return dict(passed=True,scheduled_releases=len(jobs)+len(skipped),audited_requests=position,
        skipped_without_input=len(skipped),status_counts=dict(counts),worker_records=worker_counts,
        source_data_recorded=launch['source_data'],check_sha256=original.digest(check_path),
        merged_sha256=final['audit_sha256'])


def admitted_report(reporting,data,registration,phase,ledger):
    # The report generates an immediate execution-check artifact. Use a local
    # read-through staging directory so earlier reports/proofs are never changed.
    if phase=='immediate':
        with TemporaryDirectory(prefix='scout-release-admission-') as temp:
            staged=Path(temp)/phase;staged.mkdir()
            for name in ('episodes.jsonl.gz','protocol.json','verification.json',
                         'same_input.jsonl.gz','same_input_check.json'):
                (staged/name).symlink_to((data/name).resolve())
            admitted=reporting.load_admitted(staged,registration)
    else:admitted=reporting.load_admitted(data,registration)
    ledger.bind(reporting.__file__,label='current report admission implementation')
    if hasattr(reporting,'previous'):
        ledger.bind(reporting.previous.__file__,label='shared statistics and proof admission')
    if hasattr(reporting,'reuse'):
        ledger.bind(reporting.reuse.__file__,label='shared immediate execution identity admission')
    return dict(passed=True,episodes=len(admitted['per_episode']),groups=len(admitted['groups']),
        report_semantic_sha256=physical.value_digest(admitted),
        admission_scope=admitted['provenance']['admission_scope'])


def check_phase(study,root,phase,ledger,registration=None):
    for tool in (physical,numerical,original):
        ledger.bind(tool.__file__,label='current release-validation helper; distinct from original evidence-producing tool')
    package=STUDIES[study];module=package+'.run'
    run=physical.load_study(module)
    reporting=importlib.import_module(package+'.report')
    registration=Path(registration or run.HERE/'registration.json').resolve()
    reg,_=run.check_registration(registration)
    ledger.bind(registration,label='study registration')
    for name,digest in reg['sources'].items():ledger.bind(ROOT/name,digest,'registered dependency')
    data=Path(root).resolve()/phase
    _,meta,rows=run.load_archive(data,registration)
    if meta['phase']!=phase:raise ValueError('Phase directory and archive label differ')
    ledger.bind(data/'protocol.json',label='measurement protocol')
    ledger.bind(data/'episodes.jsonl.gz',meta['archive_sha256'],'complete measured archive')
    replay=check_physical(run,module,data,Path(root).resolve()/'replays'/phase,
                          registration,meta,rows,ledger)
    audit=None
    if phase!='development':
        audit=check_numerical(run,module,data,numerical_directory(Path(root).resolve(),phase),
                              registration,meta,rows,ledger)
    report=admitted_report(reporting,data,registration,phase,ledger)
    return dict(study=study,phase=phase,passed=True,episodes=len(rows),
        registration_sha256=original.digest(registration),archive_sha256=meta['archive_sha256'],
        physical=replay,numerical=audit,report=report)


def argument_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',choices=('all',*STUDIES),default='all')
    parser.add_argument('--include-guard',action='store_true',
        help='Include the separately registered guard campaign in the complete release scope; use after all guard proofs exist')
    parser.add_argument('--phase',choices=PHASES,action='append',help='Subset regression only; omit for all phases')
    parser.add_argument('--actuation-data',type=Path,default=ROOT/'experiments/scout_actuation/data')
    parser.add_argument('--reuse-data',type=Path,default=ROOT/'experiments/scout_execution_reuse/data')
    parser.add_argument('--guard-data',type=Path,default=ROOT/'experiments/scout_execution_guard/data')
    parser.add_argument('--actuation-registration',type=Path)
    parser.add_argument('--reuse-registration',type=Path)
    parser.add_argument('--guard-registration',type=Path)
    parser.add_argument('--artifact',type=Path,action='append',default=[],help='Bind a final figure/PDF or other publication file')
    parser.add_argument('--out',type=Path,required=True)
    return parser


def main():
    args=argument_parser().parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    ledger=ArtifactLedger();ledger.bind(__file__,label='release checker implementation')
    release_scope=(*RELEASE_STUDIES,'guard') if args.include_guard else RELEASE_STUDIES
    studies=list(release_scope) if args.study=='all' else [args.study]
    phases=list(PHASES) if args.phase is None else list(dict.fromkeys(args.phase))
    results,failures=[],[]
    for study in studies:
        for phase in phases:
            try:
                result=check_phase(study,getattr(args,study+'_data'),phase,ledger,
                                   getattr(args,study+'_registration'))
                results.append(result)
                print(json.dumps(dict(study=study,phase=phase,passed=True,episodes=result['episodes'])),flush=True)
            except Exception as exc:
                failure=dict(study=study,phase=phase,error=repr(exc),traceback=traceback.format_exc())
                failures.append(failure)
                print(json.dumps(dict(study=study,phase=phase,passed=False,error=repr(exc))),flush=True)
    for artifact in args.artifact:
        try:ledger.bind(artifact,label='optional publication artifact')
        except Exception as exc:failures.append(dict(artifact=str(artifact),error=repr(exc)))
    try:ledger.unchanged()
    except Exception as exc:failures.append(dict(stage='final artifact stability',error=repr(exc)))
    complete=studies==list(release_scope) and set(phases)==set(PHASES)
    output=dict(schema=1,checked_at_utc=datetime.now(timezone.utc).isoformat(),passed=not failures,
        complete_release_scope=complete,release_ready=complete and not failures,
        scope='Evidence integrity and report admission only; no solver or physics rerun; no PDF page-count assertion',
        registered_release_scope=list(release_scope),selected_studies=studies,selected_phases=phases,phases=results,failures=failures,
        artifacts=ledger.result())
    args.out.parent.mkdir(parents=True,exist_ok=True)
    original.save_new(args.out,output)
    print(json.dumps(dict(passed=output['passed'],release_ready=output['release_ready'],out=str(args.out))),flush=True)
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
