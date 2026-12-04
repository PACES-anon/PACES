"""Seal independently replayed shared-face evidence without solving or retiming.

Prepublication consumes the completed make-check outputs, checks source and raw
integrity, and requires exact report regeneration. Performance/confirmation
failures remain outcomes, not reasons to omit data. Postlayout adds the reviewed
PDF and figure provenance without rerunning numerical experiments.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import gzip
import tarfile

from . import publication_metrics

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT/'experiments/shared_face'
KINDS = {'confirmation':256,'immediate':192,'measured':768}
EXPECTED_REPORT_ARTIFACTS = 72


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_commit(freeze, requested=None):
    """Require an explicit numerical revision, never the evolving HEAD."""
    saved=[freeze[key] for key in ('numerical_commit','commit') if freeze.get(key)]
    values=saved+([requested] if requested else [])
    if not values or len(set(values))!=1 or not re.fullmatch(r'[0-9a-f]{40}',values[0]):
        raise ValueError('Supply one consistent full numerical commit in freeze or --commit')
    return values[0]


def runtime_check(registered,manifest):
    """Validate captured per-worker library identities, not live remote files."""
    workers=registered['worker_runtimes']
    if set(workers['dependencies'])!={'current'} or set(workers['specification'])!={'current'}:
        return False
    dependency=workers['dependencies']['current'];runtime=dependency['runtime']
    if runtime.get('hpipm_target')!='AVX' or manifest['worker_runtimes']!=workers:
        return False
    if set(manifest['setup'])!={'fixed_refined','previous_paces','full','paces'}:
        return False
    affinities=[];pids=[]
    for setup in manifest['setup'].values():
        meta=setup['metadata'];attestation=meta['worker_runtime_attestation']
        expected_paths={name:[path] for name,path in runtime['library_paths'].items()}
        if (meta['worker_runtime_role']!='current' or
                meta['worker_dependency_sha256']!=dependency['sha256'] or
                attestation['target']!='AVX' or attestation['manifest_sha256']!=dependency['runtime_sha256'] or
                attestation['library_hashes']!=runtime['library_hashes'] or
                attestation['libraries']!=expected_paths or
                attestation['process_isolation'] is not True or
                any(value!='1' for value in meta['worker_threads'].values())):
            return False
        affinities.append(meta['worker_affinity']);pids.append(meta['worker_pid'])
    return len(set(pids))==4 and all(len(value)==1 and value==affinities[0] for value in affinities)


def engineering_admission(directory,evidence):
    """Bind the admitted development study without imposing it on formal outcomes."""
    from .probe import schedule
    directory=Path(directory).resolve()
    registration=read(directory/'registration.json');summary=read(directory/'summary.json')
    completion=read(directory/'completion.json')
    checks={}
    for field,name in (('registration_sha256','registration.json'),('raw_sha256','observations.jsonl.gz'),
                       ('full_raw_sha256','full_audit.jsonl.gz')):
        checks[field]=summary[field]==completion[field]==sha(directory/name)
    checks['registered_schedule']=registration['schedule']==schedule(48)
    observed=[];both_arms=True
    with gzip.open(directory/'observations.jsonl.gz','rt') as stream:
        for line in stream:
            row=json.loads(line)
            observed.append({key:row[key] for key in ('pass','fixture','arms')})
            both_arms &= set(row['outputs'])=={'baseline','shared_face'}
    checks['complete_raw_schedule']=len(observed)==288 and observed==registration['schedule']
    checks['both_timed_arms_retained']=bool(both_arms)
    with gzip.open(directory/'full_audit.jsonl.gz','rt') as stream:
        full=[json.loads(line)['fixture'] for line in stream]
    checks['complete_full_census']=len(full)==48 and set(full)==set(range(48))
    checks['complete_summary_census']=(len(summary['requests'])==576 and len(summary['full_audit'])==576 and
                                     len(summary['main_output_differences'])==288 and len(summary['repeat_identity'])==96)
    checks['numeric_admission_retained']=(summary['numerical_admission'] is True and
        bool(summary['numerical_checks']) and all(summary['numerical_checks'].values()))
    performance=summary['performance_admission']
    checks['registered_performance_admission_retained']=(performance['passed'] is True and
        bool(performance['checks']) and all(performance['checks'].values()) and summary['admitted'] is True)
    checks['runtime_and_sources_at_completion']=(completion['sources_unchanged'] is True and completion['runtime_unchanged'] is True)
    # Later report files are not part of this earlier snapshot. Compare exactly
    # the registered entries in the immutable source tar, never a mutable glob.
    archive=directory.parent/'source_freeze.tar.gz'
    registered_sources=registration['sources']|registration['engineering_sources']
    source_matches={}
    with tarfile.open(archive,'r:gz') as stream:
        members={}
        for member in stream.getmembers():
            if member.name in registered_sources:
                if member.name in members:raise ValueError('Duplicate engineering source archive entry')
                members[member.name]=member
        for name,expected in registered_sources.items():
            member=members.get(name)
            if member is None or not member.isfile():source_matches[name]=False;continue
            source_matches[name]=hashlib.sha256(stream.extractfile(member).read()).hexdigest()==expected
    checks['engineering_snapshot_matches_all_registered_sources']=all(source_matches.values())
    for name in ('registration.json','summary.json','completion.json','observations.jsonl.gz','full_audit.jsonl.gz','full_metadata.json'):
        seal_entry(directory/name,evidence)
    seal_entry(archive,evidence)
    return {'verified':all(checks.values()),'checks':checks,'numerical_checks':summary['numerical_checks'],
        'performance_admission':performance,'admitted':summary['admitted'],
        'registered_source_count':len(registered_sources),'source_matches':source_matches,
        'summary_sha256':sha(directory/'summary.json'),'source_archive_sha256':sha(archive),
        'scope':'Predeclared development admission only. No engineering effect size or CI gate is applied to the formal study.'}


def parse_test_log(path):
    """Count reported invocations, not invented distinct test identities."""
    text=Path(path).read_text()
    if re.search(r'^(?:FAILED(?:\s|\()|ERROR(?:\s|:|\()|FAIL:|Traceback \(most recent call last\):)',text,re.M):
        raise ValueError('A reported test invocation did not pass in '+str(path))
    matches=list(re.finditer(r'^Ran (\d+) tests? in [^\n]+$',text,re.M))
    if not matches:
        raise ValueError('No unittest completion in '+str(path))
    invocations=[]
    for i,match in enumerate(matches):
        tail=text[match.end():matches[i+1].start() if i+1<len(matches) else len(text)]
        status=re.search(r'^(OK(?: \([^\n]*\))?|FAILED(?: \([^\n]*\))?|ERROR(?: \([^\n]*\))?)\s*$',tail,re.M)
        if status is None or not status.group(1).startswith('OK'):
            raise ValueError('A reported test invocation did not pass in '+str(path))
        skipped=re.search(r'skipped=(\d+)',status.group(1))
        expected_failures=re.search(r'expected failures=(\d+)',status.group(1))
        count=int(match.group(1));skip=int(skipped.group(1)) if skipped else 0
        expected=int(expected_failures.group(1)) if expected_failures else 0
        if skip+expected>count:
            raise ValueError('Inconsistent unittest completion counts')
        invocations.append({'reported_ran':count,'skipped':skip,'expected_failures':expected,
                            'passed':count-skip-expected,'status':status.group(1)})
    return {'sha256':sha(path),'invocations':invocations,
            'reported_ran':sum(v['reported_ran'] for v in invocations),
            'skipped':sum(v['skipped'] for v in invocations),
            'expected_failures':sum(v['expected_failures'] for v in invocations),
            'passed':sum(v['passed'] for v in invocations),
            'count_scope':'Reported invocations; repeated tests across logs are not distinct tests'}


def report_artifacts(directory):
    directory=Path(directory)
    return {p.name:p for p in directory.iterdir() if p.is_file() and p.suffix in ('.csv','.tex')}


def seal_entry(path, evidence):
    path=Path(path).resolve()
    evidence[str(path)]=sha(path)


def compare_reports(data, reproduction, evidence):
    matched={}
    for kind in KINDS:
        original=report_artifacts(Path(data)/kind/'report')
        fresh=report_artifacts(Path(reproduction)/kind/'report')
        if not original or original.keys()!=fresh.keys():
            raise ValueError('CSV/TeX artifact census differs for '+kind)
        for name,path in original.items():
            if path.read_bytes()!=fresh[name].read_bytes():
                raise ValueError('Report bytes differ: '+kind+'/'+name)
            matched[kind+'/report/'+name]=sha(path)
            seal_entry(path,evidence);seal_entry(fresh[name],evidence)
    original=Path(data)/'publication_metrics.json';fresh=Path(reproduction)/'publication_metrics.json'
    if original.read_bytes()!=fresh.read_bytes():
        raise ValueError('Publication metrics JSON bytes differ')
    seal_entry(original,evidence);seal_entry(fresh,evidence)
    return {'csv_tex_byte_matches':len(matched),'sha256':matched,'publication_metrics_byte_match':True,
            'publication_metrics_sha256':sha(original)}


def prepublication(data, reproduction, freeze_path, test_logs, formal_exit_file, *, commit=None, engineering=None):
    data,reproduction,freeze_path=Path(data).resolve(),Path(reproduction).resolve(),Path(freeze_path).resolve()
    r=read(data/'registration.json');m=read(data/'publication_metrics.json');freeze=read(freeze_path)
    evidence={};checks={}
    commit=resolve_commit(freeze,commit)
    if not r['sources']:
        raise ValueError('Empty numerical source population')
    if freeze['sources']!=r['sources']:
        raise ValueError('Registration differs from frozen source map')
    tree=subprocess.check_output(['git','rev-parse','--verify',commit+'^{commit}'],cwd=ROOT,text=True).strip()
    source_failures=[]
    for path,expected in r['sources'].items():
        rel=Path(path)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Invalid registered relative source path')
        committed=subprocess.check_output(['git','show',tree+':'+path],cwd=ROOT)
        if sha(ROOT/path)!=expected or hashlib.sha256(committed).hexdigest()!=expected:
            source_failures.append(path)
        seal_entry(ROOT/path,evidence)
    checks['all_registered_sources_match_commit_and_worktree']=not source_failures
    previous_path=ROOT/'experiments/dispatch_latency/data/registration.json'
    old=read(previous_path)['sources']
    checks['all_preceding_sources_unchanged']=len(old)==149 and all(r['sources'].get(p)==h for p,h in old.items())
    seal_entry(previous_path,evidence);seal_entry(freeze_path,evidence);seal_entry(data/'registration.json',evidence)
    # The pure extractor validates all raw shard hashes, report-source hashes,
    # runtime provenance and saved estimates. It runs no solver/statistical fit.
    fresh=publication_metrics.extract(data)
    checks['published_metrics_equal_verified_extraction']=fresh==m
    seal_entry(Path(publication_metrics.__file__),evidence)
    seal_entry(Path(publication_metrics.preceding.__file__),evidence)
    seal_entry(publication_metrics.PREVIOUS_CONFIG_PATH,evidence)
    seal_entry(Path(publication_metrics.work_accounting.__file__),evidence)
    for rel in ('experiments/shared_face/report.py','experiments/first_tick/report.py','experiments/fixed_nmpc/report.py'):
        seal_entry(ROOT/rel,evidence)
    replay_path=reproduction/'replay/verification.json';replay=read(replay_path)
    checks['independent_physical_replay_verified']=replay.get('verified') is True and replay.get('episodes')==1216
    checks['physical_replay_registration_matches']=replay['registration_sha256']==sha(data/'registration.json')
    checks['physical_replay_campaign_census']=set(replay['campaigns'])==set(KINDS)
    for kind,count in KINDS.items():
        manifest=read(data/kind/'manifest.json');original=read(data/kind/'audit/verification.json')
        repeated=read(reproduction/'replay'/kind/'verification.json')
        stable_fields=('verified','episodes','requests','manifest_sha256')
        errors=[item.get('maximum_state_error') for item in (original,repeated)]
        checks[kind+'_replay_and_population']=(repeated==replay['campaigns'][kind] and
            all(original.get(key)==repeated.get(key) for key in stable_fields) and
            all(isinstance(error,(int,float)) and math.isfinite(error) and 0<=error<=2e-10 for error in errors) and
            repeated.get('verified') is True and repeated.get('episodes')==count and
            repeated.get('manifest_sha256')==sha(data/kind/'manifest.json') and manifest['episodes']==count)
        checks[kind+'_same_avx_runtime_attested']=runtime_check(r,manifest)
        for name in ('manifest.json','audit/verification.json','report/all.json'):
            seal_entry(data/kind/name,evidence)
        seal_entry(reproduction/'replay'/kind/'verification.json',evidence)
        for shard in manifest['archives']:
            seal_entry(data/kind/shard['file'],evidence)
    checks['physical_submitted_census_preserved']=replay['requests']==sum(v['requests'] for v in replay['campaigns'].values())==m['physical_submitted_requests']
    seal_entry(replay_path,evidence)
    audit=read(data/'same_input/summary.json');correct=m['same_input']['correctness']
    checks['all_864_pairs_complete']=(audit['pairs']==audit['expected_pairs']==correct['pairs']==864 and audit['timed_requests']==2592)
    checks['new_full_paces_and_source_bitwise']=(audit['bitwise_matches']==audit['matches']==audit['source_replay_bitwise_matches']==audit['source_replay_matches']==864)
    checks['declared_same_input_gates_passed']=(audit['verified'] is True and bool(audit['verification_gates']) and all(audit['verification_gates'].values()))
    checks['same_runtime_horizon_and_kkt_preserved']=all(row['horizon_changes']==row['kkt_convergence_regressions']==0 for row in audit['backend_change_by_pass'])
    checks['previous_new_complete_bitwise']=(audit['strict_implementation_identity_verified'] is True and
        audit['old_backend_regression_matches']==audit['old_backend_regression_bitwise_matches']==864 and
        audit['comparison_policy']['old_new_bitwise_required'] is True)
    for name in ('manifest.json','summary.json','registration.json','pairs.jsonl.gz'):
        seal_entry(data/'same_input'/name,evidence)
    comparison=compare_reports(data,reproduction,evidence)
    checks['complete_report_artifact_census']=comparison['csv_tex_byte_matches']==EXPECTED_REPORT_ARTIFACTS
    admission=engineering_admission(engineering or STUDY/'engineering/soar_results',evidence)
    checks['registered_engineering_admission_intact']=admission['verified']
    log_records={}
    if not test_logs:
        raise ValueError('Supply completed reproduction test log(s)')
    for path in test_logs:
        path=Path(path).resolve()
        if str(path) in log_records:
            raise ValueError('A test log was supplied twice')
        log_records[str(path)]=parse_test_log(path);seal_entry(path,evidence)
    formal_exit_file=Path(formal_exit_file).resolve()
    exit_code=int(formal_exit_file.read_text().strip())
    checks['complete_formal_exit_zero']=exit_code==0
    seal_entry(formal_exit_file,evidence)
    for path in (data/'frozen_config.json',data/'confirmation/confirmation.json'):
        seal_entry(path,evidence)
    checks['confirmation_result_preserved']=replay['confirmation_passed']==m['confirmation']['confirmation_passed']
    checks['no_outcome_reselection']=(r['selection_performed'] is False and replay['selection_performed'] is False and
        m['confirmation']['selection_performed'] is False and m['confirmation']['selection_changed'] is False)
    return {'schema':1,'phase':'prepublication','verified':all(checks.values()),'checks':checks,
        'status':'Evidence checks passed; performance outcomes remain as observed' if all(checks.values()) else 'Evidence checks failed; inspect flags',
        'numerical_commit':tree,'numerical_sources':len(r['sources']),'prior_numerical_sources_unchanged':len(old),
        'engineering_admission':admission,
        'source_failures':source_failures,'physical_replay':replay,'same_input':correct,
        'same_input_verification_gates':audit['verification_gates'],
        'strict_implementation_identity_verified':audit['strict_implementation_identity_verified'],
        'confirmation_passed':m['confirmation']['confirmation_passed'],
        'report_regeneration':comparison,'tests':{'logs':log_records,
            'reported_ran':sum(v['reported_ran'] for v in log_records.values()),
            'skipped':sum(v['skipped'] for v in log_records.values()),
            'expected_failures':sum(v['expected_failures'] for v in log_records.values()),
            'passed_invocations':sum(v['passed'] for v in log_records.values()),
            'distinct_test_count':None,'scope':'Counts are dynamically parsed test invocations; no deduplication or hardcoded pass total'},
        'formal_exit_code':exit_code,'timing_scope':m['timing_scope'],
        'source_freeze_sha256':sha(freeze_path),'record_source_sha256':sha(__file__),
        'evidence_files':evidence,'publication_layout':'pending; optional postlayout phase'}


def pdf_pages(path):
    executable=shutil.which('pdfinfo')
    if executable:
        text=subprocess.check_output([executable,str(path)],text=True)
        match=re.search(r'^Pages:\s+(\d+)\s*$',text,re.M)
        if match:return int(match.group(1))
    from pypdf import PdfReader
    return len(PdfReader(path).pages)


def postlayout(precheck_path,layout_path,manuscript,figure_provenance):
    precheck_path,layout_path,manuscript,figure_provenance=map(Path,(precheck_path,layout_path,manuscript,figure_provenance))
    before,layout=read(precheck_path),read(layout_path)
    name=figure_provenance.name
    if not name.endswith('.provenance.json'):
        raise ValueError('Supply the main figure .provenance.json')
    prefix=name.removesuffix('.provenance.json')
    provenance_paths=[figure_provenance.with_name(prefix+suffix+'.provenance.json')
                      for suffix in ('','_paper','_same_input')]
    figures={path.name:read(path) for path in provenance_paths}
    reviewed_hashes={path.name:sha(path) for path in provenance_paths}
    figure_checks={}
    for path in provenance_paths:
        figure=figures[path.name];inputs=figure.get('input_files',{})
        figure_checks[path.name+'_uses_sealed_evidence']=bool(inputs) and all(
            before['evidence_files'].get(str(Path(item['path']).resolve()))==item['sha256']
            for item in inputs.values())
        figure_checks[path.name+'_generator_matches']=figure.get('figure_source_sha256')==sha(STUDY/'engineering/figure.py')
        artifacts=figure.get('artifacts',{})
        figure_checks[path.name+'_artifact_hashes_match']=bool(artifacts) and all(
            Path(name).name==name and (path.parent/name).is_file() and sha(path.parent/name)==expected
            for name,expected in artifacts.items())
        figure_checks[path.name+'_styles_match']=all(
            not Path(name).is_absolute() and '..' not in Path(name).parts and
            (ROOT/name).is_file() and sha(ROOT/name)==expected
            for name,expected in figure.get('style_sources',{}).items())
    actual_pages=pdf_pages(manuscript)
    checks={'prepublication_verified':before.get('verified') is True and before.get('phase')=='prepublication',
        'sealed_evidence_unchanged':all(Path(path).is_file() and sha(path)==expected for path,expected in before['evidence_files'].items()),
        'checker_unchanged':before['record_source_sha256']==sha(__file__),
        'reviewed_manuscript_hash_matches':layout['manuscript_sha256']==sha(manuscript),
        'reviewed_figure_provenance_hash_matches':layout['figure_provenance_sha256']==sha(figure_provenance),
        'all_reviewed_figure_provenance_hashes_match':layout.get('figure_provenance_hashes')==reviewed_hashes,
        'actual_pdf_page_count_matches':layout['pages']==actual_pages,
        'eight_page_limit_met':actual_pages==8,
        'visual_review_recorded':bool(layout.get('manual_visual_review')),**figure_checks}
    return {'schema':1,'phase':'postlayout','verified':all(checks.values()),'checks':checks,
        'prepublication_sha256':sha(precheck_path),'numerical_commit':before['numerical_commit'],
        'confirmation_passed':before['confirmation_passed'],
        'publication':{'manuscript_sha256':sha(manuscript),'figure_provenance_sha256':sha(figure_provenance),
            'figure_provenance_hashes':reviewed_hashes,
            'layout_record_sha256':sha(layout_path),'pages':actual_pages,'manual_visual_review':layout.get('manual_visual_review')},
        'record_source_sha256':sha(__file__),'scope':'Layout completes publication review; it does not change numerical or performance conclusions'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepublication','postlayout'))
    parser.add_argument('--data',type=Path,default=STUDY/'data')
    parser.add_argument('--reproduction',type=Path)
    parser.add_argument('--freeze',type=Path)
    parser.add_argument('--commit',help='Exact numerical commit; must agree with any freeze commit field')
    parser.add_argument('--engineering',type=Path,default=STUDY/'engineering/soar_results')
    parser.add_argument('--test-log',type=Path,action='append')
    parser.add_argument('--formal-exit-file',type=Path)
    parser.add_argument('--precheck',type=Path)
    parser.add_argument('--layout',type=Path)
    parser.add_argument('--manuscript',type=Path,default=ROOT/'docs/manuscript.pdf')
    parser.add_argument('--figure-provenance',type=Path,default=ROOT/'presentation/supplementary/shared_face.provenance.json')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.phase=='prepublication':
        reproduction=args.reproduction or args.data/'reproduction'
        freeze=args.freeze or STUDY/'engineering/source_freeze.json'
        if not freeze.exists() and args.freeze is None:
            freeze=ROOT/'build/shared_face/source_freeze.json'
        result=prepublication(args.data,reproduction,freeze,args.test_log or [reproduction/'reproduction.log'],
                              args.formal_exit_file or reproduction/'formal_exit_code',commit=args.commit,engineering=args.engineering)
    else:
        if args.precheck is None or args.layout is None:
            parser.error('postlayout requires --precheck and --layout')
        result=postlayout(args.precheck,args.layout,args.manuscript,args.figure_provenance)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('phase','verified','checks')},indent=2))
    if not result['verified']:raise SystemExit(1)


if __name__=='__main__':main()
