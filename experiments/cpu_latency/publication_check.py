"""Bind the unchanged numerical publication seal to recorded CPU-profile evidence.

This is a report-only companion to shared_face.engineering.publication_check.
It reads completed evidence, never applies/restores affinity, solves, retimes,
selects a candidate or filters a negative performance outcome.
"""
import argparse
from collections import Counter
from pathlib import Path

from experiments.shared_face.engineering import publication_check as numerical
from . import run, user_reservation

NUMERICAL_COMMIT = 'd53bee5035021301b803a1d5f5ca2eb9d96aca8b'
PROFILE_FILES = ('applied_reservation.jsonl', 'pre_inventory.json', 'pre_verification.json',
                 'addendum.json', 'post_inventory.json', 'post_verification.json', 'completion.json')


def restoration_evidence(profile, restore_path):
    """Check the restoration record without pretending every successor was restored."""
    application = user_reservation.read_journal(Path(profile)/'applied_reservation.jsonl')
    restoration = user_reservation.read_journal(restore_path)
    before, header, complete = application[0], restoration[0], restoration[-1]
    if (header.get('kind') != 'user_affinity_restore' or header.get('dry_run') is not False or
            header.get('source_journal_sha256') != run.digest(Path(profile)/'applied_reservation.jsonl') or
            header.get('owner_euid') != before['owner_euid'] or header.get('host') != before['host'] or
            complete.get('event') != 'restore_complete' or complete.get('dry_run') is not False):
        raise ValueError('Restoration does not identify a completed operation for the sealed application')
    intents = [row for row in application if row['event'] == 'intent']
    expected = {row['seq']: row for row in intents}
    if len(expected) != len(intents):
        raise ValueError('Application journal repeats an original change sequence')
    rows = [row for row in restoration if row['event'] == 'restore_result']
    if len(rows) != len(expected) or {row['seq'] for row in rows} != set(expected):
        raise ValueError('Restoration result census differs from recorded original changes')
    if any((row['pid'],row['tid']) != (expected[row['seq']]['pid'],expected[row['seq']]['tid']) for row in rows):
        raise ValueError('Restoration thread identity differs from its original change sequence')
    outcomes = [{key: row[key] for key in ('seq','pid','tid','status','error')} for row in rows]
    resolved = all(row['status'] in ('restored','gone','not_applied') for row in rows)
    if (complete.get('outcomes') != outcomes or complete.get('recorded_changes_resolved') is not resolved or
            complete.get('complete_workload_restoration_claimed') is not False or
            complete.get('exclusive_verified') is not False or complete.get('hard_isolation') is not False):
        raise ValueError('Restoration summary does not preserve all observed outcomes and scope')
    return {'verified': True, 'journal_sha256': run.digest(restore_path),
            'application_journal_sha256': header['source_journal_sha256'],
            'recorded_change_count': len(rows), 'status_counts': dict(Counter(row['status'] for row in rows)),
            'recorded_changes_resolved': resolved,
            'unrecorded_successor_threads_not_restored': complete['unrecorded_successor_threads_not_restored'],
            'unknown_current_threads': complete['unknown_current_threads'],
            'complete_workload_restoration_claimed': False,
            'scope': 'Operational evidence: preserve conflicts, vanished tasks and successors; no restoration outcome is a numerical-performance exclusion gate'}


def seal(data, profile, numerical_precheck, restore, *, launcher=None, test_logs=(), postlayout=None):
    data, profile, numerical_precheck, restore = map(lambda x:Path(x).resolve(),
                                                    (data,profile,numerical_precheck,restore))
    before = run.read(numerical_precheck)
    if (before.get('phase') != 'prepublication' or before.get('verified') is not True or
            not before.get('checks') or not all(value is True for value in before['checks'].values()) or
            before.get('record_source_sha256') != run.digest(numerical.__file__)):
        raise ValueError('A verified current shared-face numerical prepublication seal is required')
    if before.get('numerical_commit') != NUMERICAL_COMMIT or before.get('numerical_sources') != 160:
        raise ValueError('The runtime-profile retest must retain the original numerical freeze')
    evidence = dict(before['evidence_files'])
    if not evidence or not all(Path(path).is_file() and run.digest(path)==expected for path,expected in evidence.items()):
        raise ValueError('Numerical prepublication evidence changed after sealing')
    if evidence.get(str(data/'registration.json')) != run.digest(data/'registration.json'):
        raise ValueError('Numerical seal describes a different formal data directory')
    profile_result = run.verify_profile(profile,data)
    profile_addendum = run.read(profile/'addendum.json')
    profile_complete = run.read(profile/'completion.json')
    if profile_complete['numerical_registration_sha256'] != evidence[str(data/'registration.json')]:
        raise ValueError('Runtime profile and numerical seal describe different registrations')
    restored = restoration_evidence(profile,restore)
    for path in (numerical_precheck, restore, Path(__file__), *[profile/name for name in PROFILE_FILES]):
        numerical.seal_entry(path,evidence)
    for relative in profile_addendum['addendum_sources']:
        numerical.seal_entry(run.ROOT/relative,evidence)
    launcher_record = None
    if launcher is not None:
        launcher=Path(launcher).resolve();numerical.seal_entry(launcher,evidence)
        launcher_record={'path':str(launcher),'sha256':run.digest(launcher),
                         'scope':'Archived outer apply/profile/formal/restore invocation; actual masks are checked from journal and inventories'}
    logs = {}
    for path in test_logs:
        path=Path(path).resolve()
        if str(path) in logs:
            raise ValueError('A runtime/report test log was supplied twice')
        logs[str(path)] = numerical.parse_test_log(path)
        numerical.seal_entry(path,evidence)
    layout = None
    if postlayout is not None:
        postlayout=Path(postlayout).resolve();layout=run.read(postlayout)
        if (layout.get('phase')!='postlayout' or layout.get('verified') is not True or
                not layout.get('checks') or not all(value is True for value in layout['checks'].values()) or
                layout.get('prepublication_sha256')!=run.digest(numerical_precheck) or
                layout.get('numerical_commit')!=NUMERICAL_COMMIT or
                layout.get('record_source_sha256')!=run.digest(numerical.__file__)):
            raise ValueError('Layout attestation does not identify the verified numerical precheck')
        numerical.seal_entry(postlayout,evidence)
        layout={'path':str(postlayout),'sha256':run.digest(postlayout),'publication':layout['publication'],
                'scope':'Attestation from the separately rerun original layout checker; this companion does not render or recheck the PDF'}
    return {'schema':1,'phase':'cpu_runtime_evidence','verified':True,
        'runtime_profile':run.PROFILE_LABEL,'exclusive_verified':False,'hard_isolation':False,
        'numerical_candidate_changes':False,'numerical_commit':NUMERICAL_COMMIT,
        'numerical_precheck_sha256':run.digest(numerical_precheck),
        'numerical_evidence':{'source_count':before['numerical_sources'],
            'same_input':before['same_input'],'confirmation_passed':before['confirmation_passed'],
            'report_regeneration':before['report_regeneration']},
        'historical_engineering_admission':{
            'scope':'Original shared-face implementation admission, retained solely as numerical implementation provenance; no new CPU-profile candidate was selected or admitted',
            'record':before['engineering_admission']},
        'profile_verification':profile_result,'restoration':restored,'outer_launcher':launcher_record,
        'additional_test_logs':logs,'layout_attestation':layout,
        'record_source_sha256':run.digest(__file__),'evidence_files':evidence,
        'interpretation':'Unchanged four-arm numerical experiment under a recorded user-affinity profile on a shared host. System tasks remain unconstrained. All performance outcomes and operational restoration exceptions remain visible; this seal establishes provenance, not a speedup or exclusive scheduling.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--profile',type=Path,required=True)
    parser.add_argument('--numerical-precheck',type=Path,required=True)
    parser.add_argument('--restore',type=Path,required=True)
    parser.add_argument('--launcher',type=Path)
    parser.add_argument('--test-log',type=Path,action='append',default=[])
    parser.add_argument('--postlayout',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    value=seal(args.data,args.profile,args.numerical_precheck,args.restore,
               launcher=args.launcher,test_logs=args.test_log,postlayout=args.postlayout)
    run.write(args.out,value)
    print('CPU runtime evidence verified; no performance or exclusivity claim inferred.')


if __name__=='__main__':main()
