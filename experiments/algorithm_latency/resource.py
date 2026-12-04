"""Apply no resource changes: verify the same reservation around a new campaign."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path

from experiments.cpu_latency import run as profile
from . import run,selection

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PROFILE_FILES=('experiments/cpu_latency/run.py','experiments/cpu_latency/reservation.py',
               'experiments/cpu_latency/user_reservation.py','experiments/algorithm_latency/resource.py')


def now():return datetime.now(timezone.utc).isoformat()
def profile_sources():return {name:run.digest(ROOT/name) for name in PROFILE_FILES}


def registration_matches(path,expected):
    if not Path(path).is_file():return False
    try:value=profile.read(path)
    except (ValueError,OSError):return False
    return all(value.get(key)==expected[key] for key in ('factory','config','sources','inputs_sha256','engineering_selection'))


def measure(hop,generated,out,journal,selected,profile_out=None):
    out=Path(out);profile_out=Path(str(out)+'_runtime_profile') if profile_out is None else Path(profile_out)
    out,generated,profile_out=profile.fresh_paths(out,generated,profile_out)
    admitted=selection.verify(selected,reconstruct_raw=False)
    expected={'factory':run.FACTORY,'config':admitted['selected_config'],'sources':run.sources(),
              'inputs_sha256':run.digest(run.INPUTS),'engineering_selection':admitted}
    extra=profile_sources();journal=Path(journal).resolve()
    if not journal.is_file():raise FileNotFoundError(journal)
    profile_out.mkdir(parents=True)
    archived=profile_out/'applied_reservation.jsonl'
    with archived.open('xb') as stream:stream.write(journal.read_bytes())
    try:
        pre=profile.snapshot();profile.write(profile_out/'pre_inventory.json',pre)
        verified=profile.verify_applied_journal(archived);profile.write(profile_out/'pre_verification.json',verified)
        profile.validate_live_profile(pre,verified)
    except BaseException as exc:
        profile.write(profile_out/'completion.json',{'schema':1,'status':'preflight_rejected',
            'pipeline_started':False,'error':type(exc).__name__+': '+str(exc)})
        raise
    addendum={'schema':1,'created_utc':now(),'runtime_profile':profile.PROFILE_LABEL,
        'exclusive_verified':False,'hard_isolation':False,
        'algorithm_study':True,'resource_change_relative_to_baseline':False,
        'numerical_registration_expected':expected,'runtime_profile_sources':extra,
        'journal_sha256':run.digest(archived),
        'pre_inventory_sha256':run.digest(profile_out/'pre_inventory.json'),
        'pre_verification_sha256':run.digest(profile_out/'pre_verification.json'),
        'paths':{'data':str(out),'generated':str(generated),'original_journal':str(journal)},
        'scope':'Selected algorithm and frozen shared-face/fixed comparators share the recorded user-affinity profile. No new environment gain is attributed to the algorithm. External outer launcher owns apply and restore in the same session.'}
    profile.write(profile_out/'addendum.json',addendum)
    error=None;post_error=None;result=None
    try:
        from .pipeline import reproduce
        result=reproduce(hop,generated,out,selection_path=selected)
    except BaseException as exc:error=exc
    try:
        post=profile.snapshot();profile.write(profile_out/'post_inventory.json',post)
        after=profile.verify_applied_journal(archived);profile.write(profile_out/'post_verification.json',after)
        profile.validate_live_profile(post,after)
    except BaseException as exc:post_error=exc
    stable=(profile.sources_unchanged(extra) and profile.sources_unchanged(expected['sources']) and
            journal.is_file() and run.digest(journal)==run.digest(archived))
    numerical=registration_matches(out/'registration.json',expected)
    valid=post_error is None and stable and numerical
    status='completed' if error is None and valid else 'pipeline_failed' if error is not None else 'profile_invalidated'
    artifacts={name:run.digest(profile_out/name) for name in ('post_inventory.json','post_verification.json')
               if (profile_out/name).is_file()}
    profile.write(profile_out/'completion.json',{'schema':1,'finished_utc':now(),'status':status,
        'pipeline_started':True,'pipeline_completed':error is None,'runtime_profile_checks_passed':valid,
        'sources_and_journal_unchanged':stable,'numerical_registration_matches':numerical,
        'error':None if error is None else type(error).__name__+': '+str(error),
        'postflight_error':None if post_error is None else type(post_error).__name__+': '+str(post_error),
        'addendum_sha256':run.digest(profile_out/'addendum.json'),'artifacts':artifacts,
        'numerical_registration_sha256':run.digest(out/'registration.json') if (out/'registration.json').is_file() else None,
        'exclusive_verified':False,'hard_isolation':False})
    if error is not None:raise error
    if not valid:raise RuntimeError('Resource profile invalidated; all completed numerical evidence retained')
    return result


def verify_profile(directory,data=None,selected=None):
    directory=Path(directory);addendum=profile.read(directory/'addendum.json');done=profile.read(directory/'completion.json')
    required=('pipeline_started','pipeline_completed','runtime_profile_checks_passed',
              'sources_and_journal_unchanged','numerical_registration_matches')
    if done.get('status')!='completed' or not all(done.get(k) is True for k in required):
        raise ValueError('Algorithm campaign lacks complete valid resource-profile evidence')
    if run.digest(directory/'addendum.json')!=done['addendum_sha256']:
        raise ValueError('Resource addendum changed')
    expected=addendum['numerical_registration_expected']
    if (expected['factory']!=run.FACTORY or expected['sources']!=run.sources() or
            expected['inputs_sha256']!=run.digest(run.INPUTS) or
            addendum['runtime_profile_sources']!=profile_sources()):
        raise ValueError('Registered numerical/runtime-profile implementation changed')
    selection.recheck(expected['engineering_selection'],selected)
    if expected['config']!=expected['engineering_selection']['selected_config']:
        raise ValueError('Resource profile uses another selected algorithm')
    if run.digest(directory/'applied_reservation.jsonl')!=addendum['journal_sha256']:
        raise ValueError('Sealed application journal changed')
    for phase in ('pre','post'):
        for kind in ('inventory','verification'):
            name=f'{phase}_{kind}.json'
            digest=addendum[f'{name[:-5]}_sha256'] if phase=='pre' else done['artifacts'][name]
            if run.digest(directory/name)!=digest:raise ValueError('Resource artifact changed: '+name)
        inventory=profile.read(directory/f'{phase}_inventory.json')
        verification=profile.read(directory/f'{phase}_verification.json')
        profile.validate_live_profile(inventory,verification)
        if (verification['journal_sha256']!=addendum['journal_sha256'] or
                inventory['helper_sha256']!=addendum['runtime_profile_sources']['experiments/cpu_latency/reservation.py'] or
                verification['verification_helper_sha256']!=addendum['runtime_profile_sources']['experiments/cpu_latency/user_reservation.py']):
            raise ValueError('Inventory/journal source binding changed')
    data=Path(addendum['paths']['data']) if data is None else Path(data)
    if not registration_matches(data/'registration.json',expected) or run.digest(data/'registration.json')!=done['numerical_registration_sha256']:
        raise ValueError('Resource profile belongs to another numerical registration')
    return {'verified':True,'runtime_profile':profile.PROFILE_LABEL,'exclusive_verified':False,
            'hard_isolation':False,'resource_change_relative_to_baseline':False,
            'addendum_sha256':run.digest(directory/'addendum.json'),'completion_sha256':run.digest(directory/'completion.json')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('measure','verify-profile'))
    parser.add_argument('--hop',type=Path);parser.add_argument('--generated',type=Path)
    parser.add_argument('--out',type=Path);parser.add_argument('--data',type=Path)
    parser.add_argument('--profile-out',type=Path);parser.add_argument('--reservation-journal',type=Path)
    parser.add_argument('--selection',required=True,type=Path)
    args=parser.parse_args();os.environ[selection.ENVIRONMENT]=str(args.selection.resolve())
    if args.action=='measure':
        if any(getattr(args,key) is None for key in ('hop','generated','out','reservation_journal')):
            parser.error('measure requires --hop --generated --out --reservation-journal')
        measure(args.hop,args.generated,args.out,args.reservation_journal,args.selection,args.profile_out)
    else:
        if args.profile_out is None:parser.error('verify-profile requires --profile-out')
        value=verify_profile(args.profile_out,args.data,args.selection)
        if args.out is None:print(profile.json.dumps(value,indent=2))
        else:profile.write(args.out,value)


if __name__=='__main__':main()
