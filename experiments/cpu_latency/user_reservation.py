"""Reversible current-user thread affinity reservation, never hard isolation.

No task is stopped. Only same-euid, non-ancestor-session threads are eligible.
All changes are write-ahead journaled and restoration respects later changes.
The separate reservation.py helper remains entirely read-only.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time

from .reservation import cpu_list, directory_entries, read_text

HOUSEKEEPING = "0-17,24-41"
RESERVED = "18-23,42-47"


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class Journal:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.path.open('x',encoding='utf-8')
        directory=os.open(self.path.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try:os.fsync(directory)
        finally:os.close(directory)
        self.previous=None;self.index=0

    def append(self,event,**values):
        record=dict(event=event,event_index=self.index,previous_sha256=self.previous,
                    utc=datetime.now(timezone.utc).isoformat(),**values)
        record['sha256']=digest(record)
        self.stream.write(canonical(record)+'\n');self.stream.flush();os.fsync(self.stream.fileno())
        self.previous=record['sha256'];self.index+=1
        return record

    def close(self):self.stream.close()


def read_journal(path):
    records=[];previous=None
    with Path(path).open() as stream:
        for index,line in enumerate(stream):
            value=json.loads(line)
            claimed=value.get('sha256')
            if (value.get('event_index')!=index or value.get('previous_sha256')!=previous or
                    digest({k:v for k,v in value.items() if k!='sha256'})!=claimed):
                raise ValueError('Journal hash chain or event order changed')
            records.append(value);previous=claimed
    if not records or records[0]['event']!='header' or records[0].get('schema')!=1:
        raise ValueError('Missing supported journal header')
    return records


def native_get_affinity(tid):
    function=getattr(os,'sched_getaffinity',None)
    if function is None:raise OSError('Linux sched_getaffinity unavailable')
    return set(function(tid))


def native_set_affinity(tid,mask):
    function=getattr(os,'sched_setaffinity',None)
    if function is None:raise OSError('Linux sched_setaffinity unavailable')
    function(tid,set(mask))


def stat_identity(path):
    raw=read_text(path,65536)
    if not raw['known']:raise OSError(raw['error'])
    text=raw['value'];left=text.find('(');right=text.rfind(')')
    if left<1 or right<left:raise ValueError('Malformed /proc stat comm field')
    pid=int(text[:left].strip());fields=text[right+1:].split()
    if len(fields)<20:raise ValueError('Short /proc stat identity')
    return dict(stat_pid=pid,ppid=int(fields[1]),pgrp=int(fields[2]),session=int(fields[3]),
                starttime_ticks=int(fields[19]))


def effective_uid(path):
    raw=read_text(path,65536)
    if not raw['known']:raise OSError(raw['error'])
    rows=[line.split(':',1)[1].split() for line in raw['value'].splitlines() if line.startswith('Uid:')]
    if len(rows)!=1 or len(rows[0])!=4:raise ValueError('Missing or malformed effective UID')
    return int(rows[0][1])


def exclusions(proc_root,pid):
    ancestors=[];sessions=set();seen=set();errors=[]
    current=pid
    for _ in range(128):
        if current==0:break
        if current in seen:
            errors.append('Ancestor cycle');break
        seen.add(current)
        try:
            identity=stat_identity(Path(proc_root)/str(current)/'stat')
            if identity['stat_pid']!=current:raise ValueError('Ancestor PID changed')
            ancestors.append(current);sessions.add(identity['session'])
            current=identity['ppid']
        except (OSError,ValueError) as exc:
            errors.append(type(exc).__name__+': '+str(exc));break
    else:errors.append('Ancestor chain exceeds safety limit')
    return dict(ancestor_pids=ancestors,session_ids=sorted(s for s in sessions if s>0),
                complete=current==0 and not errors,errors=errors,
                scope='All threads in inspector/ancestor processes or any ancestor session are excluded')


def identity(proc_root,pid,tid,get_affinity=native_get_affinity):
    process=Path(proc_root)/str(pid)
    task=process/'task'/str(tid)
    ps=stat_identity(process/'stat');ts=stat_identity(task/'stat')
    if ps['stat_pid']!=pid or ts['stat_pid']!=tid:raise ValueError('PID/TID identity changed')
    uid=effective_uid(task/'status')
    comm=read_text(task/'comm',4096)
    if not comm['known']:raise OSError(comm['error'])
    mask=sorted(get_affinity(tid))
    if not mask or any(type(c) is not int or c<0 for c in mask):raise ValueError('Invalid current affinity')
    return dict(pid=pid,tid=tid,uid=uid,starttime_ticks=ts['starttime_ticks'],
        process_starttime_ticks=ps['starttime_ticks'],session=ps['session'],comm=comm['value'],affinity=mask)


def scan(proc_root,euid,excluded,get_affinity=native_get_affinity):
    processes,error=directory_entries(proc_root,r'\d+')
    rows=[];unknown=[];other_uid=0
    if error:unknown.append(dict(pid=None,tid=None,error=error))
    for process in processes:
        pid=int(process.name)
        tasks,error=directory_entries(process/'task',r'\d+')
        if error:
            unknown.append(dict(pid=pid,tid=None,error=error));continue
        for task in tasks:
            tid=int(task.name)
            try:
                # Never even request affinity for a known different-UID task.
                uid=effective_uid(task/'status')
                if uid!=euid:
                    other_uid+=1;continue
                row=identity(proc_root,pid,tid,get_affinity)
                if row['uid']!=euid:raise ValueError('Effective UID changed during census')
                row['excluded']=(pid in excluded['ancestor_pids'] or row['session'] in excluded['session_ids'])
                rows.append(row)
            except (OSError,ValueError) as exc:
                unknown.append(dict(pid=pid,tid=tid,error=type(exc).__name__+': '+str(exc)))
    return dict(threads=rows,unknown=unknown,other_uid_threads_not_modified=other_uid)


def _same_identity(row,reference):
    return all(row[k]==reference[k] for k in ('pid','tid','uid','starttime_ticks','process_starttime_ticks'))


def _plan(snapshot,housekeeping):
    result=[]
    for row in snapshot['threads']:
        target=sorted(set(row['affinity'])&set(housekeeping))
        action=('excluded_session' if row['excluded'] else 'unresolved_empty_intersection' if not target
                else 'already_housekeeping' if target==row['affinity'] else 'would_set')
        result.append(row|dict(action=action,target_affinity=target))
    return result


def plan(*,proc_root=Path('/proc'),euid=None,pid=None,get_affinity=native_get_affinity):
    euid=os.geteuid() if euid is None else euid
    pid=os.getpid() if pid is None else pid
    excluded=exclusions(proc_root,pid)
    snapshot=scan(proc_root,euid,excluded,get_affinity)
    return dict(schema=1,mode='dry_run_user_affinity_plan',owner_euid=euid,pid=pid,host=platform.node(),
        housekeeping_cpus=cpu_list(HOUSEKEEPING),reserved_cpus=cpu_list(RESERVED),exclusions=excluded,
        threads=_plan(snapshot,cpu_list(HOUSEKEEPING)),unknown=snapshot['unknown'],
        other_uid_threads_not_modified=snapshot['other_uid_threads_not_modified'],
        apply_allowed=euid!=0 and excluded['complete'] and not snapshot['unknown'],
        hard_isolation=False,exclusive_verified=False,
        limitations=['Does not stop tasks or reserve kernel/IRQ/system work.',
            'Only original affinity intersected with housekeeping; no mask is widened.',
            'Only journaled original threads can later be restored; successor threads are never widened automatically.'])


def apply(journal_path,*,proc_root=Path('/proc'),euid=None,pid=None,
          get_affinity=native_get_affinity,set_affinity=native_set_affinity,max_passes=3,dry_run=False):
    euid=os.geteuid() if euid is None else euid
    pid=os.getpid() if pid is None else pid
    if type(max_passes) is not int or not 1<=max_passes<=3:raise ValueError('At most three snapshots are permitted')
    initial=plan(proc_root=proc_root,euid=euid,pid=pid,get_affinity=get_affinity)
    if not dry_run and euid==0:raise PermissionError('Do not modify root/system-user thread affinity')
    if not dry_run and not initial['exclusions']['complete']:raise ValueError('Cannot safely establish ancestor-session exclusions')
    journal=Journal(journal_path)
    changes={};last_keys=None;stable=False;unresolved=[];last_snapshot=None;sequence=0
    try:
        journal.append('header',schema=1,kind='user_affinity_apply',owner_euid=euid,pid=pid,
            host=platform.node(),housekeeping_cpus=initial['housekeeping_cpus'],reserved_cpus=initial['reserved_cpus'],
            exclusions=initial['exclusions'],dry_run=bool(dry_run),max_passes=max_passes,
            helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            initial_threads=[{k:t[k] for k in ('pid','tid','starttime_ticks','process_starttime_ticks')}
                             for t in initial['threads']],hard_isolation=False,exclusive_verified=False)
        if dry_run:
            journal.append('plan',**{k:v for k,v in initial.items() if k!='schema'})
            return journal.append('apply_complete',reservation_applied=False,dry_run=True,census_stable=False,
                changed_threads=0,unresolved=initial['unknown'],hard_isolation=False,exclusive_verified=False)
        for pass_index in range(1,max_passes+1):
            snapshot=scan(proc_root,euid,initial['exclusions'],get_affinity)
            plans=_plan(snapshot,initial['housekeeping_cpus']);unresolved=list(snapshot['unknown'])
            keys={(r['pid'],r['tid'],r['starttime_ticks']) for r in plans}
            journal.append('snapshot',pass_index=pass_index,threads=plans,unknown=snapshot['unknown'],
                other_uid_threads_not_modified=snapshot['other_uid_threads_not_modified'])
            for row in plans:
                key=(row['pid'],row['tid'],row['starttime_ticks'])
                if row['excluded']:continue
                if key in changes:
                    applied=changes[key]
                    if row['affinity']!=applied['applied_mask']:
                        unresolved.append(dict(pid=row['pid'],tid=row['tid'],reason='affinity_changed_after_apply'))
                    continue
                if row['action']=='unresolved_empty_intersection':
                    unresolved.append(dict(pid=row['pid'],tid=row['tid'],reason='empty_original_intersection',
                                           original_affinity=row['affinity']));continue
                if row['action']!='would_set':continue
                sequence+=1
                intent=journal.append('intent',seq=sequence,pass_index=pass_index,
                    **{k:row[k] for k in ('pid','tid','uid','starttime_ticks','process_starttime_ticks','comm')},
                    original_affinity=row['affinity'],target_affinity=row['target_affinity'])
                # Journal is durable before the syscall. Recheck identity/mask
                # afterwards, so a task/admin change is not silently overwritten.
                attempted=False;succeeded=False
                try:
                    current=identity(proc_root,row['pid'],row['tid'],get_affinity)
                    if not _same_identity(current,row) or current['uid']!=euid:
                        raise ValueError('Identity/UID changed before apply')
                    if current['affinity']!=row['affinity']:raise ValueError('Affinity changed before apply')
                    attempted=True;set_affinity(row['tid'],set(row['target_affinity']));succeeded=True
                    after=identity(proc_root,row['pid'],row['tid'],get_affinity)
                    if not _same_identity(after,row):raise ValueError('Identity changed after apply')
                    applied_mask=after['affinity']
                    if applied_mask!=row['target_affinity']:raise ValueError('Applied mask differs from intended intersection')
                    result=journal.append('result',seq=sequence,status='applied',set_attempted=True,set_succeeded=True,
                        applied_mask=applied_mask,pid=row['pid'],tid=row['tid'])
                    changes[key]=intent|result
                except (OSError,ValueError) as exc:
                    observed=None
                    try:
                        again=identity(proc_root,row['pid'],row['tid'],get_affinity)
                        if _same_identity(again,row):observed=again['affinity']
                    except (OSError,ValueError):pass
                    result=journal.append('result',seq=sequence,status='apply_failed',set_attempted=attempted,set_succeeded=succeeded,
                        applied_mask=observed,pid=row['pid'],tid=row['tid'],error=type(exc).__name__+': '+str(exc))
                    # A changed/unknown result is not automatically recoverable.
                    unresolved.append(dict(pid=row['pid'],tid=row['tid'],reason='apply_failed',error=result['error']))
                    if succeeded and observed==row['target_affinity']:
                        changes[key]=intent|result
            last_snapshot=snapshot
            stable=last_keys is not None and keys==last_keys
            last_keys=keys
            if stable and not unresolved:break
        if not stable:unresolved.append(dict(reason='thread_census_not_stable_within_snapshot_limit'))
        return journal.append('apply_complete',reservation_applied=stable and not unresolved,
            dry_run=False,census_stable=stable,pass_count=pass_index,changed_threads=len(changes),
            unresolved=unresolved,other_uid_threads_not_modified=last_snapshot['other_uid_threads_not_modified'],
            restoration_scope='Journaled originals only; later threads may inherit housekeeping and are not widened automatically',
            hard_isolation=False,exclusive_verified=False)
    finally:journal.close()


def verify_applied(path,*,proc_root=Path('/proc'),euid=None,get_affinity=native_get_affinity):
    """Read-only verification of current recorded masks and remaining user tasks."""
    records=read_journal(path);header=records[0]
    euid=os.geteuid() if euid is None else euid
    errors=[]
    complete=records[-1]
    if header.get('kind')!='user_affinity_apply' or header['owner_euid']!=euid or header['host']!=platform.node():
        errors.append('Journal owner/host/kind differs')
    if complete['event']!='apply_complete' or not complete.get('reservation_applied') or header.get('dry_run'):
        errors.append('Journal does not record a completed applied reservation')
    # Deliberately retain the original experiment-session boundary. A new SSH
    # session is not silently exempted; apply/verify/experiment/restore should
    # stay under the same outer session, or require a separately reviewed scope.
    excluded=header['exclusions']
    snapshot=scan(proc_root,euid,excluded,get_affinity)
    errors.extend('Unreadable current thread: '+str(v) for v in snapshot['unknown'])
    outstanding=[v for v in _plan(snapshot,header['housekeeping_cpus'])
                 if not v['excluded'] and v['action']!='already_housekeeping']
    if outstanding:errors.append('Current-user eligible threads still have unresolved affinities')
    intents={v['seq']:v for v in records if v['event']=='intent'}
    results={v['seq']:v for v in records if v['event']=='result'}
    recorded=[]
    for seq,intent in intents.items():
        result=results.get(seq)
        status='not_applied'
        if result is None:status='unknown_pending_intent'
        elif result.get('set_succeeded'):
            try:
                value=identity(proc_root,intent['pid'],intent['tid'],get_affinity)
                status=('identity_conflict' if not _same_identity(value,intent) else
                        'affinity_conflict' if value['affinity']!=result['applied_mask'] else 'matches')
            except (OSError,ValueError):
                status=('gone' if not (Path(proc_root)/str(intent['pid'])/'task'/str(intent['tid'])).exists()
                        else 'unknown_current_identity')
        recorded.append(dict(seq=seq,pid=intent['pid'],tid=intent['tid'],status=status))
    if any(v['status'] not in ('matches','gone','not_applied') for v in recorded):
        errors.append('Recorded affinity changes no longer match the journal')
    return dict(verified=not errors,errors=errors,outstanding=outstanding,snapshot=snapshot,
        recorded_change_verification=recorded,effective_exclusions=excluded,
        journal_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        hard_isolation=False,exclusive_verified=False,
        scope='Current-user affinity placement only; excluded sessions and other UIDs/kernel work remain unconstrained')


def restore(journal_path,report_path,*,proc_root=Path('/proc'),euid=None,
            get_affinity=native_get_affinity,set_affinity=native_set_affinity,dry_run=False):
    records=read_journal(journal_path);header=records[0]
    euid=os.geteuid() if euid is None else euid
    if euid==0 or header.get('kind')!='user_affinity_apply' or header['owner_euid']!=euid or header['host']!=platform.node():
        raise PermissionError('Restore requires the original non-root effective UID and host')
    intents={};results={}
    for row in records:
        if row['event']=='intent':
            if row['seq'] in intents:raise ValueError('Duplicate change intent')
            intents[row['seq']]=row
        elif row['event']=='result':
            if row['seq'] in results:raise ValueError('Duplicate change result')
            results[row['seq']]=row
    journal=Journal(report_path);outcomes=[]
    try:
        journal.append('header',schema=1,kind='user_affinity_restore',owner_euid=euid,host=platform.node(),
            source_journal_sha256=hashlib.sha256(Path(journal_path).read_bytes()).hexdigest(),dry_run=bool(dry_run))
        for seq,intent in intents.items():
            result=results.get(seq)
            status='not_applied';error=None
            if result is None:
                status='unknown_pending_intent'
            elif result.get('set_succeeded') and result.get('applied_mask')==intent['target_affinity']:
                try:
                    current=identity(proc_root,intent['pid'],intent['tid'],get_affinity)
                    if not _same_identity(current,intent) or current['uid']!=euid:
                        status='identity_conflict'
                    elif current['affinity']!=result['applied_mask']:
                        status='affinity_conflict'
                    else:
                        journal.append('restore_intent',seq=seq,pid=intent['pid'],tid=intent['tid'],
                            starttime_ticks=intent['starttime_ticks'],applied_mask=result['applied_mask'],
                            original_affinity=intent['original_affinity'])
                        if dry_run:status='would_restore'
                        else:
                            again=identity(proc_root,intent['pid'],intent['tid'],get_affinity)
                            if not _same_identity(again,intent) or again['uid']!=euid:
                                status='identity_conflict'
                            elif again['affinity']!=result['applied_mask']:
                                status='affinity_conflict'
                            else:
                                set_affinity(intent['tid'],set(intent['original_affinity']))
                                after=identity(proc_root,intent['pid'],intent['tid'],get_affinity)
                                status=('restored' if _same_identity(after,intent) and after['affinity']==intent['original_affinity']
                                        else 'restore_verification_failed')
                except (OSError,ValueError) as exc:
                    status=('gone' if isinstance(exc,FileNotFoundError) or not
                        (Path(proc_root)/str(intent['pid'])/'task'/str(intent['tid'])).exists() else 'restore_failed')
                    error=type(exc).__name__+': '+str(exc)
            elif result.get('set_succeeded'):
                status='unknown_applied_mask'
            outcomes.append(journal.append('restore_result',seq=seq,pid=intent['pid'],tid=intent['tid'],
                                           status=status,error=error))
        initial={(v['pid'],v['tid'],v['starttime_ticks']) for v in header.get('initial_threads',[])}
        changed_processes={(v['pid'],v['process_starttime_ticks']) for v in intents.values()}
        current=scan(proc_root,euid,header['exclusions'],get_affinity)
        successors=[row for row in current['threads']
            if (row['pid'],row['process_starttime_ticks']) in changed_processes
            and (row['pid'],row['tid'],row['starttime_ticks']) not in initial]
        return journal.append('restore_complete',dry_run=bool(dry_run),
            recorded_changes_resolved=all(r['status'] in ('restored','gone','not_applied') for r in outcomes),
            outcomes=[{k:r[k] for k in ('seq','pid','tid','status','error')} for r in outcomes],
            unrecorded_successor_threads_not_restored=successors,unknown_current_threads=current['unknown'],
            restoration_scope='Only recorded original thread masks; no widening of newly created/inherited threads',
            complete_workload_restoration_claimed=False,hard_isolation=False,exclusive_verified=False)
    finally:journal.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('plan');p.add_argument('--out',type=Path)
    p=sub.add_parser('apply');p.add_argument('--journal',type=Path,required=True);p.add_argument('--dry-run',action='store_true')
    p=sub.add_parser('verify');p.add_argument('--journal',type=Path,required=True)
    p=sub.add_parser('restore');p.add_argument('--journal',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.command=='plan':
        result=plan()
        if args.out:
            args.out.parent.mkdir(parents=True,exist_ok=True)
            with args.out.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    elif args.command=='apply':result=apply(args.journal,dry_run=args.dry_run)
    elif args.command=='verify':result=verify_applied(args.journal)
    else:result=restore(args.journal,args.report,dry_run=args.dry_run)
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    if args.command=='apply' and not args.dry_run and not result['reservation_applied']:raise SystemExit(2)
    if args.command=='verify' and not result['verified']:raise SystemExit(2)
    if args.command=='restore' and not args.dry_run and not result['recorded_changes_resolved']:raise SystemExit(2)


if __name__=='__main__':main()
