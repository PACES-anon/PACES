"""Summarize a completed rental reproduction, without importing native solver binaries."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.certificate_closed_loop.audit import compare
from experiments.runtime_allocation.diagnostics.latency_bootstrap import ARMS, GROUPS, ROOT, start_draws


def read(path):
    return json.loads(path.read_text())


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_files(root, expected):
    for name, sha in expected.items():
        require(digest(root / name) == sha, f'Changed evidence: {root.name}/{name}')


def validate(rental):
    data = rental / 'data'
    register = read(data / 'registration.json')
    completion = read(data / 'completion.json')
    publication = read(rental / 'report/publication.json')
    launch = read(rental / 'launch_status.json')
    require(register['study'] == 'gc_lifetime_confirmation' and not register['smoke']
            and len(register['sources']) == 721 and set(register['modes']) == set(ARMS),
            'Expected frozen four-arm formal campaign')
    require(launch['exit_code'] == 0 and publication['ready'] and completion['run_completed']
            and completion['sources_unchanged'] and completion['runtime_unchanged'] and completion['error'] is None,
            'Incomplete native run')
    registration_sha = digest(data / 'registration.json')
    require(registration_sha == completion['registration_sha256'] == publication['registration_sha256'],
            'Mismatched registration')
    check_files(ROOT, register['sources'])
    check_files(data, completion['files'])
    check_files(rental, launch['evidence_sha256'])
    check_files(rental / 'report', publication['files'])
    plot = read(rental / 'report/plot_data.json')
    legacy = read(data / 'validation.json')
    require(legacy['registration_sha256'] == registration_sha
            and digest(data / 'validation.json') == publication['legacy_physical_validation_sha256']
            and plot['physical_verification']['independently_reconstructed'],
            'Incomplete native physical verification')
    supplemental_sha = publication['supplemental_validation_sha256']
    if supplemental_sha is None:
        require(plot['physical_verification']['route'] == 'legacy'
                and legacy['verified'] and legacy['complete_physical_validation'], 'Invalid physical replay')
        supplemental_verified = None
    else:
        extra = read(rental / 'supplemental/summary.json')
        require(digest(rental / 'supplemental/summary.json') == supplemental_sha
                and extra['original_registration_sha256'] == registration_sha and extra['verified']
                and extra['complete_physical_validation'] and extra['legacy_validation_verified'] == legacy['verified'],
                'Incomplete supplemental verification')
        check_files(rental / 'supplemental', extra['raw_files'])
        supplemental_verified = True
    return register, plot, dict(legacy=legacy['verified'], supplemental=supplemental_verified)


def event_evidence(episode, plan):
    return dict(
        phase=episode['phase'], budget_ms=episode['budget_ms'], mode=episode['mode'],
        case_id=episode['case_id'], cycle=plan['cycle'], wall_ms=plan['wall_ns'] / 1e6,
        thread_cpu_ms=plan['thread_cpu_ns'] / 1e6,
        gc_collections=plan['gc_collections'],
        gc_ms_by_generation=[ns / 1e6 for ns in plan['gc_generation_ns']],
        generation2_ms=plan['gc_generation_ns'][2] / 1e6,
        policy_component_ns=plan.get('policy_component_ns'), certificate_ns=plan.get('certificate_ns'),
        refinement_component_ns=plan.get('component_ns'),
        voluntary_context_switches=plan.get('voluntary_context_switches'),
        involuntary_context_switches=plan.get('involuntary_context_switches'),
    )


def collect_requests(rental, register):
    measured = rental / 'data/measured'
    manifest = read(measured / 'manifest.json')
    require(manifest['registration_sha256'] == digest(rental / 'data/registration.json')
            and manifest['run_completed'] and not manifest['error'] and not manifest['close_errors']
            and manifest['episodes'] == manifest['expected_episodes'] == 768, 'Incomplete measured census')
    schedule = register['schedules']['measured']
    samples, starts = {}, {}
    spikes = []
    slowest = {}
    for item in manifest['archives']:
        archive = measured / item['file']
        require(digest(archive) == item['sha256'], 'Changed measured shard')
        with gzip.open(archive, 'rt') as raw:
            count = 0
            for line in raw:
                ep = json.loads(line)
                task = schedule[len(samples)]
                require(all(ep[k] == v for k, v in task.items()), 'Changed schedule')
                start = ep['start_id']
                quadrant = ''.join('+' if v > 0 else '-' for v in ep['x0'][:2])
                meta = {'start_id': start, 'cohort':ep['cohort'], 'quadrant':quadrant}
                require(starts.setdefault(start, meta) == meta, 'Start stratum changed')
                key = (ep['phase'], ep['budget_ms'], ep['mode'], start, ep['condition'])
                require(key not in samples, 'Duplicate flight')
                calls = []
                for p in ep['plans']:
                    if p['delivery_status'] == 'busy':
                        continue
                    require(type(p.get('wall_ns')) is int and p['wall_ns'] >= 0,
                            'Attempted request has no valid latency')
                    generations = p['gc_collections']
                    durations = p['gc_generation_ns']
                    require(len(generations) == len(durations) == 3 and sum(durations) == p['gc_collection_ns'],
                            'Incomplete per-generation GC clocks')
                    calls.append((p['cycle'], p['wall_ns'] / 1e6, sum(generations), generations[2],
                                  durations[2] / 1e6, sum(durations) / 1e6))
                    group = key[:3]
                    if group not in slowest or p['wall_ns'] > slowest[group][0]:
                        slowest[group] = (p['wall_ns'], event_evidence(ep, p))
                    if generations[2]:
                        spikes.append(event_evidence(ep, p))
                require(len({c[0] for c in calls}) == len(calls), 'Duplicate release')
                first = [i['tick'] for i in ep['installed'] if i['cycle'] == 0]
                require(len(first) <= 1, 'Duplicate first installation')
                samples[key] = (calls, bool(first and first[0] <= 1), ep['success'])
                count += 1
        require(count == item['episodes'], 'Partial measured shard')
    require(len(samples) == len(schedule) == 768 and len(starts) == 24, 'Wrong retained population')
    sorted_starts = [starts[name] | {'index':i} for i,name in enumerate(sorted(starts))]
    return samples, sorted_starts, spikes, [slowest[group][1] for group in sorted(slowest)]


def requested_quantiles(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return dict(p50=None,p95=None)
    p50, p95 = np.percentile(values,[50,95])
    return dict(p50=float(p50),p95=float(p95))


def summaries(plot, samples, starts):
    rows, draws_by_arm = [], {}
    selections, _ = start_draws(starts)
    official = {(g['phase'],g['budget_ms']):g for g in plot['measured_groups']}
    for phase,budget in GROUPS:
        for mode in ARMS:
            key = phase,budget,mode
            episodes = [[samples[(*key, s['start_id'], condition)] for condition in ('nominal','gust')]
                        for s in starts]
            data = official[phase,budget]['methods'][mode]
            physical, cost, stats = data['physical_checks'], data['cost_vs_fixed'],data['statistics']
            calls = [c for pair in episodes for flight, _, _ in pair for c in flight]
            first = sum(installed for pair in episodes for _,installed,_ in pair)
            successes = sum(success for pair in episodes for _,_,success in pair)
            require((first,successes,len(calls)) == (physical['first_tick'],physical['successes'],physical['submitted']),
                    'Raw flight or request totals disagree with publication')
            r = dict(phase=phase,budget_ms=budget,mode=mode,episodes=physical['episodes'],
                     first_by_5ms=first,successes=successes,scheduled=physical['scheduled'],
                     submitted=physical['submitted'],valid=physical['valid'],on_time=physical['on_time'],
                     effective_delivery_percent=physical['effective_delivery_percent'],
                     incomplete_cost_exclusions=cost['incomplete_cost_exclusions'],
                     paired_cost_flights=cost['paired_complete_cost_cases'],
                     complete_flight_cost_sum=stats['full_duration_cost_sum'],
                     cost_vs_fixed_percent=cost['paired_sum_cost_change_percent'],
                     cost_ci_low_percent=cost['paired_sum_cost_change_percent_low'],
                     cost_ci_high_percent=cost['paired_sum_cost_change_percent_high'],
                     returned_motor_violations=physical['raw_violations'],applied_motor_violations=physical['applied_violations'],
                     gc_collections=sum(c[2] for c in calls),requests_with_gc=sum(c[2]>0 for c in calls),
                     gen2_collections=sum(c[3] for c in calls),gen2_ms=sum(c[4] for c in calls),
                     all_gc_ms=sum(c[5] for c in calls),max_wall_ms=max((c[1] for c in calls),default=None))
            for stratum in ('first','later','pooled'):
                def eligible(c):
                    return stratum=='pooled' or ((c[0]==0)==(stratum=='first'))
                by_start = [np.array([c[1] for flight,_,_ in pair for c in flight if eligible(c)]) for pair in episodes]
                values = np.concatenate(by_start)
                r[stratum+'_requests'] = int(values.size)
                for k,v in requested_quantiles(values).items():
                    r[stratum+'_'+k+'_ms'] = v
                if mode in ('paces','previous_paces'):
                    if len({len(a) for a in by_start})==1 and all(len(a) for a in by_start):
                        arr=np.stack(by_start)[selections].reshape(len(selections),-1)
                        draws=np.percentile(arr,95,axis=1)
                    else:
                        draws=[]
                        for selected in selections:
                            pooled=np.concatenate([by_start[i] for i in selected])
                            draws.append(np.percentile(pooled,95) if pooled.size else np.nan)
                    draws_by_arm[(*key,stratum)] = np.asarray(draws)
            require(np.isclose(r['pooled_p95_ms'],stats['requests_p95_ms'],rtol=0,atol=1e-9)
                    and np.isclose(r['first_p95_ms'],stats['first_request_p95_ms'],rtol=0,atol=1e-9),
                    'Quantiles disagree with complete native report')
            rows.append(r)
    contrasts = []
    mapped = {(r['phase'],r['budget_ms'],r['mode']):r for r in rows}
    for phase,budget in GROUPS:
        for st in ('first','later','pooled'):
            a,b = (mapped[phase,budget,mode] for mode in ('previous_paces','paces'))
            dif = draws_by_arm[phase,budget,'paces',st] - draws_by_arm[phase,budget,'previous_paces',st]
            finite=dif[np.isfinite(dif)]
            lo,hi=(float(v) for v in np.percentile(finite,[2.5,97.5])) if finite.size else (None,None)
            old, new = a[st+'_p95_ms'], b[st+'_p95_ms']
            observed = new - old if old is not None and new is not None else None
            contrasts.append(dict(phase=phase,budget_ms=budget,stratum=st,
                                  cleanup_minus_paces_p95_ms=observed,
                                  ci_low_ms=lo,ci_high_ms=hi,paired_start_draws=len(dif),valid_draws=len(finite)))
    return rows,contrasts


def restored(rental, plot):
    audit=rental/'audit'
    s=read(audit/'summary.json')
    require(read(audit/'completion.json')['summary_sha256']==digest(audit/'summary.json')==plot['same_input']['audit_sha256']
            and plot['same_input']['summary']==s and plot['same_input']['independently_reconstructed']
            and s['verified'] and s['protocol_complete'] and not s['check_failures'], 'Incomplete identity audit')
    saved=read(audit/'registration.json')
    require(saved['inputs_sha256']==digest(audit/'inputs.json'), 'Frozen input archive changed')
    fixtures=read(audit/'inputs.json')
    seen=set()
    scopes=('previous_paces','paces')
    measured = {m:Counter() for m in scopes}
    for name,sha in s['raw_files'].items():
        require(sha==digest(audit/name),'Changed restored-output shard')
        with gzip.open(audit/name,'rt') as stream:
            for line in stream:
                record=json.loads(line)
                key=record['pass'],record['fixture']
                require(key not in seen and key[0] in range(6) and key[1] in range(144)
                        and record['input_sha256']==fixtures[key[1]]['input_sha256'],'Invalid restored row')
                seen.add(key)
                for mode in scopes:
                    checks=compare(record['outputs']['full'],record['outputs'][mode])
                    measured[mode].update({'horizon':checks['scalar']['T'],'objective':checks['fields']['J'],
                                           'raw_controls':checks['fields']['raw_controls'],
                                           'raw_queue':checks['fields']['raw_queue'],'recovered_queue':checks['fields']['queue'],
                                           'complete_decision':checks['bitwise']})
    require(len(seen)==s['comparison_groups']==864 and all(v==864 for m in scopes for v in measured[m].values()),
            'A complete restored-input comparison differs')
    return dict(comparison_groups=len(seen),fixtures=len(fixtures),returns=s['returns'],
                bitwise_matches_against_full=measured,source_replay_matches=s['identity_counts']['source_replay'],
                aggregate=s['aggregate'],audit_sha256=digest(audit/'summary.json'))


def csv_output(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(rental,out,*,make_figure=True,platform_condition=None):
    rental=Path(rental).resolve()
    out=Path(out).resolve()
    if platform_condition is not None and not platform_condition.strip():
        raise ValueError('Platform condition must describe the execution environment')
    if out.exists():
        raise FileExistsError(f'Use a fresh report destination: {out}')
    register,plot,physical=validate(rental)
    samples,starts,spikes,slowest=collect_requests(rental,register)
    rows,contrasts=summaries(plot,samples,starts)
    same_input=restored(rental,plot)
    before=read(rental/'resources_before.json')
    after=read(rental/'resources_after.json')
    platform=read(rental/'platform_addendum.json')
    def stat(info):
        return {k:int(v) for k,v in (line.split() for line in info['readings']['cpu_stat'].splitlines())}
    pre,post=stat(before),stat(after)
    fields=('cpu_max','cpuset_cpus','thread_siblings','shared_l3','governor')
    summary=dict(platform=dict(cpu_model=before['cpu_model'],affinity=before['affinity'],condition=platform['condition'],
                               physical_host_exclusive_verified=platform['exclusive_physical_host_verified'],
                               cgroup_throttled_usec_change=post['throttled_usec']-pre['throttled_usec'],
                               **{k:before['readings'][k] for k in fields}),
                 registration_sha256=digest(rental/'data/registration.json'),report_sha256=digest(rental/'report/publication.json'),
                 physical_verification_route=plot['physical_verification']['route'],
                 legacy_physical_replay_passed=physical['legacy'],
                 supplemental_verified=physical['supplemental'],groups=rows,paired_p95=contrasts,
                 gen2_requests=spikes,slowest_request_by_group=slowest,same_input=same_input,
                 bootstrap_scope='1000 retained-start draws stratified by cohort/quadrant. Within-start disturbances, all recorded request latencies, arms and orders remain paired. Percentile intervals are pointwise and conditional on this campaign.',
                 cost_scope=plot['cost_scope'])
    if platform_condition is not None:
        summary['platform']['launcher_condition'] = platform['condition']
        summary['platform']['condition'] = platform_condition.strip()
    out.mkdir(parents=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    csv_output(out/'groups.csv',rows)
    csv_output(out/'paired_p95.csv',contrasts)
    if make_figure:
        from .figure import draw
        draw(summary,out)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--no-figure',action='store_true')
    p.add_argument('--platform-condition', help='Describe the execution environment in the derived report; '
                                                'retain the frozen launch label as launcher_condition.')
    args=p.parse_args()
    result=build(args.campaign,args.out,make_figure=not args.no_figure,platform_condition=args.platform_condition)
    print(result['platform']['cpu_model'],len(result['groups']),result['same_input']['comparison_groups'])
