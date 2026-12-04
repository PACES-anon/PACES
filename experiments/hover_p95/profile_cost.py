"""Attribute pooled request P95 and first-install misses in the free-first campaign."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(*fields):
    raw = json.dumps(fields, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


CERT = ('floor_ns', 'witness_generation_ns', 'dual_validation_ns', 'face_generation_ns',
        'upper_validation_ns', 'screening_ns', 'scheduling_ns')


def compact(p, ep, install):
    traces = p.get('search_trace', [])
    cert = {k: sum(t['certificate_components_ns'][k] for t in traces) for k in CERT}
    cert_total = p.get('certificate_ns', 0)
    qp = sum(t['native_qp_ns'] for t in traces)
    if cert_total != sum(cert.values()):
        raise ValueError('Inconsistent certificate component counters')
    policy = p.get('policy_component_ns', {})
    backend = p['backend_wall_ns']
    refine = policy.get('refine', backend)
    search = policy.get('search', 0)
    build = policy.get('initialize', 0) + policy.get('linearize', 0)
    parts = dict(forecast=p['prediction_ns'], outer_and_queue_checks=p['wall_ns']-p['prediction_ns']-backend,
                 build_model=build, certificate=cert_total, candidate_native_qp=qp,
                 search_other=search-cert_total-qp, refine_sqp=refine,
                 policy_other=backend-refine-search-build)
    sqp = {k: p['component_ns'][k] for k in ('initialize', 'solve', 'recover')}
    sqp['dispatch_and_other'] = refine - sum(sqp.values())
    if min(*parts.values(), *sqp.values(), *cert.values()) < 0 or sum(parts.values()) != p['wall_ns']:
        raise ValueError(f"Non-additive timings in {ep['mode']}/{ep['case_id']}/{p['cycle']}")
    return dict(case=ep['case_id'], cycle=p['cycle'], mode=ep['mode'], phase=ep['phase'],
                budget_ms=ep['budget_ms'], horizon=p['T'], first_install_tick=install.get(0) if p['cycle']==0 else None,
                planner_state_sha256=fingerprint(p['planner_state']), candidate_order=[n for t in traces for n in t['order']],
                refinement_iterations=p['iterations'], fallback=bool(p.get('refinement_fallback')),
                attempts=[{k:a[k] for k in ('backend', 'status', 'iterations', 'wall_ns')} for a in p['refinement_attempts']],
                wall_ns=p['wall_ns'], cpu_ns=p['thread_cpu_ns'], gc_ns=p['gc_collection_ns'],
                involuntary_switches=p['involuntary_context_switches'], voluntary_switches=p['voluntary_context_switches'],
                parts_ns=parts, certificate_parts_ns=cert, sqp_parts_ns=sqp)


def weighted(rows, weights):
    out = {k: sum(w*r[k] for w,r in zip(weights, rows)) for k in ('wall_ns','cpu_ns','gc_ns')}
    for field in ('parts_ns','certificate_parts_ns','sqp_parts_ns'):
        out[field] = {k: sum(w*r[field][k] for w,r in zip(weights, rows)) for k in rows[0][field]}
    return out


def subset_summary(ordered):
    lo, frac = divmod(95 * (len(ordered)-1), 100)
    return dict(n=len(ordered), p95_ns=(ordered[lo]['wall_ns']*(100-frac)+ordered[lo+1]['wall_ns']*frac)/100)


def describe(rows):
    ordered = sorted(rows, key=lambda r: (r['wall_ns'],r['case'],r['cycle']))
    lo, frac = divmod(95 * (len(rows)-1), 100)
    pair = ordered[lo:lo+2]
    weights = [(100-frac)/100, frac/100]
    # 94th through 96th percentile ranks inclusive, using nearest rank (1-based).
    window = ordered[(94*len(rows)+99)//100-1:(96*len(rows)+99)//100]
    return dict(n=len(rows), ranks_1_based=[lo+1,lo+2], weights=weights, endpoints=pair,
                at_wall_p95=weighted(pair, weights),
                neighboring_94_to_96=dict(n=len(window), cold=sum(r['cycle']==0 for r in window),
                    wall_range_ns=[window[0]['wall_ns'], window[-1]['wall_ns']],
                    mean_parts_ns={k:mean(r['parts_ns'][k] for r in window) for k in pair[0]['parts_ns']}),
                by_state={k:subset_summary([r for r in ordered if (r['cycle']==0)==is_cold])
                          for k,is_cold in [('cold',True),('warm',False)]})


def analyze(raw, verification):
    manifest = json.loads((raw/'manifest.json').read_text())
    reg = json.loads((raw/'registration.json').read_text())
    v = json.loads(verification.read_text())
    if not (v['verified'] and v['episodes']==manifest['episodes']==reg['expected_episodes']==576
            and v['manifest_sha256']==digest(raw/'manifest.json')
            and v['registration_sha256']==manifest['registration_sha256']==digest(raw/'registration.json')
            and reg['prediction'] and reg['policy']=='actual' and not reg['smoke']):
        raise ValueError('Expected the verified, complete measured-clock free-first run')
    for k in ('setup','close'):
        if digest(raw/(k+'.json')) != manifest[k+'_sha256']:
            raise ValueError(f'{k} hash mismatch')
    index = 0
    groups = defaultdict(list)
    misses = []
    totals = Counter()
    for shard in manifest['archives']:
        path = raw/shard['file']
        if digest(path) != shard['sha256']:
            raise ValueError(f'Changed archive {path}')
        with gzip.open(path, 'rt') as stream:
            count = 0
            for line in stream:
                ep = json.loads(line)
                task = reg['tasks'][index]
                if any(ep[k]!=value for k,value in task.items()) or len(ep['plans'])!=20:
                    raise ValueError('Raw episode disagrees with task registration')
                install = {item['cycle']:item['tick'] for item in ep['installed']}
                key = ep['phase'], ep['budget_ms'], ep['mode']
                for p in ep['plans']:
                    row = compact(p, ep, install)
                    groups[key].append(row)
                    if p['cycle']==0 and install.get(0)!=1:
                        misses.append(row)
                    totals['requests'] += 1
                index += 1
                count += 1
            if count != shard['episodes']:
                raise ValueError('Incomplete shard')
    if index!=manifest['episodes'] or totals['requests']!=v['submitted_requests'] or len(groups)!=12:
        raise ValueError('Incomplete profile')
    result = {}
    for phase, period in sorted({key[:2] for key in groups}):
        metrics = {arm:describe(groups[(phase,period,arm)]) for arm in ('paces','second_30','fixed_refined')}
        treated = metrics['second_30']
        fixed = metrics['fixed_refined']
        fixed_by_id = {(r['case'],r['cycle']):r for r in groups[phase,period,'fixed_refined']}
        matches = [fixed_by_id[r['case'],r['cycle']] for r in treated['endpoints']]
        delta = {k:treated['at_wall_p95']['parts_ns'][k]-val for k,val in fixed['at_wall_p95']['parts_ns'].items()}
        gap = treated['at_wall_p95']['wall_ns']-fixed['at_wall_p95']['wall_ns']
        if abs(sum(delta.values())-gap) > 1e-6:
            raise ValueError('Wall-rank difference decomposition failed')
        result[f'{phase}-{period}ms'] = dict(arms=metrics, second_minus_fixed_p95_ns=gap,
                additive_difference_ns=delta, fixed_at_same_case_cycle_as_second_endpoints=matches)
    missed_states = {r['planner_state_sha256'] for r in misses}
    repeats = sorted((r for g in groups.values() for r in g if r['cycle']==0 and r['planner_state_sha256'] in missed_states),
                     key=lambda r:(r['case'],r['phase'],r['budget_ms'],r['mode']))
    return dict(source_sha256=digest(Path(__file__)), manifest_sha256=v['manifest_sha256'],
        registration_sha256=v['registration_sha256'], verification_sha256=digest(verification),
        definitions=['Times are in ns. Cold means cycle 0, warm means subsequent episode requests.',
            'Type-7 pooled wall P95 is a weighted sum of two observed requests. Every component uses those same weights and requests.',
            'Differences compare each arm at its own wall ranks, and sum to the wall gap. This is descriptive accounting; rankings and trajectories can differ.',
            'Matched fixed controls share the same initial case, disturbance, order, budget and cycle. Planner states may diverge after the first installation.',
            'Refine SQP is the variable policy refinement envelope or the fixed backend envelope; dispatch_and_other also absorbs fixed backend overhead.',
            'Outer and queue checks includes all request work outside forecasting and backend. Search other excludes nested certificate and native candidate QP time.',
            'SQP subcomponents and certificate subcomponents nest in their parent. Thread CPU and GC are overlays. CPU time alone does not identify a cause.',
            'First misses use installed action tick (expected tick 1). Repeat matches use an exact hash of the first planner state.'],
        groups=result, first_misses=misses, cold_repeats_at_same_state=repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='prior measured flights archive')
    parser.add_argument('--verification', type=Path, required=True, help='matching numerical audit')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.data,args.verification)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
