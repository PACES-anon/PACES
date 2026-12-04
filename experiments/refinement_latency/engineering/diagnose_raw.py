"""Read-only, stdlib-only independent reconstruction of refinement engineering.

No measured helper, numerical controller, or solver is imported. All statistical
populations, numerical comparisons and gates are rebuilt from archived returns.
"""
import bisect
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARMS = ('reference', 'compiled', 'dual')
FIELDS = ('J', 'common_rollout_J', 'solver_nominal_J', 'planner_time_price',
          'local_QP_J', 'queue', 'raw_queue', 'raw_controls', 'states',
          'nominal_states', 'residuals')
IDENTITY = ('T', 'status', 'converged', 'iteration_limit', 'iterations',
            'outer_iterations', 'refinement_fallback', 'refinement_attempts',
            'failed_refinement_attempt', 'refinement_work_complete',
            'failed_exact_memory_reset')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stream(path):
    with gzip.open(path, 'rt') as f:
        for line in f:
            yield json.loads(line)


def canonical(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False)


def vh(v):
    return hashlib.sha256(canonical(v).encode()).hexdigest()


def strip(v):
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if not k.endswith('_ns')
                and not k.startswith('gc_') and k not in
                ('solver_time_s', 'voluntary_context_switches', 'involuntary_context_switches')}
    if isinstance(v, list):
        return [strip(x) for x in v]
    return v


def numbers(v):
    if isinstance(v, list):
        children = [numbers(x) for x in v]
        shapes = [x[0] for x in children]
        assert not shapes or all(x == shapes[0] for x in shapes)
        return (len(v),) + (shapes[0] if shapes else ()), [x for _, xs in children for x in xs]
    assert isinstance(v, (float, int)) and math.isfinite(v)
    return (), [float(v)]


def difference(a, b):
    sa, va = numbers(a); sb, vb = numbers(b)
    same = sa == sb
    return {'bitwise': same and all(struct.pack('!d', x) == struct.pack('!d', y)
                                   for x, y in zip(va, vb)),
            'max_abs': max((abs(x-y) for x, y in zip(va, vb)), default=0.) if same else None}


def compare(a, b, full=False):
    assert 'error' not in a and 'error' not in b
    assert all(k in a and k in b and difference(a[k], b[k])['bitwise'] for k in FIELDS)
    for k in IDENTITY:
        assert (k in a) == (k in b) and vh(strip(a.get(k))) == vh(strip(b.get(k))), k
    aa, bb = a['search_trace'], b['search_trace']
    assert aa and len(aa) == len(bb)
    excluded = 0
    for x, y in zip(aa, bb):
        for k in ('selected_horizon', 'accepted_horizon', 'alpha', 'nonlinear_J'):
            assert (k in x) == (k in y) and x.get(k) == y.get(k)
        assert ('fallback' in x) == ('fallback' in y)
        if 'fallback' in x:
            assert x['fallback']['N'] == y['fallback']['N']
        for k in ('local_QP_J', 'nominal_controls'):
            assert difference(x[k], y[k])['bitwise']
        ax = {z['N']: z for z in x['solved']}; by = {z['N']: z for z in y['solved']}
        assert len(ax) == len(x['solved']) and len(by) == len(y['solved'])
        assert x['selected_horizon'] in ax and y['selected_horizon'] in by
        for n in ax.keys() & by.keys():
            assert all(difference(ax[n][k], by[n][k])['bitwise'] for k in ('J', 'controls', 'raw_controls'))
        if full:
            family = set(x['horizons']); omitted = set(map(int, y['excluded']))
            assert family == set(y['horizons']) == set(ax)
            assert set(by).isdisjoint(omitted) and set(by) | omitted == family
            for n, proof in y['excluded'].items():
                lo, up, guard = (proof[k] for k in ('lower', 'upper', 'guard'))
                assert all(math.isfinite(z) for z in (lo, up, guard))
                assert guard >= 0 and lo > up+guard
                cost = ax[int(n)]['J']
                assert math.isfinite(cost) and lo-cost <= 1e-9*max(1, abs(cost))
                excluded += 1
    return excluded


def pct(values, q):
    a = sorted(values); p = (len(a)-1)*q; lo = math.floor(p); hi = math.ceil(p)
    return a[lo]+(a[hi]-a[lo])*(p-lo)


def stats(values):
    return {'count': len(values), 'p50': pct(values, .5), 'p95': pct(values, .95),
            'p99': pct(values, .99), 'max': max(values), 'total': sum(values)}


def summary(records):
    first = [r for r in records if r['cycle'] == 0]
    return {'requests': len(records), 'wall_ms': stats([r['wall_ms'] for r in records]),
            'first_wall_ms': stats([r['wall_ms'] for r in first]),
            'first_above_5': sum(r['wall_ms'] > 5 for r in first),
            'above_50': sum(r['wall_ms'] > 50 for r in records),
            'above_100': sum(r['wall_ms'] > 100 for r in records),
            'gc': [sum(r['gc'][g] for r in records) for g in range(3)],
            'hpipm_iterations': sum(r['ipm'] for r in records),
            'first_hpipm_iterations': sum(r['ipm'] for r in first),
            'native_phase_totals_ms': {k: sum(r['native_ms'][k] for r in records)
                                      for k in records[0]['native_ms']}}


def compact(row, arm, out, native=None, ipm=None):
    return {'phase': row.get('phase', row.get('timing_order')), 'case_id': row['case_id'],
            'cycle': row['cycle'], 'arm': arm, 'T': out['T'],
            'wall_ms': out['wall_ns']*1e-6, 'cpu_ms': out['thread_cpu_ns']*1e-6,
            'wall_minus_cpu_ms': out['wall_minus_thread_cpu_ns']*1e-6,
            'cert_ms': out['certificate_ns']*1e-6,
            'policy_ms': {k: v*1e-6 for k, v in out['policy_component_ns'].items()},
            'native_ms': {k: v*1e3 for k, v in (native or {}).items()},
            'native_solver_ms': out['solver_time_s']*1e3,
            'gc': out['gc_collections'], 'gc_ms': out['gc_collection_ns']*1e-6,
            'involuntary': out['involuntary_context_switches'],
            'voluntary': out['voluntary_context_switches'], 'sqp': out['iterations'],
            'ipm': ipm, 'status': out['status'], 'residual_max': max(out['residuals']),
            'fallback': out['refinement_fallback']}


def supports(records):
    ordered = sorted(records, key=lambda r: r['wall_ms']); p = (len(ordered)-1)*.95
    lo, hi = math.floor(p), math.ceil(p)
    return [dict(ordered[lo], quantile_weight=1-(p-lo)), dict(ordered[hi], quantile_weight=p-lo)]


def verify_hashes(directory, summary, registration):
    assert sha(directory/'observations.jsonl.gz') == summary['raw_sha256']
    assert sha(directory/'registration.json') == summary['registration_sha256']
    assert all(sha(ROOT/p) == h for p, h in registration['sources'].items())
    assert summary['sources_unchanged']
    return {'registration': sha(directory/'registration.json'), 'raw': sha(directory/'observations.jsonl.gz'),
            'summary': sha(directory/'summary.json'), 'frozen_source_count': len(registration['sources'])}


def dual_audit():
    folder = HERE/'qp_dual_results'; registered = read(folder/'registration.json'); archived = read(folder/'summary.json')
    hashes = verify_hashes(folder, archived, registered)
    assert all(sha(ROOT/p) == h for p, h in registered['extra_sources'].items())
    assert sha(HERE/'qp_dual_protocol.md') == registered['protocol_sha256']
    assert registered['gc_enabled'] and registered['cpu_affinity'] == [23]
    options = registered['options']; assert options['reference'] == options['compiled']
    expected = json.loads(json.dumps(options['compiled']))
    for v in expected.values():
        assert v['exact']['qp_solver_warm_start'] == 0
        v['exact']['qp_solver_warm_start'] = 2
        for attempt in (v['exact'], v['fallback']):
            assert not attempt['nlp_solver_warm_start_first_qp']
            assert not attempt['nlp_solver_warm_start_first_qp_from_nlp']
        assert v['fallback']['qp_solver_warm_start'] == 0 and v['fallback']['qp_solver_cond_N'] == 10
    assert expected == options['dual'] == options['dual_full']
    records, output_seen, work_seen, fixtures, orders = [], {}, {}, {}, defaultdict(list)
    max_diff = {k: 0. for k in FIELDS}; changed = Counter(); quality = Counter()
    p0_outputs = {}; source_check_count = 0; first_qp_comparisons = 0
    max_residual = {arm: 0. for arm in ARMS}
    for i, row in enumerate(stream(folder/'observations.jsonl.gz')):
        p = row['pass_index']; index = row['fixture_index']; source = row['source_plan']
        assert p == i//48 and index == (i%48 if p%2 == 0 else 47-i%48)
        assert tuple(row['arms']) == tuple(itertools.permutations(ARMS))[(index+p)%6]
        item = registered['schedule'][i]
        assert all(row[k] == item[k] for k in ('phase', 'pass_index', 'fixture_index', 'case_id', 'cycle', 'arms'))
        input_hash = vh({k: source[k] for k in ('state', 'previous_controls', 'elapsed_stages')})
        assert input_hash == item['restored_input_sha256']
        source_hash = vh(source); key = (row['case_id'], row['cycle'])
        assert key not in fixtures or fixtures[key] == (source_hash, row['start_id'])
        fixtures[key] = source_hash, row['start_id']; orders[index].append(tuple(row['arms']))
        reference, compiled, dual = (row['outputs'][k] for k in ARMS)
        assert vh(strip(reference)) == vh(strip(compiled))
        for k in ('initial_controls', 'previous_controls', 'initial_horizon', 'elapsed_stages', 'search_trace'):
            assert vh(strip(compiled[k])) == vh(strip(dual[k]))
        for arm in ('reference', 'compiled'):
            compare(source, row['outputs'][arm]); source_check_count += 1
        old_converged = any(r['status'] == 0 and max(r['residuals']) <= 1e-6 for r in (reference, compiled))
        dual_converged = dual['status'] == 0 and max(dual['residuals']) <= 1e-6
        quality['invalid'] += 'error' in dual
        quality['lost_convergence'] += old_converged and not dual_converged
        quality['changed_horizon'] += dual['T'] != reference['T']
        quality['declared_inconsistent'] += bool(dual['converged']) != dual_converged
        quality['accepted_unconverged'] += 'error' not in dual and not dual_converged
        for k in FIELDS:
            d = difference(compiled[k], dual[k]); assert d['max_abs'] is not None
            max_diff[k] = max(max_diff[k], d['max_abs'])
            changed[k] += not d['bitwise']
        for k in ('T', 'status', 'iterations', 'refinement_fallback'):
            changed[k] += compiled[k] != dual[k]
        for arm in ARMS:
            out = row['outputs'][arm]; qs = row['qp_stats'][arm]
            assert 'error' not in out and qs['complete_inner_work'] and len(qs['attempts']) == 1
            attempt = qs['attempts'][0]; st = attempt['stats']
            assert attempt['available'] and attempt['backend'] == 'EXACT' and not attempt['getter_errors']
            _, vector = numbers(st['qp_iter'])
            assert vector and all(n >= 0 and n == int(n) for n in vector)
            assert st['sqp_iter'] == out['refinement_attempts'][-1]['iterations'] == out['iterations']
            assert sum(vector) == qs['hpipm_iterations'] == attempt['hpipm_iterations']
            assert len(vector) == st['sqp_iter']+1 and vector[0] == 0
            assert all(x == 0 for x in numbers(st['qp_stat'])[1])
            if arm == 'dual' and len(vector) > 1:
                assert vector[1] == numbers(row['qp_stats']['compiled']['attempts'][0]['stats']['qp_iter'])[1][1]
                first_qp_comparisons += 1
            max_residual[arm] = max(max_residual[arm], max(out['residuals']))
            work_hash = vh({k: st[k] for k in ('qp_iter', 'qp_stat', 'alpha', 'sqp_iter')})
            output_hash = vh(strip(out)); oldkey = (index, arm)
            assert oldkey not in output_seen or output_seen[oldkey] == output_hash
            assert oldkey not in work_seen or work_seen[oldkey] == work_hash
            output_seen[oldkey] = output_hash; work_seen[oldkey] = work_hash
            if p == 0 and arm == 'dual':
                p0_outputs[index] = vh(out)
            record = compact(row, arm, out, {k: v for k, v in st.items() if k.startswith('time_')}, int(sum(vector)))
            records.append(record)
    assert len(records) == 864 and len(fixtures) == 48 and len(orders) == 48
    assert all(set(v) == set(itertools.permutations(ARMS)) for v in orders.values())
    starts = {v[1] for v in fixtures.values()}; assert starts == set(registered['source']['original_starts'])
    assert len(starts) == 8 and Counter(k[1] for k in fixtures) == {0: 16, 7: 16, 19: 16}
    for start in starts:
        assert {k[0] for k, v in fixtures.items() if v[1] == start} == {start+'_nominal', start+'_gust'}
    archive = ROOT/'experiments/execution_tail/data/confirmation'
    assert sha(archive/'manifest.json') == registered['source']['manifest_sha256']
    source_recovered = 0
    for name, h in registered['source']['shards'].items():
        assert sha(archive/name) == h
        for episode in stream(archive/name):
            if (episode['mode'], episode['phase'], episode['budget_ms']) != ('paces', 'primary', 50):
                continue
            for plan in episode['plans']:
                key = (episode['case_id'], plan['cycle'])
                if key in fixtures:
                    assert vh(plan) == fixtures[key][0]; source_recovered += 1
    assert source_recovered == 48
    full_indices, exclusions = set(), 0
    for row in stream(folder/'full_audit.jsonl.gz'):
        index = row['fixture_index']; assert index not in full_indices
        full_indices.add(index); assert vh(row['paces']) == p0_outputs[index]
        assert vh(row['source_plan']) == fixtures[row['case_id'], row['cycle']][0]
        exclusions += compare(row['full'], row['paces'], full=True)
    assert full_indices == set(range(48))
    assert sha(folder/'full_audit.jsonl.gz') == archived['full_audit_sha256']
    groups = []
    for p in range(1, 7):
        for arm in ARMS:
            groups.append({'phase': f'pass_{p}', 'arm': arm, **summary([r for r in records if r['phase'] == f'pass_{p}' and r['arm'] == arm])})
    aggregate = {arm: summary([r for r in records if r['arm'] == arm]) for arm in ARMS}
    contrasts = []
    for p in range(1, 7):
        phase = f'pass_{p}'; c, d = [next(g for g in groups if (g['phase'], g['arm']) == (phase, arm)) for arm in ('compiled', 'dual')]
        contrast = {'phase': phase, 'all_p95_delta_ms': d['wall_ms']['p95']-c['wall_ms']['p95'],
                    'first_p95_delta_ms': d['first_wall_ms']['p95']-c['first_wall_ms']['p95'],
                    'first_above_5_delta': d['first_above_5']-c['first_above_5'],
                    'ipm_delta': d['hpipm_iterations']-c['hpipm_iterations'],
                    'first_ipm_delta': d['first_hpipm_iterations']-c['first_hpipm_iterations']}
        contrast['passed'] = contrast['all_p95_delta_ms'] <= 1e-6 and contrast['first_p95_delta_ms'] <= 1e-6 and contrast['first_above_5_delta'] <= 0
        if not contrast['passed']:
            contrast['support'] = {}
            for arm in ('compiled', 'dual'):
                population = [r for r in records if r['phase'] == phase and r['arm'] == arm]
                selected = population if contrast['all_p95_delta_ms'] > 1e-6 else [r for r in population if r['cycle'] == 0]
                contrast['support'][arm] = supports(selected)
            support_keys = {(r['case_id'], r['cycle']) for v in contrast['support'].values() for r in v}
            contrast['support_exact_peers'] = [r for r in records if r['phase'] == phase and (r['case_id'], r['cycle']) in support_keys and r['arm'] in ('compiled', 'dual')]
        contrasts.append(contrast)
    gates = {'baseline_and_repeat_identity': True, 'dual_full_paces_bitwise': True,
             'dual_quality': all(quality[k] == 0 for k in ('invalid', 'lost_convergence', 'changed_horizon', 'declared_inconsistent')),
             'inner_work_reduction': all(aggregate['dual'][k] < aggregate['compiled'][k] for k in ('hpipm_iterations', 'first_hpipm_iterations')),
             'latency_nonregression': all(c['passed'] for c in contrasts)}
    assert gates == archived['gates']
    for c, old in zip(contrasts, archived['dual_minus_compiled_by_pass']):
        assert all(abs(c[k]-old[k]) < 1e-12 for k in ('all_p95_delta_ms', 'first_p95_delta_ms', 'first_above_5_delta'))
    return {'hashes': hashes | {'full_audit': sha(folder/'full_audit.jsonl.gz'),
                               'protocol': registered['protocol_sha256'], 'extra_sources': registered['extra_sources']},
            'performance_requests': len(records), 'full_audit_requests': 48, 'source_checks': source_check_count,
            'source_fixtures_recovered': source_recovered, 'full_exclusions_checked': exclusions,
            'unique_starts': sorted(starts), 'fixtures': len(fixtures), 'options_checked': True,
            'within_arm_repeated_full_outputs_and_work_match': True, 'full_source_bits_verified': True,
            'canonical_seed_and_selector_trace_match': True,
            'executed_first_qp_iteration_counts_match': first_qp_comparisons,
            'max_fresh_residual_by_arm': max_residual,
            'quality': dict(quality), 'dual_minus_compiled_max_abs': max_diff, 'changed_requests': dict(changed),
            'groups': groups, 'aggregate': aggregate, 'contrasts': contrasts, 'gates': gates,
            'candidate': 'dual' if all(gates.values()) else 'compiled',
            'all_slow_requests_above_5_ms': [r for r in records if r['wall_ms'] > 5],
            'all_gc_requests': [r for r in records if sum(r['gc'])],
            'max_request_per_arm': {arm: max((r for r in records if r['arm'] == arm), key=lambda r: r['wall_ms']) for arm in ARMS}}


def prior_regression():
    path = ROOT/'experiments/first_tick/data/same_input/pairs.jsonl.gz'
    records, peers = [], {}
    for row in stream(path):
        if row['timing_order'] != 'primary_1':
            continue
        sample = row['sample']; label = {'phase': row['timing_order'], 'case_id': sample['case_id'], 'cycle': sample['cycle']}
        for arm in ('previous_paces', 'paces'):
            r = compact(label, arm, row[arm]); records.append(r)
        if sample['cycle'] == 0 and sample['case_id'] in ('new_16_nominal', 'new_20_nominal'):
            compare(row['previous_paces'], row['paces'])
            peers[sample['case_id']] = {'previous': compact(label, 'previous_paces', row['previous_paces']),
                                       'paces': compact(label, 'paces', row['paces']), 'bitwise': True,
                                       'source_plan_sha256': vh(sample['source_plan'])}
    per_arm = {arm: stats([r['wall_ms'] for r in records if r['arm'] == arm]) for arm in ('previous_paces', 'paces')}
    return {'archive_sha256': sha(path), 'requests_per_arm': per_arm['paces']['count'], 'wall_ms': per_arm,
            'p95_change_percent': 100*(per_arm['paces']['p95']/per_arm['previous_paces']['p95']-1),
            'p95_support': {arm: supports([r for r in records if r['arm'] == arm]) for arm in per_arm},
            'new_support_exact_pairs': peers}


def native_profiles(prior):
    hostpath = HERE/'host-reference.jsonl.gz'
    hostrows = list(stream(hostpath)); header = hostrows.pop(0)
    stamps = [r['monotonic_ns'] for r in hostrows]
    results = {'host_sha256': sha(hostpath), 'observer': header}
    for name in ('reference_profile', 'observed_profile'):
        directory = HERE/name; reg = read(directory/'registration.json'); archived = read(directory/'summary.json')
        hashes = verify_hashes(directory, archived, reg)
        assert reg['script_sha256'] == sha(HERE/'native_profile.py')
        records, operations = [], []
        observed_source_hashes = set()
        for row in stream(directory/'observations.jsonl.gz'):
            assert vh(strip(row['outputs']['plain'])) == vh(strip(row['outputs']['diagnostic']))
            for arm in ('plain', 'diagnostic'):
                compare(row['source_plan'], row['outputs'][arm])
                if name == 'observed_profile':
                    assert vh(row['source_plan']) == prior['new_support_exact_pairs'][row['case_id']]['source_plan_sha256']
                    observed_source_hashes.add(vh(row['source_plan']))
                out = row['outputs'][arm]; probe = row['probe'][arm]
                solves = [r for r in probe if r['operation'] == 'solve']
                assert not probe if arm == 'plain' else len(solves) == 1
                native = solves[0]['native_phases_s'] if solves else {}
                compact_row = compact(row, arm, out, native)
                alignment = row['alignment'][arm]
                middle = (alignment['outer_start_monotonic_ns']+alignment['outer_end_monotonic_ns'])//2
                i = bisect.bisect_left(stamps, middle)
                near = min((j for j in (i-1, i) if 0 <= j < len(stamps)), key=lambda j: abs(stamps[j]-middle))
                compact_row['nearby_reported_GHz'] = int(hostrows[near]['cpufreq']['23']['scaling_cur_freq'])/1e6
                compact_row['frequency_sample_distance_ms'] = abs(stamps[near]-middle)*1e-6
                compact_row['native_faults_switches'] = {k: sum(op[k] for op in probe)
                    for k in ('minor_faults', 'major_faults', 'voluntary_switches', 'involuntary_switches')}
                for op in probe:
                    assert op['error'] is None and not op.get('phase_getter_errors', {})
                    operations.append(dict(op, cycle=row['cycle']))
                records.append(compact_row)
        first = [r for r in records if r['arm'] == 'diagnostic' and r['cycle'] == 0]
        native = {k: sum(r['native_ms'][k] for r in first) for k in first[0]['native_ms']}
        groups = {}
        for arm in ('plain', 'diagnostic'):
            pop = [r for r in records if r['arm'] == arm]; first_arm = [r for r in pop if r['cycle'] == 0]
            groups[arm] = {'requests': len(pop), 'first_requests': len(first_arm),
                          'wall_ms': stats([r['wall_ms'] for r in pop]),
                          'first_wall_ms': stats([r['wall_ms'] for r in first_arm]),
                          'first_above_5_ms': sum(r['wall_ms'] > 5 for r in first_arm),
                          'gc': [sum(r['gc'][g] for r in pop) for g in range(3)]}
        results[name] = {'hashes': hashes, 'requests': len(records), 'groups': groups,
                        'first_native_phase_fraction_of_sum_total': {k: v/native['time_tot'] for k, v in native.items()},
                        'first_native_phase_median_ms': {k: pct([r['native_ms'][k] for r in first], .5) for k in native},
                        'first_operation_median_ms': {k: pct([r['wall_ns']*1e-6 for r in operations if r['operation'] == k and r['cycle'] == 0], .5) for k in ('reset', 'initialize', 'solve', 'recover')},
                        'all_native_faults_switches': {k: sum(r[k] for r in operations) for k in ('minor_faults', 'major_faults', 'voluntary_switches', 'involuntary_switches')},
                        'max_frequency_sample_distance_ms': max(r['frequency_sample_distance_ms'] for r in records),
                        'nearby_frequency_by_wall': {label: stats([r['nearby_reported_GHz'] for r in records if (r['wall_ms'] > 5) == above])
                                                    for label, above in (('above_5', True), ('at_most_5', False))},
                        'slowest_diagnostic': sorted((r for r in records if r['arm'] == 'diagnostic'), key=lambda r: r['wall_ms'], reverse=True)[:3],
                        'observed_exact_source_hashes_match': len(observed_source_hashes) == 2 if name == 'observed_profile' else None}
    return results


def markdown(result):
    q = result['qp_dual']; prior = result['prior_first_tick_primary_1']; profiles = result['native_profiles']
    lines = [
        '# Independent refinement-latency engineering diagnosis', '',
        'The registered within-request dual/slack-reuse candidate is **not admitted**. '
        'Raw-record reconstruction passes numerical identity, quality, and inner-work gates, '
        'but fails the prewritten per-pass latency gate. The next independently registered '
        'formal candidate is therefore **compiled-only**, without retuning warm-start levels, '
        'discarding observations, or changing acceptance conditions.', '',
        'This report uses only local archived returns. `diagnose_raw.py` imports the Python '
        'standard library; it does not import measured experiment helpers, controllers, or '
        'solvers. Its independent comparisons use float64 byte equality for complete numeric '
        'arrays, full non-timing output hashes, and direct reconstruction of quantiles, '
        'candidate census, exclusions, and gates. Run from the repository root:', '',
        '```sh', 'python3 experiments/refinement_latency/engineering/diagnose_raw.py', '```', '',
        '## What the preceding P95 regression actually contains', '',
        f'The frozen first_tick primary_1 pass has 144 inputs per arm. Its same-input P95 '
        f'changes from {prior["wall_ms"]["previous_paces"]["p95"]:.8f} to '
        f'{prior["wall_ms"]["paces"]["p95"]:.8f} ms '
        f'(**+{prior["p95_change_percent"]:.6f}%**). These are marginal quantiles, '
        'so their supporting inputs need not be the same. The new P95 is 0.15 times '
        '`new_16_nominal/cycle0` plus 0.85 times `new_20_nominal/cycle0`; the old '
        'support is `new_21_gust/cycle0` and `new_15_nominal/cycle0`.', '',
        '| Exact input | Old wall | New wall | New CPU | Refine delta | Native solve delta | Certificate delta |',
        '|---|---:|---:|---:|---:|---:|---:|'
    ]
    for name, pair in prior['new_support_exact_pairs'].items():
        a, b = pair['previous'], pair['paces']
        lines.append(f'| {name} | {a["wall_ms"]:.6f} | {b["wall_ms"]:.6f} | {b["cpu_ms"]:.6f} | '
                     f'{b["policy_ms"]["refine"]-a["policy_ms"]["refine"]:+.6f} | '
                     f'{b["native_solver_ms"]-a["native_solver_ms"]:+.6f} | '
                     f'{b["cert_ms"]-a["cert_ms"]:+.6f} |')
    lines += ['', 'Times are milliseconds. Both exact pairs retain the same complete numerical '
              'result, horizon and recorded work. Both new supports have zero GC collections '
              'and zero involuntary switches. CPU follows wall closely. The signed wall-minus-CPU '
              'difference is retained, including a small negative value from nonidentical clock '
              'intervals. This supports investigating executed native work and screening; it '
              'does not identify a processor-frequency or cache cause.', '',
              '## Native phase evidence and its limits', '',
              'The original-eight-development profile has 192 requests (plain/diagnostic, '
              'two orders, 48 fixtures). The separate two-case profile has 128 requests '
              'from the exact previously observed `new_16_nominal` and `new_20_nominal` '
              'cycle-zero archived inputs. Those two cases are diagnostics, not holdouts. '
              'All plain/diagnostic complete non-timing outputs and source numerical '
              'outputs were independently rechecked; all 129 frozen source hashes match.', '',
              '| Profile | First native QP share | HPIPM solver share | Condensing share | Linearization/assembly share |',
              '|---|---:|---:|---:|---:|']
    for name in ('reference_profile', 'observed_profile'):
        p = profiles[name]['first_native_phase_fraction_of_sum_total']
        lines.append(f'| {name} | {100*p["time_qp"]:.3f}% | {100*p["time_qp_solver_call"]:.3f}% | '
                     f'{100*p["time_qp_xcond"]:.3f}% | {100*p["time_lin"]:.3f}% |')
    lines += ['', 'Shares divide sums of first-request native phase times by the sum of '
              'native total time. HPIPM and condensing are subdivisions of QP time, '
              'not additional additive phases. The first-request median direct operation '
              'times (reset / initialize / solve / recover) are '
              '0.016520 / 0.015337 / 1.080064 / 0.041302 ms for development and '
              '0.016535 / 0.013465 / 1.317613 / 0.043019 ms for the two observed cases. '
              'Interface work is already small compared with native SQP; QP work is the '
              'larger remaining target than generated derivatives alone.', '',
              'The pinned discrete-dynamics exact callback already produces the transition, '
              'Jacobian and weighted Hessian together. `time_lin` also includes matrix/vector '
              'assembly, objective and regularization work; it is not a pure derivative timer. '
              'Discrete `time_sim`, `time_sim_ad` and `time_sim_la` are hardcoded zero. '
              'Fresh postsolve KKT reconstruction remains necessary and unchanged. '
              'Source-level details and hashes are in `qp_optimization_review.md` and '
              '`alloc_inspection.json`.', '',
              'The profiles retain normal GC; all 320 requests have zero measured GC. '
              'Across diagnostic native operations development records 21 minor faults, '
              'zero major faults and zero switches; the observed cases record nine minor '
              'faults, zero major faults and one involuntary switch. A later '
              '`primary_2/new_16_nominal` request still takes 6.088372 ms '
              '(CPU 6.081142 ms; native 2.318 ms, QP 1.702 ms) with **zero faults and '
              'zero switches**, so the variation is not confined to first-touch faults.', '',
              'The external observer runs on CPU22 at 5 ms intervals while requests use '
              'CPU23. All nearest samples lie within 5 ms of request midpoint. '
              'For the observed-case profile, the median nearby driver-reported frequency '
              'is 4.744768 GHz for >5 ms requests and 4.762305 GHz for <=5 ms requests; '
              'their ranges overlap. Both slow development requests are sampled near '
              '4.74–4.76 GHz. A previously seen idle frequency of 545 MHz therefore '
              'cannot explain old slow requests by itself. Sampling overhead is not assumed '
              'zero, and no request cycle counts or cache counters were available under '
              'ordinary permissions. These observations neither establish nor exclude '
              'frequency/cache causality.', '',
              '## What was tested for dual/slack reuse', '',
              'The three arms use the same selector, canonical primal seed, original constraints '
              'and objective, NLP tolerance 1e-6, QP tolerance 1e-7, iteration limits, '
              'merit globalization, full reset and original validation. `reference` uses '
              'the frozen generated-C compilation; `compiled` changes only generated C '
              'flags to `-O3 -march=native -ffp-contract=off`; `dual` additionally sets '
              'EXACT `qp_solver_warm_start=2`. Both first-QP warm-start flags remain false. '
              'GN fallback remains cold level zero with condensing ten.', '',
              'Pinned acados SQP forces the first QP to level zero on every solve, then '
              'restores the configured level. The HPIPM adapter zeros the primal delta '
              'each QP; level two reuses pi and clips retained lam/t below to 0.1. '
              'Thus this candidate reuses within-request dual/slack information, '
              'not a previous request’s primal iterate. The archived solver options '
              'were independently checked for every horizon; all 288 executed first-QP '
              'iteration counts also match compiled. This observation supplements the '
              'source-level initialization proof rather than replacing it.', '',
              'Eight original starts × nominal/gust × cycles 0, 7 and 19 give 48 fixtures. '
              'Each fixture sees all six arm permutations; alternating passes reverse fixture '
              'order. All 864 measured requests and 48 subsequent Full audit requests are '
              'present. Normal GC remains enabled. Native stats getters occur after '
              '`timed_request`; they are engineering diagnostics excluded from the production '
              'request timer. The separate Full audits occur after all performance requests.', '',
              '## Independent numerical and work audit', '',
              f'- Recovered all 48 source plans from the original 32 confirmation shards, '
              f'checking the manifest and every shard hash. All {q["source_checks"]} '
              'reference/compiled source comparisons pass complete float64 numerical equality.',
              '- Every reference/compiled complete non-timing return is identical. Every '
              'arm repeats its own full non-timing output and native qp_iter/qp_stat/alpha/'
              'sqp_iter arrays across all six passes. All initial controls, previous controls, '
              'selected horizon and complete pre-refinement selector traces match between compiled and dual.',
              f'- All 48 dual Full/PACES complete U/X/J/T/status/residual and successful/failed '
              f'attempt-record comparisons pass bitwise. All {q["full_exclusions_checked"]} '
              'exclusions pass strict lower > upper+guard and comparison with the corresponding '
              'Full feasible cost. This is an empirical exclusion check, not an interval proof.',
              '- All 864 measured outputs are converged status-zero returns; none uses '
              'fallback or returns invalid. Maximum fresh KKT residual is '
              f'{q["max_fresh_residual_by_arm"]["compiled"]:.9g} for reference/compiled and '
              f'{q["max_fresh_residual_by_arm"]["dual"]:.9g} for dual, both within the original 1e-6 criterion.',
              '- Dual changes the numerical iteration path: maximum absolute objective change '
              f'is {q["dual_minus_compiled_max_abs"]["J"]:.9g}, full motor-command change '
              f'{q["dual_minus_compiled_max_abs"]["queue"]:.9g}, propagated-state change '
              f'{q["dual_minus_compiled_max_abs"]["states"]:.9g}, and residual change '
              f'{q["dual_minus_compiled_max_abs"]["residuals"]:.9g}. Full motor arrays differ '
              'bitwise on 192/288 compiled/dual requests. Horizons, status, outer SQP iteration '
              'counts and fallback choices do not change. Old/dual bitwise equality was '
              'explicitly not an admission gate; new Full/PACES equality remains mandatory.', '',
              '| Arm | All inner IPM iterations | Cycle-zero inner IPM iterations |',
              '|---|---:|---:|']
    for arm, g in q['aggregate'].items():
        lines.append(f'| {arm} | {g["hpipm_iterations"]} | {g["first_hpipm_iterations"]} |')
    lines += ['', 'Dual reduces summed IPM iterations by 486/3768 = **12.898%**, and '
              'cycle-zero iterations by 468/3024 = **15.476%**. Every pass saves 81 '
              'iterations overall and 78 on first requests. This sums the whole recorded '
              'qp_iter vector, including the initial zero entry, with complete attempt '
              'coverage. No failed/reset attempt is substituted with zero.', '',
              '## Latency gate reconstruction', '',
              'Each cell below is **all-request P95 / first-request P95 / first >5 ms count**. '
              'Each arm/pass includes 48 requests and 16 first requests. Times are milliseconds; '
              'linear quantile interpolation matches the registered calculation.', '',
              '| Pass | Reference | Compiled | Dual | Dual gate |',
              '|---|---:|---:|---:|---|']
    for c in q['contrasts']:
        groups = {g['arm']: g for g in q['groups'] if g['phase'] == c['phase']}
        cells = [f'{groups[a]["wall_ms"]["p95"]:.6f} / {groups[a]["first_wall_ms"]["p95"]:.6f} / {groups[a]["first_above_5"]}' for a in ARMS]
        lines.append('| '+c['phase']+' | '+' | '.join(cells)+' | '+('pass' if c['passed'] else '**fail**')+' |')
    lines += ['', 'The prewritten 1e-6 ms tie is applied separately to every all-request '
              'and first-request P95. Pass 5 all-request P95 increases '
              '**0.0318807 ms** (3.8151389 → 3.8470196); pass 6 first-request P95 '
              'increases **0.2830075 ms** (5.16915225 → 5.45215975). All first >5 ms '
              'count gates pass. The two failed P95 gates are retained.', '',
              'Pass 5 marginal P95 supports are different inputs: compiled uses '
              '`development_demanding_3_nominal` and `development_demanding_ref_nominal`, '
              'while dual uses `development_demanding_1_nominal` and '
              '`development_demanding_1_gust` (weights 0.35/0.65). The JSON retains both '
              'marginal supports and every exact peer. It would be incorrect to subtract '
              'unpaired component quantiles as if they described one request.', '',
              'Pass 6 first-request supports are the same nominal/gust cases of '
              '`development_demanding_1`, weighted 0.75/0.25. Their exact deltas expose '
              'why fewer QP iterations are insufficient for a total-request gate:', '',
              '| Input | Wall delta | CPU delta | Search delta | Refine delta | Native QP delta |',
              '|---|---:|---:|---:|---:|---:|']
    peers = next(c for c in q['contrasts'] if c['phase'] == 'pass_6')['support_exact_peers']
    for case in ('development_demanding_1_nominal', 'development_demanding_1_gust'):
        a, b = [next(r for r in peers if r['case_id'] == case and r['arm'] == arm) for arm in ('compiled', 'dual')]
        lines.append(f'| {case} | {b["wall_ms"]-a["wall_ms"]:+.6f} | {b["cpu_ms"]-a["cpu_ms"]:+.6f} | '
                     f'{b["policy_ms"]["search"]-a["policy_ms"]["search"]:+.6f} | '
                     f'{b["policy_ms"]["refine"]-a["policy_ms"]["refine"]:+.6f} | '
                     f'{b["native_ms"]["time_qp"]-a["native_ms"]["time_qp"]:+.6f} |')
    lines += ['', 'Both supports have zero GC and zero switches. IPM work drops 48→40 in '
              'each. Native QP and refinement get faster, while unchanged selector work '
              'takes longer in the observed execution. This localizes the measured '
              'offset; it does not establish a hardware cause or imply that dual reuse '
              'mathematically increases selector work.', '',
              'For completeness, pooled statistics retain every request and are **not** '
              'used to override the per-pass gate:', '',
              '| Arm | All P50 | All P95 | All P99 | Max | First P95 | First >5 /96 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for arm, g in q['aggregate'].items():
        a = g['wall_ms']
        lines.append(f'| {arm} | {a["p50"]:.6f} | {a["p95"]:.6f} | {a["p99"]:.6f} | '
                     f'{a["max"]:.6f} | {g["first_wall_ms"]["p95"]:.6f} | {g["first_above_5"]} |')
    lines += ['', 'There are 16 measured requests above 5 ms, all preserved individually '
              'in `diagnosis.json`; none exceeds 50 or 100 ms. All 864 requests have '
              'zero GC collections. The maxima are reference 6.279801 ms '
              '(`pass_3/development_demanding_ref_gust`), compiled 6.904490 ms '
              '(`pass_4/development_demanding_ref_gust`), and dual 6.669990 ms '
              '(`pass_4/development_demanding_ref_nominal`); all are cycle zero and '
              'have no involuntary switch.', '',
              'Compiled-only is the protocol fallback after rejecting dual; this engineering '
              'run does **not** establish that compilation is faster in every order. '
              'Indeed its pooled P95 and first >5 ms count are worse than reference in '
              'this three-arm run. Those outcomes remain visible above. Subsequent '
              'independently registered confirmation and retained tests must determine '
              'the compiled candidate’s benefit, including failures, rather than inheriting '
              'a favorable performance conclusion from this gate.', '',
              '## Provenance boundary', '',
              'Verified all 129 frozen numeric/input source hashes plus the six registered '
              'engineering source hashes, the original input manifest/32 shards, and '
              'raw/registration/full-audit hashes. Archived dependency/compiler/generated '
              'library identities are retained in the execution registration; this local '
              'audit does not re-hash binaries left on the workstation.', '',
              '| Artifact | SHA-256 |', '|---|---|']
    for key in ('registration', 'raw', 'full_audit', 'protocol'):
        lines.append(f'| qp_dual {key} | `{q["hashes"][key]}` |')
    lines += ['', 'The machine-readable report contains per-pass P50/P95/P99/max, first '
              'quantiles/counts, all >5 ms requests, exact regression peers, phase/CPU/GC '
              'context, numerical maximum differences, and the independently rebuilt '
              'gate values. Measured source and data files are unchanged.', '']
    return '\n'.join(lines)


def main():
    prior = prior_regression()
    result = {'scope': 'Independent, local, read-only reconstruction; no solver execution. Engineering cohorts only.',
              'script_sha256': sha(__file__), 'prior_first_tick_primary_1': prior,
              'native_profiles': native_profiles(prior), 'qp_dual': dual_audit(),
              'interpretation_limits': [
                  'The two observed-case profiles are diagnostics, not independent holdouts.',
                  'Native phase getters/rusage and the host observer have overhead. They explain measured components, not production latency guarantees.',
                  'time_lin includes QP assembly, objective and regularization; it is not a derivative-only timer. Discrete time_sim timers are hardcoded zero.',
                  'Frequency samples are driver-reported nearby context, not actual request cycles. Their overlap does not prove or disprove frequency/cache causality.',
                  'No hardware counters were available under ordinary permissions; idle frequency cannot retrospectively explain the prior P95.',
                  'QP-dual is rejected by the prewritten latency gate despite fewer iterations; no retuning or deleting observations is permitted.',
                  'Build/dependency/library identities are archived by the execution registration; local audit verifies source/raw hashes, not remote binaries.'
              ]}
    (HERE/'diagnosis.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (HERE/'diagnosis.md').write_text(markdown(result))
    print(json.dumps({'gates': result['qp_dual']['gates'], 'candidate': result['qp_dual']['candidate'],
                      'counts': {k: {n: v[n] for n in ('hpipm_iterations', 'first_hpipm_iterations')} for k, v in result['qp_dual']['aggregate'].items()},
                      'prior_percent': prior['p95_change_percent']}, indent=2))


if __name__ == '__main__':
    main()
