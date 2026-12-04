"""Independent offline GPU-probe evidence audit; never initializes CUDA."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = HERE.parent / 'raw'
CAP = RAW / 'cuda-probe-capture-01/results'
BENCH = RAW / 'cuda-probe-benchmark-01/results'
CPU = ROOT / 'experiments/agx_arm_cert_20261122/raw/formal/results'
ARMS = ('accepted_cpu', 'arm_cpu', 'cuda_copy', 'cuda_resident')
FIELDS = ('T', 'J', 'common_rollout_J', 'local_QP_J', 'verified_local_QP_upper',
          'solver_nominal_J', 'queue', 'raw_queue', 'raw_controls', 'states',
          'nominal_states', 'residuals', 'initial_controls', 'initial_refinement_costates')


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def require(value, message):
    if not value: raise AssertionError(message)
def lines(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return [json.loads(line) for line in f]
def binary(value):
    if value is None: return None
    if isinstance(value, list): return (len(value), tuple(binary(x) for x in value))
    require(isinstance(value, (int, float)) and math.isfinite(value), 'Nonfinite decision')
    return struct.pack('<d', value)
def quantile(values, probability):
    values = sorted(values)
    rank = (len(values) - 1) * probability
    index = math.floor(rank)
    fraction = rank - index
    return values[index] + fraction * (values[min(index + 1, len(values) - 1)] - values[index])
def stats(values):
    return dict(count=len(values), P50_us=quantile(values, .5), P95_us=quantile(values, .95),
                mean_us=math.fsum(values)/len(values), max_us=max(values))
def equal_stats(actual, expected):
    for key, value in actual.items():
        require(abs(expected[key]-value) < 1e-8, ('Statistic differs', key, value, expected[key]))


def main():
    receipt = read(HERE/'receipt.json')
    manifest_path = RAW/'cuda-probe-evidence-01-manifest.json'
    require(sha(manifest_path) == receipt['manifest_sha256'], 'Manifest hash')
    manifest = read(manifest_path)
    for rel, entry in manifest.items():
        path = RAW/rel
        require(path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256'], rel)
    capture, completed = read(CAP/'capture/capture.json'), read(CAP/'completion.json')
    summary, qualification, setup = (read(BENCH/name) for name in ('summary.json','qualification.json','setup.json'))
    result = read(HERE/'results.json')
    require(completed['passed'] and capture['passed'] and summary['passed'] and result['passed'], 'Completion')
    require(completed['capture_json_sha256'] == sha(CAP/'capture/capture.json'), 'Capture binding')
    require(completed['arrays_sha256'] == capture['arrays_sha256'] == sha(CAP/'capture/arrays.npz'), 'Arrays binding')
    require(completed['planner_outputs_sha256'] == sha(CAP/'planner-outputs.jsonl.gz'), 'Planner binding')
    require(completed['reference_registration_sha256'] == sha(CPU/'registration.json'), 'CPU reference binding')
    require(setup['capture_completion_sha256'] == sha(CAP/'completion.json'), 'Benchmark capture binding')
    require(summary['calls_sha256'] == sha(BENCH/'calls.jsonl') and summary['qualification_sha256'] == sha(BENCH/'qualification.json'), 'Benchmark binding')
    original = {x['fixture']: x['outputs']['full'] for x in lines(CPU/'pairs-000.jsonl.gz')}
    inputs = read(CPU/'inputs.json')
    planners = lines(CAP/'planner-outputs.jsonl.gz')
    require(len(planners) == 144 and [x['fixture'] for x in planners] == list(range(144)), 'Capture fixture census')
    for row in planners:
        i = row['fixture']
        require(row['input_sha256'] == inputs[i]['input_sha256'] == completed['records'][i]['input_sha256'], 'Input identity')
        require(row['bitwise'] is True and row['checks'] and all(v is True for v in row['checks'].values()), 'Original audit receipt')
        for field in FIELDS:
            require(field in row['output'] and field in original[i], ('Missing decision field', i, field))
            require(binary(row['output'][field]) == binary(original[i][field]), ('Full capture identity', i, field))
    require(completed['planner_complete_bitwise_matches'] == result['CPU_planner_bitwise_matches'] == 144, 'CPU match census')
    calls = capture['calls']
    require(len(calls) == result['captured_calls'] == 344 and [x['index'] for x in calls] == list(range(344)), 'Call census')
    qrows = qualification['cases']
    require(qualification['passed'] and qualification['environment_restored'], 'Qualification status')
    require(len(qrows) == qualification['evaluation_count'] == result['qualification_evaluations'] == 108, 'Qualification evaluations')
    special = ('resident_variable_prefix', 'new_request_same_descriptor', 'new_request_changed_witness')
    corpus = [q for q in qrows if q['case'] not in special and not q['case'].startswith('environment_')]
    require(len(corpus) == qualification['case_count'] == result['qualification_cases'] == 92, 'Synthetic case census')
    for q in qrows:
        require(q['match'] and q['endpoints_hex'] == q['candidate_endpoints_hex'], 'Qualification endpoint')
        require(q['path'] == ('cuda' if q['admitted'] else 'original_cpu_fallback'), 'Qualification routing')
    paths = Counter(q['path'] for q in qrows)
    require(paths['cuda'] == qualification['cuda_evaluations'] and paths['original_cpu_fallback'] == qualification['fallback_evaluations'], 'Qualification paths')
    rows = lines(BENCH/'calls.jsonl')
    grouped = defaultdict(list)
    for row in rows: grouped[row['repeat'], row['call']].append(row)
    require(len(rows) == 5504 and set(grouped) == {(p,i) for p in range(4) for i in range(344)}, 'Primary group census')
    require(len(grouped) == summary['endpoint_matches'] == result['endpoint_groups_verified'] == 1376, 'Endpoint groups')
    for (p,i), group in grouped.items():
        require(Counter(x['arm'] for x in group) == Counter(ARMS), 'Four distinct arms')
        require(len({(x['status'],x['endpoints_hex']) for x in group}) == 1 and all(x['status'] == 0 for x in group), 'Group endpoint agreement')
        expected = calls[i]['expected']
        require(expected['usable'] and group[0]['endpoints_hex'] == struct.pack('<dd',expected['lower'],expected['upper']).hex(), 'Captured endpoint agreement')
        require([x['arm'] for x in group] == group[0]['order'], 'Recorded order')
        for row in group:
            require(row['fixture'] == calls[i]['fixture'] and row['h'] == calls[i]['h'], 'Call identity')
            require(row['cohort'] == completed['records'][row['fixture']]['cohort'], 'Cohort identity')
    per_call=[]
    for arm in ARMS:
        for cohort in ('first','history_restored'):
            subset = [x for x in rows if x['arm'] == arm and x['cohort'] == cohort]
            stat = stats([x['wall_ns']/1000 for x in subset])
            for saved in (summary['aggregate'],result['per_call']):
                equal_stats(stat,next(x for x in saved if x['arm'] == arm and x['cohort'] == cohort))
            per_call.append(dict(arm=arm,cohort=cohort,**stat))
    totals=defaultdict(int)
    for row in rows: totals[row['repeat'],row['fixture'],row['arm']] += row['wall_ns']
    for arm in ARMS:
        for cohort in ('first','history_restored'):
            values=[t/1000 for (p,i,a),t in totals.items() if a==arm and completed['records'][i]['cohort']==cohort]
            equal_stats(stats(values),next(x for x in result['request_lower_totals'] if x['arm']==arm and x['cohort']==cohort))
    census={}
    for cohort in ('first','history_restored'):
        fixtures={x['fixture'] for x in calls if completed['records'][x['fixture']]['cohort']==cohort}
        census[cohort]=dict(total_fixtures=sum(x['cohort']==cohort for x in completed['records']),
                           fixtures_with_lower=len(fixtures),captured_calls=sum(x['fixture'] in fixtures for x in calls))
    require(census == summary['fixture_census'] == result['fixture_census'],'Fixture/call census')
    require(setup['capture_planner_cpu_only'] and setup['gpu_complete_planner_audit'] is False,'Planner scope')
    payload=dict(passed=True,role='Independent offline audit, no solver or GPU executed',
        verified_payload_files=len(manifest),CPU_planner_fields=list(FIELDS),CPU_planner_full_matches=144,
        captured_calls=len(calls),endpoint_groups=len(grouped),qualification_cases=len(corpus),
        qualification_evaluations=len(qrows),qualification_paths=dict(paths),per_call=per_call,fixture_census=census,
        primary_results_sha256=sha(HERE/'results.json'),manifest_sha256=sha(manifest_path),
        limits='CPU complete decisions and original audit receipts checked against archived Full; GPU only returns lower endpoints. Statistical values recomputed independently with linear interpolation; no full GPU planner audit or latency inference.')
    (HERE/'results_review.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload,indent=2))


if __name__=='__main__': main()
