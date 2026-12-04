"""Recheck preserved GPU diagnostic evidence and summarize lower-only costs."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / 'raw'


def read(path):
    return json.loads(path.read_text())


def distribution(values):
    x = np.asarray(values, dtype=np.float64)
    return dict(count=len(x), P50_us=float(np.quantile(x, .5)),
                P95_us=float(np.quantile(x, .95)), mean_us=float(x.mean()),
                max_us=float(x.max()))


def main():
    receipt = read(HERE / 'receipt.json')
    manifest_path = RAW / 'cuda-probe-evidence-01-manifest.json'
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == receipt['manifest_sha256']
    manifest = read(manifest_path)
    for rel, entry in manifest.items():
        path = RAW / rel
        assert path.stat().st_size == entry['bytes'], rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], rel
    capture = RAW / 'cuda-probe-capture-01'
    bench = RAW / 'cuda-probe-benchmark-01'
    assert (capture / 'exit-code.txt').read_text().strip() == '0'
    assert (bench / 'exit-code.txt').read_text().strip() == '0'
    completion = read(capture / 'results/completion.json')
    captured = read(capture / 'results/capture/capture.json')
    captured_calls = {row['index']: row for row in captured['calls']}
    with gzip.open(capture / 'results/planner-outputs.jsonl.gz', 'rt') as stream:
        planners = [json.loads(line) for line in stream]
    assert len(planners) == 144 and all(row['bitwise'] for row in planners)
    assert completion['passed'] and completion['planner_complete_bitwise_matches'] == 144
    rows = [json.loads(line) for line in (bench / 'results/calls.jsonl').read_text().splitlines()]
    groups = defaultdict(list)
    for row in rows:
        groups[row['repeat'], row['call']].append(row)
    for group in groups.values():
        assert len(group) == 4
        assert len({(row['status'], row['endpoints_hex']) for row in group}) == 1
        assert all(row['status'] == 0 for row in group)
        expected = captured_calls[group[0]['call']]['expected']
        assert group[0]['endpoints_hex'] == np.asarray([expected['lower'], expected['upper']], dtype=np.float64).tobytes().hex()
    summary = read(bench / 'results/summary.json')
    assert summary['passed'] and len(groups) == 344 * 4 and len(rows) == 344 * 4 * 4
    qualification = read(bench / 'results/qualification.json')
    assert qualification['passed'] and qualification['environment_restored']
    assert qualification['case_count'] == 92 and qualification['evaluation_count'] == 108
    fields = ('guard_ns', 'packing_ns', 'upload_ns', 'launch_api_ns', 'download_sync_ns')
    components = {}
    for arm in ('cuda_copy', 'cuda_resident'):
        for cohort in ('first', 'history_restored'):
            subset = [r for r in rows if r['arm'] == arm and r['cohort'] == cohort]
            assert all(sum(row[f] for f in fields) == row['wall_ns'] for row in subset)
            components[f'{arm}/{cohort}'] = {
                f: distribution([r[f] / 1000 for r in subset]) for f in fields}
            components[f'{arm}/{cohort}']['download_sync_fraction_of_total_wall'] = (
                sum(r['download_sync_ns'] for r in subset) / sum(r['wall_ns'] for r in subset))
    events = read(bench / 'results/device-events.json')
    event_stats = {}
    for cohort in ('first', 'history_restored'):
        subset = [r for r in events if completion['records'][r['fixture']]['cohort'] == cohort]
        event_stats[cohort] = distribution([r['device_kernel_ms'] * 1000 for r in subset])
    split_manifest_path = RAW / 'cuda-probe-split-evidence-01-manifest.json'
    assert hashlib.sha256(split_manifest_path.read_bytes()).hexdigest() == receipt['split']['manifest_sha256']
    split_manifest = read(split_manifest_path)
    for rel, entry in split_manifest.items():
        path = RAW / rel
        assert path.stat().st_size == entry['bytes']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']
    split = RAW / 'cuda-probe-split-01'
    assert (split / 'exit-code.txt').read_text().strip() == '0'
    split_summary = read(split / 'results/summary.json')
    split_rows = [json.loads(line) for line in (split / 'results/calls.jsonl').read_text().splitlines()]
    assert split_summary['passed'] and split_summary['endpoint_matches'] == len(split_rows) == 344
    assert all(row['endpoint_exact'] for row in split_rows)
    split_by_h = {str(h): {field: distribution([row[field] for row in split_rows if row['h'] == h])
                  for field in ('terms_us', 'fold_us', 'combined_us')}
                  for h in sorted({row['h'] for row in split_rows})}
    result = dict(passed=True, role='post-hoc lower-evaluator diagnostic; not planner latency',
        verified_payload_files=len(manifest), CPU_planner_bitwise_matches=144,
        captured_calls=344, endpoint_groups_verified=len(groups),
        qualification_cases=92, qualification_evaluations=108,
        fixture_census=summary['fixture_census'], per_call=summary['aggregate'],
        request_lower_totals=summary['request_lower_totals'],
        request_lower_totals_scope=summary['request_lower_totals_scope'],
        components=components, separate_device_event_span=event_stats,
        device_event_scope='Two kernel event span collected after primary measurements; not an additive decomposition of primary wall',
        split_device_event=split_summary['aggregate'], split_device_event_by_h=split_by_h,
        split_payload_files_verified=len(split_manifest),
        split_scope='Additional isolated run; three stream events include enqueue gaps; frequency snapshots are not retrospective primary frequency measurements',
        limits=['already-bound models; no full planner GPU integration',
                'qualification prewarmed the runtime; no process-cold measurements',
                'GPU clock trace was not collected; background desktop processes remained running',
                'component quantiles are not additive',
                '49 history fixtures had no lower calls; active-only request sums exclude them'])
    (HERE / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('passed', 'verified_payload_files', 'captured_calls', 'endpoint_groups_verified')}))


if __name__ == '__main__':
    main()
