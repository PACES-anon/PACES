"""Separate post-primary event diagnosis; does not modify numerical sources."""
import argparse
import ctypes as ct
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from experiments.agx_cuda_probe_20261122.acquire import (
    read, write, sha, source_manifest, check_host, HERE, FIELDS,
    IntervalBounds, PairedBounds, LocalQuadraticModel)
from experiments.agx_cuda_probe_20261122.cuda_driver import Driver
from experiments.agx_cuda_probe_20261122.lower_transport import LowerTransport
from experiments.agx_restore_p95_20261122 import kernels


def gpu_frequency():
    result = {'monotonic_ns': perf_counter_ns(), 'devices': {}, 'errors': {}}
    for path in Path('/sys/class/devfreq').glob('*'):
        if 'gpu' not in str(path.resolve()).lower():
            continue
        row = {}
        for name in ('name', 'cur_freq', 'min_freq', 'max_freq', 'governor', 'available_frequencies'):
            try:
                row[name] = (path / name).read_text().strip()
            except OSError as error:
                result['errors'][str(path / name)] = repr(error)
        result['devices'][str(path)] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture', 'primary', 'out', 'generated'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    check_host()
    if args.out.exists() or args.generated.exists():
        raise FileExistsError('Fresh split diagnostic paths required')
    completed = read(args.capture / 'completion.json')
    captured = read(args.capture / 'capture/capture.json')
    primary = read(args.primary / 'summary.json')
    sources = source_manifest()
    assert sources == primary['sources'] and primary['passed']
    assert completed['passed'] and completed['planner_complete_bitwise_matches'] == 144
    assert sha(args.capture / 'capture/capture.json') == completed['capture_json_sha256']
    assert sha(args.capture / 'capture/arrays.npz') == completed['arrays_sha256']
    self_hash = sha(Path(__file__))
    args.out.mkdir(parents=True)
    args.generated.mkdir(parents=True)
    scalar = IntervalBounds(args.generated / 'scalar', variant='neighbors')
    paired = PairedBounds(scalar, args.generated / 'paired')
    library, _, arm_metadata = kernels.compile_lower(paired, args.generated / 'arm')
    driver = Driver()
    try:
        functions, compilation = driver.compile(HERE / 'lower.cu', ['paces_cuda_lower_terms', 'paces_cuda_lower_fold'])
        transport = LowerTransport(driver, functions, scalar, library.paces_restore_lower_supported, paired.function)
        archive = np.load(args.capture / 'capture/arrays.npz', allow_pickle=False)
        models = {row['index']: LocalQuadraticModel(**{
            f: archive[f"m{row['index']}_{f}"] for f in FIELDS}, price=row['price']) for row in captured['models']}
        bound = {key: paired.bind(model) for key, model in models.items()}
        snapshots = [gpu_frequency()]
        first = captured['calls'][0]
        transport.begin_request('separate-diagnostic-warmup')
        warmup = transport.evaluate(bound[first['model']], archive[f"w{first['index']}"], first['h'], resident=True)
        transport.end_request()
        expected_hex = lambda call: np.asarray([call['expected']['lower'], call['expected']['upper']], dtype=np.float64).tobytes().hex()
        assert warmup['status'] == 0 and warmup['endpoints_hex'] == expected_hex(first)
        events = [driver.event() for _ in range(3)]
        original_launch = driver.launch
        launch_count = [0]

        def launch(function, parameters, grid, block):
            index = launch_count[0]
            assert index in (0, 1)
            expected = functions['paces_cuda_lower_terms' if index == 0 else 'paces_cuda_lower_fold']
            assert function.value == expected.value
            if index == 0:
                driver.check(driver.cuda.cuEventRecord(events[0], None), 'split event start')
            original_launch(function, parameters, grid, block)
            driver.check(driver.cuda.cuEventRecord(events[index + 1], None), 'split event boundary')
            launch_count[0] += 1

        def elapsed(i, j):
            value = ct.c_float()
            driver.check(driver.cuda.cuEventElapsedTime(ct.byref(value), events[i], events[j]), 'split elapsed')
            return value.value * 1000

        driver.launch = launch
        write(args.out / 'setup.json', dict(driver=driver.metadata, compilation=compilation, arm=arm_metadata,
            sources=sources, split_source_sha256=self_hash, primary_summary_sha256=sha(args.primary / 'summary.json'),
            scope='Separate post-primary diagnostic, one warmup; event spans include stream submission gaps; no planner claim'))
        rows = []
        snapshots.append(gpu_frequency())
        fixture = None
        try:
            with (args.out / 'calls.jsonl').open('x') as stream:
                for call in captured['calls']:
                    if call['fixture'] != fixture:
                        if fixture is not None:
                            transport.end_request()
                        fixture = call['fixture']
                        transport.begin_request(('split-diagnostic', fixture))
                    launch_count[0] = 0
                    result = transport.evaluate(bound[call['model']], archive[f"w{call['index']}"], call['h'], resident=True)
                    assert result['status'] == 0 and result['endpoints_hex'] == expected_hex(call)
                    assert launch_count[0] == 2
                    row = dict(call=call['index'], fixture=fixture, h=call['h'],
                        cohort=completed['records'][fixture]['cohort'], terms_us=elapsed(0, 1),
                        fold_us=elapsed(1, 2), combined_us=elapsed(0, 2),
                        endpoint_exact=True, diagnostic_wall_ns=result['wall_ns'])
                    rows.append(row)
                    stream.write(__import__('json').dumps(row) + '\n')
                    if len(rows) % 64 == 0:
                        snapshots.append(gpu_frequency())
        finally:
            if fixture is not None:
                transport.end_request()
        snapshots.append(gpu_frequency())
        write(args.out / 'gpu-frequency.json', dict(scope='Only this separate split run; cannot describe earlier primary clocks', snapshots=snapshots))
        assert sources == source_manifest() and sha(Path(__file__)) == self_hash
        aggregate = {}
        for cohort in ('first', 'history_restored'):
            selected = [row for row in rows if row['cohort'] == cohort]
            aggregate[cohort] = {field: dict(P50_us=float(np.median([r[field] for r in selected])),
                P95_us=float(np.quantile([r[field] for r in selected], .95))) for field in ('terms_us', 'fold_us', 'combined_us')}
        result = dict(passed=True, endpoint_matches=len(rows), aggregate=aggregate,
            calls_sha256=sha(args.out / 'calls.jsonl'), split_source_sha256=self_hash,
            warmup=warmup, scope='Post-primary event decomposition only; numerical sources unchanged; not a speedup comparison',
            gpu_frequency_scope='Separate run only, no retrospective primary frequency claim')
        write(args.out / 'summary.json', result)
        print(__import__('json').dumps(result), flush=True)
    finally:
        driver.close()


if __name__ == '__main__':
    main()
