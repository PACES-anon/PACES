"""Two-stage GPU diagnostic: freeze CPU lower inputs, then benchmark in isolation.

Capture never invokes CUDA. Benchmark measures already-bound lower evaluators,
not complete planning latency. Native model binding remains outside every arm's
matched call boundary. GPU admission/packing/transfers/two kernels/sync are in.
"""
import argparse
from collections import defaultdict
import ctypes as ct
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns
import numpy as np
from experiments.onboard_three_arm import replay as baseline
from experiments.agx_restore_p95_20261122 import replay as accepted_closure
from experiments.strict_latency.interval_bounds import IntervalBounds,FIELDS,_pointer
from experiments.strict_runtime.certificate import PairedBounds
from experiments.nonlinear_screen.bounds import LocalQuadraticModel

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ARMS=('accepted_cpu','arm_cpu','cuda_copy','cuda_resident')
WILLIAMS=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def source_manifest():
    frozen=accepted_closure.source_manifest()
    return frozen|{str(p.relative_to(ROOT)):sha(p) for p in list(HERE.glob('*.py'))+list(HERE.glob('*.cu'))}
def check_host():
    if platform.system()!='Linux' or platform.machine()!='aarch64' or os.sched_getaffinity(0)!={4} or not gc.isenabled():
        raise RuntimeError('Require AGX ARM64, CPU4 and ordinary GC')


class CaptureWorker(baseline.Worker):
    def __init__(self,spec,config,generated,hop,runtimes,destination):
        self.arm='paces'
        generated.mkdir(parents=True,exist_ok=False)
        self.log=(generated/'worker.log').open('w')
        env=os.environ.copy()|spec['env']
        env.update(DISPATCH_WORKER_RUNTIMES=str(runtimes.resolve()),
                   PYTHONPATH=str(ROOT)+os.pathsep+env.get('PYTHONPATH',''),
                   PACES_CUDA_CAPTURE=str(destination.resolve()),
                   OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        self.process=subprocess.Popen([spec['python'],'-B','-u','-m','experiments.agx_cuda_probe_20261122.capture_worker'],
            cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        try:self.metadata=self.call(dict(action='initialize',mode='paces',config=config,
                                        generated=str(generated.resolve()),hop=str(hop.resolve())))
        except BaseException:self.close();raise


def capture(args):
    check_host()
    from experiments.onboard_hover_replay import runtime
    from experiments.certificate_closed_loop.audit import compare
    if args.out.exists() or args.generated.exists():raise FileExistsError('Fresh capture output/generated required')
    sources=source_manifest(); samples,historical,inputs=baseline.archive()
    reference=read(args.reference/'registration.json')
    if reference['inputs']!=inputs or reference['config']!=historical['provenance']['config']:
        raise ValueError('Reference has different inputs/configuration')
    with gzip.open(args.reference/'pairs-000.jsonl.gz','rt') as stream:
        expected={row['fixture']:row for row in map(json.loads,stream)}
    if set(expected)!=set(range(144)):raise ValueError('Missing reference fixtures')
    args.out.mkdir(parents=True)
    native=runtime.runtime_provenance(args.runtimes)
    client=CaptureWorker(native['specification']['current'],historical['provenance']['config'],
                         args.generated,args.hop,args.runtimes,args.out/'capture')
    write(args.out/'setup.json',client.metadata)
    rows=[]; checks=[]
    try:
        with gzip.open(args.out/'planner-outputs.jsonl.gz','xt',compresslevel=3) as stream:
            for i,sample in enumerate(samples):
                record=client.request(sample)['record']
                full=expected[i]['outputs']['full']; fixed=expected[i]['outputs']['fixed_refined']
                check=baseline.inspect_pair({'full':full,'paces':record,'fixed_refined':fixed},sample,historical['provenance']['config'])
                equality=compare(full,record)
                item=dict(fixture=i,input_sha256=sample['input_sha256'],output=record,checks=check['checks'],bitwise=equality['bitwise'])
                stream.write(json.dumps(item,allow_nan=False,separators=(',',':'))+'\n')
                rows.append(dict(fixture=i,input_sha256=sample['input_sha256'],cycle=sample['cycle'],
                                 cohort='first' if sample['previous_controls'] is None else 'history_restored'))
                checks.append(check['passed'] and equality['bitwise'])
                if not checks[-1]:raise AssertionError(('Captured planner output/audit differs',i,check['checks']))
                if (i+1)%24==0:print(f'Captured and audited {i+1}/144 planners',flush=True)
    finally:
        write(args.out/'closed.json',client.close())
    captured=read(args.out/'capture/capture.json')
    if not captured['passed'] or len(captured['requests'])!=144 or len(checks)!=144 or not all(checks):
        raise AssertionError('Capture incomplete')
    if sources!=source_manifest():raise AssertionError('Sources changed during capture')
    record=dict(passed=True,role='CPU-only lower capture; diagnostic planner clocks excluded',
        records=rows,planner_complete_bitwise_matches=sum(checks),captured_lower_calls=len(captured['calls']),
        previous_endpoint_lower_calls=344,capture_count_matches_previous=len(captured['calls'])==344,
        sources=sources,inputs=inputs,config=historical['provenance']['config'],
        reference_registration_sha256=sha(args.reference/'registration.json'),
        capture_json_sha256=sha(args.out/'capture/capture.json'),arrays_sha256=captured['arrays_sha256'],
        planner_outputs_sha256=sha(args.out/'planner-outputs.jsonl.gz'))
    write(args.out/'completion.json',record)
    print(json.dumps({k:record[k] for k in ('passed','planner_complete_bitwise_matches','captured_lower_calls','capture_count_matches_previous')}),flush=True)


def cpu_call(bound,witness,h):
    start=perf_counter_ns()
    values=np.ascontiguousarray(witness,dtype=np.float64)
    out=np.empty(2,dtype=np.float64)
    status=bound._functions['lower'](h,*bound._fixed_args,_pointer(values),_pointer(out))
    finish=perf_counter_ns()
    return dict(status=int(status),endpoints_hex=out.tobytes().hex(),wall_ns=finish-start,
                path='native_cpu',model_uploaded=False,device_events=False)


def stats(rows):
    values=np.array([r['wall_ns']/1e3 for r in rows])
    return dict(count=len(rows),P50_us=float(np.quantile(values,.5)),P95_us=float(np.quantile(values,.95)),
                mean_us=float(values.mean()),max_us=float(values.max()))


def benchmark(args):
    check_host()
    if args.out.exists() or args.generated.exists():raise FileExistsError('Fresh benchmark destinations required')
    capture_root=args.capture
    completed=read(capture_root/'completion.json'); captured=read(capture_root/'capture/capture.json')
    if not completed['passed'] or completed['planner_complete_bitwise_matches']!=144:
        raise ValueError('All 144 captured planner outputs must pass before CUDA work')
    if sha(capture_root/'capture/capture.json')!=completed['capture_json_sha256'] or sha(capture_root/'capture/arrays.npz')!=completed['arrays_sha256']:
        raise ValueError('Capture checksum differs')
    frozen=accepted_closure.source_manifest()
    if any(completed['sources'].get(k)!=v for k,v in frozen.items()):raise ValueError('Frozen CPU closure changed')
    sources=source_manifest()
    args.out.mkdir(parents=True);args.generated.mkdir(parents=True)
    from .cuda_driver import Driver
    from .lower_transport import LowerTransport
    from . import qualify
    from experiments.agx_restore_p95_20261122 import kernels
    scalar=IntervalBounds(args.generated/'scalar',variant='neighbors')
    paired=PairedBounds(scalar,args.generated/'paired')
    library,arm_function,arm_metadata=kernels.compile_lower(paired,args.generated/'arm')
    driver=Driver()
    try:
        functions,compilation=driver.compile(HERE/'lower.cu',['paces_cuda_lower_terms','paces_cuda_lower_fold'])
        qualification=qualify.run(driver,functions,scalar,paired,library,args.generated/'qualification')
        write(args.out/'qualification.json',qualification)
        if qualification.get('passed') is not True:raise AssertionError('CUDA endpoint qualification failed')
        write(args.out/'setup.json',dict(driver=driver.metadata,compilation=compilation,arm=arm_metadata,
            sources=sources,capture_completion_sha256=sha(capture_root/'completion.json'),
            scope='Already-bound lower evaluators only; no complete planner latency or new online binding timing',
            gpu_runtime_state='Synthetic qualification precedes primary timing; initialized GPU, not process-cold or first GPU invocation',
            capture_planner_cpu_only=True,gpu_complete_planner_audit=False))
        copy=LowerTransport(driver,functions,scalar,library.paces_restore_lower_supported,paired.function)
        resident=LowerTransport(driver,functions,scalar,library.paces_restore_lower_supported,paired.function)
        archive=np.load(capture_root/'capture/arrays.npz',allow_pickle=False)
        models={row['index']:LocalQuadraticModel(**{f:archive[f"m{row['index']}_{f}"] for f in FIELDS},price=row['price']) for row in captured['models']}
        bound={i:paired.bind(m) for i,m in models.items()}
        arm_bound={i:paired.bind(m) for i,m in models.items()}
        for value in arm_bound.values():value._functions['lower']=arm_function
        by_fixture=defaultdict(list)
        for call in captured['calls']:by_fixture[call['fixture']].append(call)
        rows=[]
        with (args.out/'calls.jsonl').open('x') as stream:
            for repeat in range(4):
                fixtures=range(144) if repeat%2==0 else reversed(range(144))
                for fixture in fixtures:
                    copy.begin_request((repeat,fixture));resident.begin_request((repeat,fixture))
                    try:
                        for call in by_fixture[fixture]:
                            index=call['index'];witness=archive[f'w{index}'];h=call['h'];b=bound[call['model']]
                            order=[ARMS[j] for j in WILLIAMS[(repeat+index)%4]]; group={}
                            for arm in order:
                                if arm=='accepted_cpu':measurement=cpu_call(b,witness,h)
                                elif arm=='arm_cpu':measurement=cpu_call(arm_bound[call['model']],witness,h)
                                else:measurement=(resident if arm=='cuda_resident' else copy).evaluate(b,witness,h,resident=arm=='cuda_resident')
                                row=dict(repeat=repeat,fixture=fixture,call=index,h=h,arm=arm,order=order,
                                         cohort=completed['records'][fixture]['cohort'],cycle=completed['records'][fixture]['cycle'],**measurement)
                                group[arm]=row;rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n')
                            identities={(r['status'],r['endpoints_hex']) for r in group.values()}
                            expected=call['expected']
                            if len(identities)!=1 or not expected['usable'] or group['accepted_cpu']['status']!=0 or group['accepted_cpu']['endpoints_hex']!=np.array([expected['lower'],expected['upper']],dtype=np.float64).tobytes().hex():
                                raise AssertionError(('Lower endpoint mismatch',repeat,fixture,index,group,expected))
                    finally:copy.end_request();resident.end_request()
                print(f'Completed standalone lower pass {repeat+1}/4',flush=True)
        # Device event spans are diagnostic-only, collected after primary walls.
        events=[]
        for fixture in range(144):
            resident.begin_request(('device_events',fixture))
            try:
                for call in by_fixture[fixture]:
                    row=resident.evaluate(bound[call['model']],archive[f"w{call['index']}"],call['h'],resident=True,device_events=True)
                    events.append(dict(fixture=fixture,call=call['index'],h=call['h'],**row))
                    expected=call['expected']
                    if row['status']!=0 or row['endpoints_hex']!=np.array([expected['lower'],expected['upper']],dtype=np.float64).tobytes().hex():
                        raise AssertionError('Device diagnostic endpoint differs')
            finally:resident.end_request()
        write(args.out/'device-events.json',events)
        aggregate=[dict(arm=arm,cohort=cohort,**stats([r for r in rows if r['arm']==arm and r['cohort']==cohort])) for arm in ARMS for cohort in ('first','history_restored')]
        totals=defaultdict(int)
        for row in rows:totals[(row['repeat'],row['fixture'],row['arm'])]+=row['wall_ns']
        per_request=[dict(repeat=p,fixture=f,arm=a,cohort=completed['records'][f]['cohort'],wall_ns=t) for (p,f,a),t in totals.items()]
        request_aggregate=[dict(arm=a,cohort=c,**stats([r for r in per_request if r['arm']==a and r['cohort']==c])) for a in ARMS for c in ('first','history_restored')]
        zero_inclusive=[dict(repeat=p,fixture=f,arm=a,cohort=completed['records'][f]['cohort'],
                             wall_ns=totals.get((p,f,a),0)) for p in range(4) for f in range(144) for a in ARMS]
        zero_aggregate=[dict(arm=a,cohort=c,**stats([r for r in zero_inclusive if r['arm']==a and r['cohort']==c]))
                        for a in ARMS for c in ('first','history_restored')]
        census={c:dict(total_fixtures=sum(r['cohort']==c for r in completed['records']),
                       fixtures_with_lower=sum(bool(by_fixture[i]) and completed['records'][i]['cohort']==c for i in range(144)),
                       captured_calls=sum(len(by_fixture[i]) for i in range(144) if completed['records'][i]['cohort']==c))
                for c in ('first','history_restored')}
        if sources!=source_manifest():raise AssertionError('Diagnostic sources changed during measurement')
        result=dict(passed=True,role='standalone lower evaluator diagnostic; not planner latency',
            fixtures=144,captured_calls=len(captured['calls']),repeats=4,primary_measurements=len(rows),
            endpoint_matches=len(captured['calls'])*4,aggregate=aggregate,request_lower_totals=request_aggregate,
            request_lower_totals_scope='Only fixtures with at least one captured lower evaluation; not all 144 planner requests',
            fixture_census=census,zero_inclusive_request_lower_totals=zero_aggregate,
            zero_inclusive_scope='Sum of lower evaluations with zero for floor-only requests; never whole planner latency',
            gpu_runtime_state='Synthetically qualified before primary timing; no process-cold or first GPU invocation claim',
            capture_planner_cpu_only=True,gpu_complete_planner_audit=False,
            per_request_lower_totals=per_request,sources=sources,
            capture_count_matches_previous=completed['capture_count_matches_previous'],
            qualification_sha256=sha(args.out/'qualification.json'),calls_sha256=sha(args.out/'calls.jsonl'),
            timing_scope='All arms start after equal model binding; GPU includes guard/pack/upload/two launches/download/sync; resident model cleared each request; no 144-request batch')
        write(args.out/'summary.json',result)
        print(json.dumps(dict(passed=True,aggregate=aggregate,request_lower_totals=request_aggregate)),flush=True)
    finally:driver.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('capture','benchmark'))
    for name in ('out','generated','runtimes','hop','reference','capture'):parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    required=('out','generated','runtimes','hop','reference') if args.action=='capture' else ('out','generated','capture')
    if any(getattr(args,n) is None for n in required):parser.error('Missing required arguments: '+', '.join(required))
    (capture if args.action=='capture' else benchmark)(args)


if __name__=='__main__':main()
