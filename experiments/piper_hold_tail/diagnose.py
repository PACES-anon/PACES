"""Attribute fresh PiPER intervals on Linux and replay each recorded historical incident."""
import argparse
from contextlib import ExitStack
import gc
import gzip
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter_ns as wall, thread_time_ns as cpu
from unittest.mock import patch

import numpy as np

from experiments.piper_gate import interleaved as inter
from experiments.piper_screening import gated
from experiments.piper_screening.benchmark_env import resources
from experiments.piper_transfer import delayed as loop, planner, screening
from experiments.piper_transfer.run import ROOT, digest, save_json

STAGES = ('other', 'observation_and_reference', 'gate', 'prepare', 'discretize', 'prediction',
          'canonical_qp', 'prefix_witness', 'valid_upper', 'queue_validation', 'gc')
INCIDENTS = (('r03-50-gated', 3550), ('r04-50-gated', 3640))


def cpu_counters():
    result = {}
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _, controllers, relative = line.split(':', 2)
        if controllers:
            continue
        base = Path('/sys/fs/cgroup')
        leaf = base / relative.lstrip('/')
        for node in (leaf, *leaf.parents):
            if not node.is_relative_to(base):
                break
            stat = node / 'cpu.stat'
            limit = node / 'cpu.max'
            if stat.exists():
                result[str(node.relative_to(base))] = dict(
                    limit=limit.read_text().strip() if limit.exists() else None,
                    stats={k:int(v) for k,v in (line.split() for line in stat.read_text().splitlines())})
    return result


def tick_read():
    return wall(), cpu()


class Probe:
    def __init__(self, cap):
        self.rows = np.zeros((cap, len(STAGES), 2), dtype=np.int64)
        self.meta = np.zeros((cap, 15), dtype=np.int64)
        self.events = []
        self.current = -1
        self.count = 0
        self.stage = 0
        self.start_gc = None
        self.round = self.budget = 0
        self.methods = {m:i for i,m in enumerate(inter.paired.METHODS)}
        self.gens = [0, 0, 0]
        self.enabled = True

    def transition(self, new):
        w, c = tick_read()
        old = self.stage
        self.rows[self.current,old,0] += w-self.w
        self.rows[self.current,old,1] += c-self.c
        self.stage = new
        self.w, self.c = w,c

    def wrap(self, function, stage_name):
        new = STAGES.index(stage_name)
        def wrapped(*args, **kwargs):
            if self.current < 0:
                return function(*args, **kwargs)
            old = self.stage
            self.transition(new)
            try:
                return function(*args, **kwargs)
            finally:
                self.transition(old)
        return wrapped

    def on_gc(self, action, info):
        gen = info['generation']
        if action == 'start':
            self.gens[gen] += 1
            self.start_gc = (wall(), cpu(), self.current, self.stage)
            if self.current >= 0:
                self.transition(STAGES.index('gc'))
        elif self.start_gc is not None:
            begin, cpu_begin, row, stage = self.start_gc
            end, cpu_end = tick_read()
            if row >= 0 and row == self.current:
                self.transition(stage)
            if gen == 2 or row >= 0:
                self.events.append((begin,end,cpu_end-cpu_begin,gen,row,stage,info['collected']))
            self.start_gc = None

    def request(self, original):
        def measured(plant, tick, method, fixed_horizon, budget, solve, check_queue):
            row = self.count
            self.count += 1
            if row >= len(self.rows):
                raise RuntimeError('Diagnostic buffer full')
            # schedstat and rusage bracket the request but remain outside the original timer.
            # Linux schedstat's second column is this thread's time waiting on the run queue.
            sched0 = int(Path('/proc/thread-self/schedstat').read_text().split()[1])
            r0 = resource.getrusage(resource.RUSAGE_THREAD)
            self.w, self.c = tick_read()
            start, cpu0 = self.w,self.c
            self.stage = 0
            self.current = row
            result = original(plant,tick,method,fixed_horizon,budget,solve,self.wrap(check_queue,'queue_validation'))
            self.transition(0)
            end,cpu1 = self.w,self.c
            self.current = -1
            r1 = resource.getrusage(resource.RUSAGE_THREAD)
            sched1 = int(Path('/proc/thread-self/schedstat').read_text().split()[1])
            self.meta[row] = (self.round,budget,self.methods[method],tick,start,end,result['latency_ns'],
                              cpu1-cpu0,sched1-sched0,r1.ru_nivcsw-r0.ru_nivcsw,r1.ru_nvcsw-r0.ru_nvcsw,
                              r1.ru_minflt-r0.ru_minflt,r1.ru_majflt-r0.ru_majflt,
                              result['candidate_solves'],result['horizon'] or 0)
            return result
        return measured

    def install(self, stack):
        for mod, name, phase in ((loop,'freeze_input','observation_and_reference'),
                (gated,'effort_ratio','gate'), (screening,'_prepare','prepare'),
                (planner,'frozen_dynamics','discretize'), (planner,'_prediction','prediction'),
                (planner,'_solve_horizon','canonical_qp'), (screening,'_prefix_floor','prefix_witness'),
                (screening,'_upper','valid_upper')):
            stack.enter_context(patch.object(mod,name,self.wrap(getattr(mod,name),phase)))
        stack.enter_context(patch.object(loop,'measured_request',self.request(loop.measured_request)))
        gc.callbacks.append(self.on_gc)
        stack.callback(gc.callbacks.remove,self.on_gc)

    def save(self, folder):
        meta = self.meta[:self.count]
        spans = self.rows[:self.count]
        events = np.array(self.events,dtype=np.int64).reshape(-1,7)
        np.savez_compressed(folder/'clocks.npz', meta=meta, exclusive_stage_ns=spans, gc_events=events)
        methods = list(self.methods)
        def describe(i):
            r=meta[i]
            return dict(round=int(r[0]),method=methods[r[2]],budget_ms=int(r[1]),tick=int(r[3]),
                        service_ms=float(r[6]/1e6),thread_cpu_ms=float(r[7]/1e6),
                        runqueue_ms=float(r[8]/1e6),involuntary_switches=int(r[9]),voluntary_switches=int(r[10]),
                        minor_faults=int(r[11]),major_faults=int(r[12]),solves=int(r[13]),
                        gc_in_service=[dict(generation=int(e[3]),wall_ms=float((e[1]-e[0])/1e6),
                                            cpu_ms=float(e[2]/1e6),entered_from=STAGES[e[5]],collected=int(e[6]))
                                       for e in events if e[4]==i],
                        stage_ms={k:[round(float(x/1e6),5) for x in spans[i,j]] for j,k in enumerate(STAGES)})
        slow=np.flatnonzero(meta[:,6]>20_000_000)
        hold=np.flatnonzero((meta[:,3]>=3000)&(meta[:,2]==self.methods['gated']))
        hold_cpu=spans[hold,STAGES.index('canonical_qp'),1]/1e6
        counts={k:int(np.count_nonzero(meta[:,2]==v)) for k,v in self.methods.items()}
        report=dict(measured_requests=self.count,by_method=counts,gc_counts=self.gens,
                    gc_overlapping_requests=[int(np.count_nonzero((events[:,3]==g)&(events[:,4]>=0))) for g in range(3)],
                    slow_returns=[describe(i) for i in slow], slow_count=len(slow),
                    gated_hold_count=len(hold),gated_hold_p95_ms=float(np.percentile(meta[hold,6]/1e6,95)),
                    gated_hold_max_ms=float(meta[hold,6].max()/1e6),
                    gated_hold_qp_excluding_gc_cpu_p95_ms=float(np.percentile(hold_cpu,95)),
                    slowest_gated_hold=describe(hold[np.argmax(meta[hold,6])]),
                    bounds="Phase exclusive wall/CPU includes observer costs. Sum spans an outer envelope around original service. "
                           "Runqueue, faults and context switches sampled just outside service. GC counted as separate stage.",
                    method_id=methods,stage_order=STAGES,stage_clock_order=['wall','thread_cpu'],
                    meta_columns=['round','budget_ms','method_id','tick','outer_start_wall_ns','outer_end_wall_ns','service_ns',
                                  'outer_thread_cpu_ns','runqueue_ns','involuntary_switches','voluntary_switches',
                                  'minor_faults','major_faults','candidate_solves','horizon'],
                    gc_event_columns=['start_wall_ns','end_wall_ns','thread_cpu_ns','generation','request_row_or_minus_one',
                                      'interrupted_stage_id','collected'])
        save_json(folder/'summary.json',report)
        print('requests',self.count,'slow',[(v['method'],v['tick'],round(v['service_ms'],1),round(v['thread_cpu_ms'],1),round(v['runqueue_ms'],1),v['gc_in_service']) for v in report['slow_returns']],flush=True)


def lifecycle(probe, rounds):
    # Publish raw diagnostics after collecting. Preserve the original archival
    # workload between trials, including its GC-tracked Python physics histories.
    with TemporaryDirectory() as tmp:
        for r in range(1,rounds+1):
            probe.round=r
            for budget in (loop.BUDGETS_MS if r%2 else loop.BUDGETS_MS[::-1]):
                ctrls=inter.triplet(budget,r,gated.solve)
                for method in inter.paired.METHODS:
                    inter.store(Path(tmp)/f'r{r}-{budget}-{method}',ctrls[method])
                del ctrls
            print('finished diagnostic round',r,flush=True)


def exact(probe, source, folder, repeats):
    data=[]
    historical=[]
    for name,target in INCIDENTS:
        with TemporaryDirectory() as tmp:
            expanded=Path(tmp)/'expanded'
            inter.expand(source/name,expanded)
            records=loop.load_log(expanded)
            by_tick={r['tick']:r for r in records if r['status']!='busy'}
            # Closest launched queries on each side were frozen in the same run.
            selected=(max(t for t in by_tick if t<target),target,min(t for t in by_tick if t>target))
            with np.load(expanded/'physics.npz') as physical:
                origins=physical['source_release']
                rows=physical['queue_row']
                for tick in selected:
                    plant=loop.Plant()
                    for k in range(tick):
                        origin,row=int(origins[k]),int(rows[k])
                        torque=records[origin]['commands'][row] if origin>=0 else plant.data.qfrc_bias[plant.dof_ids]
                        plant.step(torque)
                    frozen=loop.freeze_input(plant,tick,loop.STRIDE)
                    ident=inter.input_hash(frozen)
                    orig=next(x for x in loop.load_log(source/name) if x['tick']==tick)
                    if ident!=orig['input_sha256']:
                        raise RuntimeError('Exact frozen input did not replay')
                    data.append((plant,tick,name,orig))
                    historical.append(dict(episode=name,tick=tick,is_incident=tick==target,sha256=ident,
                                           release_wall_ms=orig['latency_ns']/1e6,certificate_ms=orig['certificate_ns']/1e6,
                                           gate_ms=orig['screening']['gate_ns']/1e6,solves=orig['candidate_solves'],
                                           horizon=orig['horizon'], subsequent_busy=[x['tick'] for x in records
                                              if tick < x['tick'] < orig['ready_tick'] and x['status']=='busy']))
    # Cold/warm isolation uses the unmodified observation-to-queue code on a
    # frozen plant snapshot. Rotate six positions across rounds.
    for j in range(repeats):
        probe.round=j+1
        for plant,tick,name,ref in data[j%len(data):]+data[:j%len(data)]:
            rec=loop.measured_request(
                    plant,tick,'gated',None,50,lambda m,x,**kw:gated.solve(x),inter.check_queue)
            if (rec['horizon']!=ref['horizon'] or rec['objective']!=ref['objective']
                or np.asarray(rec['commands'],dtype='<f8').tobytes()!=np.asarray(ref['commands'],dtype='<f8').tobytes()):
                raise RuntimeError('Exact replay changed the winning plan')
    save_json(folder/'historical.json',historical)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['lifecycle','exact'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cpu',type=int,default=23)
    parser.add_argument('--rounds',type=int,default=6)
    parser.add_argument('--repeats',type=int,default=64)
    parser.add_argument('--archive',type=Path,default=ROOT/'experiments/piper_gate/data/interleaved')
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    env=resources(a.cpu)
    before=cpu_counters()
    probe=Probe(a.rounds*2400 if a.mode=='lifecycle' else a.repeats*6)
    with ExitStack() as stack:
        probe.install(stack)
        if a.mode=='lifecycle':
            lifecycle(probe,a.rounds)
        else:
            exact(probe,a.archive,a.out,a.repeats)
    probe.save(a.out)
    save_json(a.out/'protocol.json',dict(mode=a.mode,environment=env,rounds=a.rounds,repeats=a.repeats,
                 cgroup_cpu_before=before,cgroup_cpu_after=cpu_counters(),gc_thresholds=gc.get_threshold(),
                 historical_archive_sha256=digest(a.archive/'sha256.json'),source_sha256=digest(Path(__file__))))
    save_json(a.out/'sha256.json',{p.name:digest(p) for p in sorted(a.out.iterdir()) if p.is_file()})


if __name__=='__main__':
    main()
