"""Read-only live-root / archived-plan object census; no GC policy or solver changes.

Counts describe reachable Python ownership graphs, not native bytes or a GC
pause prediction. Functions/modules/classes are boundary leaves; closure cells
are followed without entering a function's globals. Numeric ndarray payloads are
untracked leaves. No collect/disable/freeze/threshold call is made.
"""
import argparse
from collections import Counter
import gc
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types
import weakref
import numpy as np

from experiments.algorithm_confirmation import selection
from experiments.algorithm_latency.engineering import costate_development as development

ATOMS=(str,bytes,int,float,bool,complex,type(None))
MATRIX_FIELDS=frozenset(('previous_controls','initial_controls','queue','raw_queue','raw_controls',
    'states','nominal_states','initial_refinement_costates','nominal_controls','controls'))


def edges(value):
    if isinstance(value,ATOMS+(types.ModuleType,type,weakref.ReferenceType)):return ()
    if isinstance(value,np.ndarray):
        return (('base',value.base),) if value.base is not None else ()
    if isinstance(value,dict):
        return tuple((str(k)[:80] if isinstance(k,ATOMS) else '<value>',v) for k,v in value.items())+tuple(('<key>',k) for k in value if not isinstance(k,ATOMS))
    if isinstance(value,(list,tuple,set,frozenset)):return tuple((str(i),v) for i,v in enumerate(value))
    if isinstance(value,types.FunctionType):
        return tuple((k,v) for k,v in (('closure',value.__closure__),('defaults',value.__defaults__),
                                      ('kwdefaults',value.__kwdefaults__)) if v is not None)
    if isinstance(value,types.MethodType):return (('self',value.__self__),('function',value.__func__))
    # gc.get_referents reads C traversal, not user properties or repr methods.
    return tuple((str(i),v) for i,v in enumerate(gc.get_referents(value)) if not isinstance(v,type))


def census(root,max_nodes=500_000):
    """Deduplicated strong reachability plus explicit back-edge cycle evidence."""
    pending=[(root,'root')];seen={};adjacency={};types_all=Counter();types_tracked=Counter()
    shallow=payload=0;truncated=False
    while pending:
        obj,path=pending.pop();identity=id(obj)
        if identity in seen or isinstance(obj,ATOMS):continue
        if len(seen)>=max_nodes:truncated=True;break
        seen[identity]=path;name=type(obj).__module__+'.'+type(obj).__qualname__
        types_all[name]+=1
        if gc.is_tracked(obj):types_tracked[name]+=1
        shallow+=sys.getsizeof(obj)
        if isinstance(obj,np.ndarray):payload+=obj.nbytes
        children=edges(obj);adjacency[identity]=[id(v) for _,v in children if not isinstance(v,ATOMS)]
        pending.extend((v,path+'/'+label) for label,v in children if id(v) not in seen and not isinstance(v,ATOMS))
    # Iterative DFS: back-edge count is diagnostic, deliberately not SCC count.
    colors={};cycles=[];back_edges=0
    for start in adjacency:
        if colors.get(start):continue
        colors[start]=1;stack=[(start,iter(adjacency[start]))]
        while stack:
            node,children=stack[-1]
            try:child=next(children)
            except StopIteration:colors[node]=2;stack.pop();continue
            if child not in adjacency:continue
            if colors.get(child)==1:
                back_edges+=1
                if len(cycles)<20:cycles.append({'from':seen[node],'to':seen[child]})
            elif not colors.get(child):colors[child]=1;stack.append((child,iter(adjacency[child])))
    return {'nodes':len(seen),'tracked_nodes':sum(types_tracked.values()),
            'types':dict(types_all.most_common()),'tracked_types':dict(types_tracked.most_common()),
            'shallow_python_bytes':shallow,'ndarray_payload_bytes_including_views':payload,
            'back_edges_not_scc_count':back_edges,'cycle_examples':cycles,'truncated':truncated,
            'scope':'Explicit root reachability; globals/modules/classes stop traversal. Native/SWIG payload size and total process heap are not inferred.'}


def matrix_storage_view(value,key=None):
    """Hypothetical archival storage only; never used in a controller or timer.

    Rehydrate only matrix fields already emitted as owned arrays in the frozen
    controller. Every original archive value is preserved. This quantifies list
    expansion, and does not establish performance or authorize a new boundary.
    """
    if key in MATRIX_FIELDS and isinstance(value,list) and value and isinstance(value[0],list):
        try:
            array=np.asarray(value,dtype=np.float64)
            if array.ndim==2 and np.isfinite(array).all():return array
        except (ValueError,TypeError):pass
    if isinstance(value,dict):return {k:matrix_storage_view(v,k) for k,v in value.items()}
    if isinstance(value,list):return [matrix_storage_view(v) for v in value]
    return value


def controller_census(controller):
    """Count the actual prepared owner graph and each retained OCP root."""
    owners=[];entries=[]
    refiners=getattr(controller,'refiners',None)
    if refiners is None:refiners={controller.horizon:controller}
    for n,wrapped in refiners.items():
        original=getattr(wrapped,'original',wrapped)
        for branch,item in (('EXACT',original),('GAUSS_NEWTON',getattr(original,'fallback',None))):
            if item is None:continue
            io=item.solver;raw=io._solver;ocp=raw.ocp
            owners.append(ocp);entries.append({'horizon':int(n),'branch':branch,
                'owner_type':type(raw).__module__+'.'+type(raw).__qualname__,
                'ocp_type':type(ocp).__module__+'.'+type(ocp).__qualname__,'ocp':census(ocp)})
    return {'controller':census(controller),'ocp_union':census(owners),'ocp_owners':entries,
        'gc_enabled':gc.isenabled(),'gc_threshold':list(gc.get_threshold()),
        'gc_stats':gc.get_stats(),'scope':'Native construction only; no request, solve or collection is invoked. OCP-union includes one diagnostic root list.'}


def plans(data,out):
    data=Path(data);rows=[];outliers=[]
    manifest=selection.read(data/'manifest.json')
    for episode in development.frozen.archive_rows(data):
        actual=census(episode['plans'])
        projection=matrix_storage_view(episode['plans']);compact=census(projection)
        row={k:episode[k] for k in ('mode','phase','budget_ms','case_id')}
        row.update(plans=len(episode['plans']),original=actual,
            hypothetical_owned_matrix_storage=compact,
            tracked_matrix_expansion=actual['tracked_nodes']-compact['tracked_nodes'])
        rows.append(row)
        for i,plan in enumerate(episode['plans']):
            if plan.get('wall_ns',0)>5_000_000 or plan.get('gc_collections',[0,0,0])[2]:
                prefix=episode['plans'][:i]
                outliers.append({k:row[k] for k in ('mode','phase','budget_ms','case_id')}|{
                    'cycle':plan['cycle'],'prior_plan_graph':census(prefix),
                    'prior_hypothetical_matrix_graph':census(matrix_storage_view(prefix)),
                    'timing':{k:plan.get(k) for k in ('wall_ns','thread_cpu_ns','backend_wall_ns','gc_collections',
                        'gc_generation_ns','gc_collected_objects','gc_uncollectable_objects','policy_component_ns')}})
    def stats(values):
        values=np.asarray(values,float)
        return {'min':float(np.min(values)),'median':float(np.median(values)),'max':float(np.max(values))}
    groups=[]
    for mode in sorted({r['mode'] for r in rows}):
        part=[r for r in rows if r['mode']==mode]
        groups.append({'mode':mode,'episodes':len(part),
            'original_tracked_nodes':stats([r['original']['tracked_nodes'] for r in part]),
            'hypothetical_matrix_tracked_nodes':stats([r['hypothetical_owned_matrix_storage']['tracked_nodes'] for r in part]),
            'original_back_edges':sum(r['original']['back_edges_not_scc_count'] for r in part),
            'truncated':any(r['original']['truncated'] or r['hypothetical_owned_matrix_storage']['truncated'] for r in part)})
    result={'scope':'Read-only decoded archive graph, not a native in-flight heap snapshot. Matrix projection is a logging-storage hypothesis only; no timing/native solver/configuration change.',
        'source_manifest_sha256':selection.digest(data/'manifest.json'),'episodes':len(rows),'expected_episodes':manifest['expected_episodes'],
        'groups':groups,'outliers':outliers,'episodes_detail':rows,'source_sha256':selection.digest(__file__)}
    selection.write(out,result)
    return result


def native(args):
    """Each arm gets one fresh process with the declared AVX environment."""
    admitted=selection.verify(args.selection,reconstruct_raw=False)
    runtime=development.runtime_workers.runtime_provenance(args.runtimes)
    if args.out.exists() or args.generated.exists():raise FileExistsError('Use fresh diagnostic trees')
    args.out.mkdir(parents=True);args.generated.mkdir(parents=True)
    spec=runtime['specification']['current'];results={}
    for mode in ('full','paces','previous_paces','fixed_refined'):
        env=os.environ.copy()|spec['env'];env['PYTHONPATH']=str(selection.ROOT)+os.pathsep+env.get('PYTHONPATH','')
        for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):env[key]='1'
        task={'mode':mode,'declaration':admitted['selected_declaration'],'generated':str((args.generated/mode).resolve()),
              'out':str((args.out/(mode+'.json')).resolve())}
        completed=subprocess.run([spec['python'],'-m',__package__+'.heap_lifetime','worker'],input=json.dumps(task),text=True,
            env=env,cwd=selection.ROOT,capture_output=True)
        (args.out/(mode+'.stdout.log')).write_text(completed.stdout);(args.out/(mode+'.stderr.log')).write_text(completed.stderr)
        if completed.returncode:raise RuntimeError('Native census worker failed: '+mode)
        results[mode]=selection.read(args.out/(mode+'.json'))
    selection.write(args.out/'summary.json',{'selection_sha256':admitted['selection_sha256'],
        'runtime':runtime,'arms':results,'source_sha256':selection.digest(__file__),
        'scope':'Four isolated construction/lifetime censuses; no solve, no controller performance timing, no GC policy intervention.'})


def worker():
    from experiments.dispatch_latency.runtime import verify_runtime
    task=json.load(sys.stdin);declaration=task['declaration']
    if not gc.isenabled():raise ValueError('Normal GC required')
    before=verify_runtime('AVX',require_loaded=False)
    controller=development.instantiate(declaration['factory'],task['mode'],declaration['config'],Path(task['generated']))
    result=controller_census(controller)
    result.update(mode=task['mode'],runtime_before=before,runtime_after=verify_runtime('AVX',require_loaded=True),
        affinity=sorted(os.sched_getaffinity(0)),source_sha256=selection.digest(__file__))
    selection.write(task['out'],result)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('plans','native','worker'))
    for name in ('data','out','generated','selection','runtimes'):p.add_argument('--'+name,type=Path)
    args=p.parse_args()
    if args.action=='worker':worker()
    elif args.action=='plans':
        result=plans(args.data,args.out);print(json.dumps({'episodes':result['episodes'],'groups':result['groups']},indent=2))
    else:native(args)


if __name__=='__main__':main()
