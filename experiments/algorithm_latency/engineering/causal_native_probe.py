"""Single registered development input: actual native QPs and complete outputs.

This is an instrumented correctness/mechanism probe, not a latency benchmark or
an admission test. Every return, including failure, is saved before comparisons.
Run explicitly in the attested AVX environment; the module does not change CPU
affinity, GC, dependency settings, or any remote machine.
"""
import argparse
from copy import deepcopy
import gc
from pathlib import Path
import traceback

from . import causal_controller as controller
from . import costate_mechanism as mechanism

ROOT=mechanism.ROOT
read,write,digest,value_hash=mechanism.read,mechanism.write,mechanism.digest,mechanism.value_hash
ARMS=('historical_paces','scheduled_paces','causal_paces','causal_full')
QP_FIELDS=('J','controls','raw_controls','states','nominal_states','multipliers','residuals')


def choose_fixture(samples,start,condition,cycle):
    chosen=[s for s in samples if (s['start_id'],s['condition'],s['cycle'])==(start,condition,cycle)]
    if len(chosen)!=1 or chosen[0].get('cohort')!='development':
        raise ValueError('Select exactly one registered original development input')
    return deepcopy(chosen[0])


def qp_checks(full,screened):
    """Full candidate census, all visited arrays and every original exclusion."""
    from experiments.execution_tail import audit
    details=[];errors=[]
    try:
        reference=full['observed_qps'];visited=screened['observed_qps']
        solved={int(row['N']):row for row in reference}
        wanted=set(full['record']['search_trace'][0]['horizons'])
        if len(solved)!=len(reference) or set(solved)!=wanted:
            raise ValueError('Independent Full did not solve the entire candidate family exactly once')
        if len({int(row['N']) for row in visited})!=len(visited):
            raise ValueError('Repeated screened canonical candidate')
        for row in visited:
            n=int(row['N']);other=solved[n]
            metrics={key:audit.numeric_difference(other['answer'][key],row['answer'][key]) for key in QP_FIELDS}
            valid=(row['answer'].get('status')==other['answer'].get('status')==0
                   and 'error' not in row['answer'] and 'error' not in other['answer']
                   and row['model_sha256']==other['model_sha256']
                   and row['answer']['iterations']==other['answer']['iterations']
                   and all(v['bitwise'] and v['finite'] for v in metrics.values()))
            details.append({'N':n,'metrics':metrics,'model_equal':row['model_sha256']==other['model_sha256'],
                            'passed':bool(valid)})
        trace=screened['record']['search_trace'][0]
        excluded={int(n) for n in trace['excluded']};seen={int(row['N']) for row in visited}
        census=(seen.isdisjoint(excluded) and seen|excluded==wanted
                and seen==set(trace['order']) and len(trace['order'])==len(visited)
                and trace['candidate_solves']==len(visited))
        checks=audit.exclusion_checks({n:row['answer'] for n,row in solved.items()},trace['excluded'])
        selected=screened['record']['T']
        selected_in_visited=selected in seen and selected==trace['selected_horizon']
    except Exception as exc:
        errors.append({'error':str(exc),'traceback':traceback.format_exc()})
        checks=[];census=False;selected_in_visited=False
    return {'visited_qp_arrays':details,'exclusions':checks,'complete_census':bool(census),
        'selected_in_visited':bool(selected_in_visited),'errors':errors,
        'passed':bool(not errors and details and census and selected_in_visited
                      and all(r['passed'] for r in details) and all(r['matched'] for r in checks))}


def sources():
    names=('causal_pilot.py','causal_controller.py','causal_native_probe.py','causal_pilot_protocol.md')
    return mechanism.sources()|{str((Path(__file__).parent/name).relative_to(ROOT)):
        digest(Path(__file__).parent/name) for name in names}


def run(fixtures,out,generated,start,condition,cycle,policy='none',tail='zero'):
    import numpy as np
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.dispatch_latency.audit_policy import acceptance,verify_nonlinear_queue
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc.run import safe_json
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot,solver_stats
    from experiments.shared_face import controller as historical
    from experiments.algorithm_latency.engineering import costate_variants

    samples,numeric,evidence,_=mechanism.load_fixtures(Path(fixtures))
    sample=choose_fixture(samples,start,condition,cycle)
    config=controller.default_configuration()|{'costate_policy':policy,
        'proposal_costate_seed':policy!='none','nominal_tail':tail}
    config=controller.configuration(config)
    out,generated=Path(out).resolve(),Path(generated).resolve()
    if out.exists() or generated.exists():raise FileExistsError('Use fresh output and generated directories')
    out.mkdir(parents=True);generated.mkdir(parents=True)
    source=sample['source_plan'];records={}
    write(out/'registration.json',{'schema':1,'fixture':sample,'source':evidence,
        'numerical_sources':numeric,'engineering_sources':sources(),'config':config,'arms':ARMS,
        'scope':'Instrumented single-input native mechanism audit; no latency or admission claim',
        'instrumentation':'Deep-copy every original canonical QP return and hash its complete model inside the request; all clocks include this extra observer work'})

    class ObservedPool:
        def __init__(self,original):self.original=original;self.rows=[]
        def __getattr__(self,name):return getattr(self.original,name)
        def solve(self,model,N,*args,**kwargs):
            answer=self.original.solve(model,N,*args,**kwargs)
            self.rows.append({'N':N,'model_sha256':value_hash(safe_json(vars(model))),
                              'answer':deepcopy(answer)})
            return answer

    for name in ARMS:
        result={'arm':name,'restored_input_sha256':sample['restored_input_sha256']}
        active=None
        try:
            if not gc.isenabled():raise ValueError('Normal GC must remain enabled')
            runtime_before=verify_runtime('AVX',require_loaded=False)
            if name=='historical_paces':
                active=historical.make_controller('paces',historical.SHARED_FACE_CONFIG,generated/name)
            elif name=='scheduled_paces':
                active=costate_variants.make_controller('paces',{k:v for k,v in config.items() if k!='causal_pilot'},generated/name)
            else:
                active=controller.make_controller('full' if name=='causal_full' else 'paces',config,generated/name)
            result.update(metadata=active.metadata,options=options_snapshot(active),runtime_before=runtime_before,
                          runtime_loaded=verify_runtime('AVX',require_loaded=True))
            active.pool=ObservedPool(active.pool);active.reset()
            active.previous=None if source['previous_controls'] is None else np.array(source['previous_controls'],dtype=float)
            record=timer.timed_request(active,source['state'],source['elapsed_stages'])
            result.update(record=record,observed_qps=active.pool.rows)
            # Save the complete native return even if a subsequent diagnostic fails.
            write(out/(name+'.json'),safe_json(result))
            result['stats']=solver_stats(active,record,safe_json)
            result['acceptance']=acceptance(record)
            verify_nonlinear_queue(source['state'],record)
            result['nonlinear_queue_verified']='error' not in record
            result['runtime_after']=verify_runtime('AVX',require_loaded=True)
            result['gc_enabled_after']=gc.isenabled()
        except Exception as exc:
            result.update(error=str(exc),traceback=traceback.format_exc())
            if active is not None and isinstance(active.pool,ObservedPool):
                result['observed_qps']=active.pool.rows
        result=safe_json(result);records[name]=result;write(out/(name+'.json'),result)

    comparisons={};full=records['causal_full']
    for name in ('scheduled_paces','causal_paces'):
        comparisons[name]={'complete_output':mechanism.complete_comparison(
            full.get('record',{'error':full.get('error','missing native return')}),
            records[name].get('record',{'error':records[name].get('error','missing native return')}),full_reference=True),
            'canonical_qps':qp_checks(full,records[name])}
    old=records['historical_paces']
    comparisons['historical_diagnostic']=mechanism.complete_comparison(
        old.get('record',{'error':old.get('error','missing native return')}),
        records['causal_paces'].get('record',{'error':records['causal_paces'].get('error','missing native return')}))
    quality={name:bool('error' not in value and value.get('nonlinear_queue_verified')
        and value.get('acceptance',{}).get('contract_passed')
        and value.get('acceptance',{}).get('native_kkt_converged')) for name,value in records.items()}
    same_family=all(item['complete_output']['bitwise'] and item['canonical_qps']['passed']
                    for name,item in comparisons.items() if name!='historical_diagnostic')
    reference_options=full.get('options')
    options_equal=bool(reference_options) and all(value.get('options')==reference_options for value in records.values())
    runtime_keys=('target','manifest_sha256','library_hashes')
    def runtime_identity(value):return {key:value.get(key) for key in runtime_keys}
    reference_runtime=full.get('runtime_after',{})
    runtime_equal=all(key in reference_runtime for key in runtime_keys) and all(
        runtime_identity(value.get('runtime_loaded',{}))==runtime_identity(reference_runtime)
        ==runtime_identity(value.get('runtime_after',{})) for value in records.values())
    historical_required=policy=='none' and tail=='zero'
    gates={'all_original_quality':all(quality.values()),'complete_same_family_identity':same_family,
           'original_solver_options_equal':options_equal,'same_attested_runtime':runtime_equal,
           'normal_gc_after':all(value.get('gc_enabled_after') is True for value in records.values()),
           'historical_identity_when_required':not historical_required or comparisons['historical_diagnostic']['bitwise']}
    report={'schema':1,'verified':bool(all(gates.values())),'gates':gates,
        'quality':quality,'comparisons':comparisons,'source':evidence,
        'fixture_identity':{k:sample[k] for k in ('start_id','condition','cycle','restored_input_sha256')},
        'work':{name:{'order':[row['N'] for row in value.get('observed_qps',[])],
            'trace':value.get('record',{}).get('search_trace',[]),
            'refinement_qps':value.get('record',{}).get('refinement_qps')} for name,value in records.items()},
        'scope':'Correctness and mechanism only. Historical identity is diagnostic when costate or nominal policy changes. Every failure and all complete arrays retained.',
        'files':{p.name:digest(p) for p in out.glob('*.json')}}
    write(out/'summary.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--generated',type=Path,required=True)
    parser.add_argument('--start',default='development_demanding_1')
    parser.add_argument('--condition',choices=('nominal','gust'),default='gust')
    parser.add_argument('--cycle',type=int,default=1)
    parser.add_argument('--costate-policy',choices=controller.preceding.POLICIES,default='none')
    parser.add_argument('--nominal-tail',choices=('zero','feedback'),default='zero')
    args=parser.parse_args()
    result=run(args.fixtures,args.out,args.generated,args.start,args.condition,args.cycle,args.costate_policy,args.nominal_tail)
    print(mechanism.canonical({'verified':result['verified'],'out':str(args.out),'quality':result['quality']}))
    return 0 if result['verified'] else 2


if __name__=='__main__':raise SystemExit(main())
