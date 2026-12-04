"""Same-runtime algorithm changes; only current Full/PACES must be identical."""
from experiments.dispatch_latency import audit_policy as previous
from experiments.fixed_nmpc import backend
from experiments.execution_tail import audit as comparison
import numpy as np

MODES = previous.MODES
acceptance = previous.acceptance
verify_nonlinear_queue = previous.verify_nonlinear_queue


def policy(config):
    from .controller import configuration
    configuration(config)
    return previous.policy(config) | {
        'name':'algorithm_initialization_same_runtime',
        'old_new_bitwise_required':False,
        'old_new_horizon_equal_required':False,
        'old_new_kkt_no_regression_required':False,
        'scope':'Current Full/PACES share the selected nominal continuation, proposal and SQP initialization; only screening differs. Complete current Full/PACES and current saved-source replay require bitwise identity. Frozen shared-face versus current horizon, objective, complete controls and native KKT changes are retained as algorithm quality/difference outcomes, not identity gates. Constraints, tolerances, iteration caps and AVX runtime are unchanged.'}


def _check_refiner(metadata,horizon,costate):
    case=backend.case_for(horizon)
    expected={'horizon':horizon,'scheme':'SQP','dt':backend.DT,
        'q':case.q.tolist(),'r':case.r.tolist(),'qf':case.qf.tolist(),
        'nlp_tol':backend.TOL,'qp_tol':1e-7,'max_iterations':20,
        'condensing_horizon':5,'maximum_motor_correction':backend.MAX_CORRECTION,
        'qp_warm_start':0,'hessian':'EXACT','regularization':'NO_REGULARIZE',
        'riccati_algorithm':0,'condensing_riccati_algorithm':0,'regularization_epsilon':1e-4,
        'qp_initialization':{'qp_solver_warm_start':0,'nlp_solver_warm_start_first_qp':False,
                             'nlp_solver_warm_start_first_qp_from_nlp':False}}
    if any(metadata.get(key)!=value for key,value in expected.items()):
        raise ValueError('Refinement numerical settings differ from the frozen exact-SQP contract')
    declaration=metadata.get('nlp_costate_initialization')
    if bool(declaration)!=costate or (costate and declaration.get('policy')!=
            'selected same-request affine-QP pi, copied without a sign change'):
        raise ValueError('NLP costate initialization differs from the declared algorithm')
    fallback=metadata.get('fallback',{})
    other=fallback.get('backend') or {}
    if (fallback.get('max_iterations_per_attempt')!=20 or fallback.get('maximum_attempts')!=2 or
            any(other.get(key)!=value for key,value in expected.items() if key not in
                ('hessian','condensing_horizon','riccati_algorithm','condensing_riccati_algorithm')) or
            other.get('hessian')!='GAUSS_NEWTON' or other.get('condensing_horizon')!=10 or
            other.get('riccati_algorithm')!=1 or other.get('condensing_riccati_algorithm')!=1 or
            other.get('nlp_costate_initialization') is not None):
        raise ValueError('Original GN fallback or its unseeded costates changed')


def check_metadata(mode,metadata,config):
    rule=policy(config)
    if metadata.get('qp_warm_start_contract')!=rule['qp_warm_start_contract']:
        raise ValueError('Every arm must retain original cold HPIPM initialization')
    if mode=='fixed_refined':
        _check_refiner(metadata,30,False)
        return
    from .controller import PREVIOUS_CONFIG
    expected=PREVIOUS_CONFIG if mode=='previous_paces' else config
    if metadata.get('config')!=expected:
        raise ValueError('Worker configuration differs from its declared algorithm arm')
    refiners=metadata.get('refiners',{})
    if set(refiners)!={str(n) for n in range(30,61,5)}:
        raise ValueError('Every candidate horizon needs a registered exact refiner')
    for n,item in refiners.items():
        _check_refiner(item,int(n),mode in ('full','paces') and config['proposal_costate_seed'])


def check_worker_environment(metadata,closed,affinity):
    """Validate archived worker observations; never inspect the replay host."""
    initial=metadata.get('worker_process_state') or {}
    final=(closed or {}).get('process_state') or {}
    wanted={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    if (not affinity or len(affinity)!=1 or initial.get('affinity')!=affinity or final.get('affinity')!=affinity or
            initial.get('gc_enabled') is not True or final.get('gc_enabled') is not True or
            not initial.get('gc_threshold') or initial['gc_threshold']!=final.get('gc_threshold') or
            initial.get('pid')!=metadata.get('worker_pid') or final.get('pid')!=initial.get('pid') or
            initial.get('thread_environment')!=wanted or final.get('thread_environment')!=wanted or
            (closed or {}).get('dependency_sha256')!=metadata.get('worker_dependency_sha256') or
            (closed or {}).get('runtime_attestation')!=metadata.get('worker_runtime_attestation')):
        raise ValueError('Worker GC, affinity, dependency or runtime changed during measurement')


def initialization_identity(left,right,config):
    """Check declared initializations and fresh residuals outside the timer."""
    fields={}
    shapes={'residuals':(4,), 'initial_controls':(60,4)}
    for name,shape in shapes.items():
        present=name in left and name in right
        metric=comparison.numeric_difference(left[name],right[name]) if present else {'bitwise':False,'finite':False}
        fields[name]=metric | {'required':True,'valid_shape':present and
            np.shape(left[name])==shape and np.shape(right[name])==shape}
    name='initial_refinement_costates'
    present=name in left and name in right
    if config['proposal_costate_seed']:
        metric=comparison.numeric_difference(left[name],right[name]) if present else {'bitwise':False,'finite':False}
        fields[name]=metric | {'required':True,'valid_shape':present and
            np.shape(left[name])==(left.get('T'),12) and np.shape(right[name])==(right.get('T'),12)}
        policy_ok=left.get('refinement_seed_policy')==right.get('refinement_seed_policy')=='selected_qp_costates'
    else:
        absent=name not in left and name not in right
        fields[name]={'required':False,'bitwise':absent,'finite':absent,'valid_shape':absent}
        policy_ok='refinement_seed_policy' not in left and 'refinement_seed_policy' not in right
    return {'fields':fields,'declared_seed_policy':policy_ok,
        'bitwise':bool(policy_ok and all(item['bitwise'] and item['finite'] and item['valid_shape'] for item in fields.values()))}


def diagnostics(row,config):
    result=previous.diagnostics(row)
    result['backend_change']['comparison_scope']='Complete outputs of two explicitly different initialization policies on the same AVX backend; shape changes are not truncated to a common prefix'
    result['current_initialization_identity']={
        'full_paces':initialization_identity(row['full'],row['paces'],config),
        'source_replay':initialization_identity(row['sample']['source_plan'],row['paces'],config)}
    return result


def summarize(result,rows,config):
    saved=previous.summarize(result,rows,config)
    gates={key:value for key,value in saved['verification_gates'].items() if key not in
           ('old_new_identity_when_required','old_new_horizon_preserved','no_kkt_convergence_regression')}
    extra={route:sum(row['current_initialization_identity'][route]['bitwise'] for row in rows)
           for route in ('full_paces','source_replay')}
    gates.update({'current_'+route+'_initialization_and_residuals':bool(rows) and count==len(rows)
                  for route,count in extra.items()})
    current=all(gates[key] for key in ('new_full_paces_bitwise','new_source_replay_bitwise','every_arm_cross_pass_identity',
                'current_full_paces_initialization_and_residuals','current_source_replay_initialization_and_residuals'))
    return saved | {'comparison_policy':policy(config),'verification_gates':gates,
        'verified':bool(all(gates.values())),
        'current_initialization_bitwise_matches':extra,
        'current_implementation_identity_verified':current,
        'previous_current_bitwise_identity_verified':result['old_backend_regression_bitwise_matches']==len(rows),
        'old_new_identity_scope':'Diagnostic only: declared algorithm changes may alter horizons and every control. No old/current equality or unchanged-horizon gate.',
        'raw_failures_scope':'All old/current mismatches, convergence changes and invalid results retained; no historical output is replaced or counted as a current identity match'}
