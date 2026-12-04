"""Four-arm formal reporting using the unchanged first-tick estimators.

The existing compact/aggregate/paired/cost helpers supply every point estimate
and all 1,000 deterministic start-cluster bootstrap draws, stratified by
cohort/quadrant. Conditions and orders stay in their start blocks. The latency
contrast is a difference of pooled request P95s; executed-cost change is
100*(sum paired complete candidate costs/sum comparator costs-1), with all
incomplete exclusions reported. First-request P95 and actual installation
counts remain separate from the 50/100-ms planning deadlines.

No controller, selection, solver, estimator global, or original artifact is
modified. Confirmation failures remain in every report. Physical completion
alone cannot mark publication ready: a distinct 144-input, six-pass audit must
verify current Full/PACES, source replay, complete initializations/residuals,
and the observer-only selected-pi validation. Old/current differences are
reported; they are not current-certificate identity failures.
"""
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from . import run, selection
from experiments.first_tick import report as statistics

ROOT=selection.ROOT
MODES=run.MODES
COUNT=1000
LABELS={'full':'Full search','paces':'PACES','previous_paces':'Previous PACES','fixed_refined':'Fixed SQP'}
read,write,digest=selection.read,selection.write,selection.digest
# Direct pure-function reuse; no mutable module aliases or estimator redefinition.
compact=statistics.compact
grouped=statistics.grouped
paired=statistics.paired
cost_contrasts=statistics.cost_contrasts


def source_hashes():
    return {str(Path(p).resolve().relative_to(ROOT)):digest(p) for p in
        (__file__,statistics.__file__,statistics.common.__file__,run.__file__,selection.__file__)}


def copy_file(source,target):
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)


def validate_physical(data,selection_path):
    """Rebuild cohort summaries in copied evidence; preserve original raw files."""
    data=Path(data);reg=run.check_registration(data,selection_path)
    done=read(data/'completion.json');overall=read(data/'physical_summary.json')
    if done['registration_sha256']!=digest(data/'registration.json') or overall['completion_sha256']!=digest(data/'completion.json'):
        raise ValueError('Physical completion binding changed')
    for name,expected in done['files'].items():
        if digest(selection.child(data,name))!=expected:raise ValueError('Completed physical artifact changed: '+name)
    required=('registration.json','completion.json','physical_summary.json')
    hashes={n:digest(data/n) for n in required}
    summaries={}
    with TemporaryDirectory(prefix='formal-report-') as directory:
        scratch=Path(directory);copy_file(data/'registration.json',scratch/'registration.json')
        for kind in run.KINDS:
            source=data/kind;target=scratch/kind
            manifest=read(source/'manifest.json')
            names={'manifest.json','setup.json','close_metadata.json','verification.json','summary.json'}|{a['file'] for a in manifest['archives']}
            for name in names:
                copy_file(source/name,target/name);hashes[kind+'/'+name]=digest(source/name)
            fresh=run.summarize_cohort(target,reg)
            if (target/'summary.json').read_bytes()!=(source/'summary.json').read_bytes():
                raise ValueError('Independent physical cohort summary differs: '+kind)
            if fresh!=overall['cohorts'][kind]:raise ValueError('Top-level physical summary differs from raw cohort')
            summaries[kind]=fresh
    unchanged=all(digest(data/name)==expected for name,expected in hashes.items())
    if not unchanged:raise ValueError('Original physical archive changed during report reconstruction')
    if (overall.get('complete_physical_validation') is not True or not done.get('run_completed') or
        not done.get('sources_unchanged') or not done.get('runtime_unchanged') or done.get('error') is not None or
        any(not selection.all_true(s['common_gates']) for s in summaries.values())):
        raise ValueError('Publication statistics require all physical cohorts and original replay checks')
    # Failed confirmation performance gates intentionally do not enter this gate.
    return reg,summaries,{'all_cohort_summaries_byte_equal':True,'original_files_unchanged':unchanged,
        'files_checked':len(hashes),'physical_summary_sha256':digest(data/'physical_summary.json')}


def strict_groups(summary):
    return [{'phase':g['phase'],'budget_ms':g['budget_ms'],'mode':mode,**g['arms'][mode]}
            for g in summary['groups'] for mode in MODES]


def cohort_report(data,kind,summary):
    rows=[compact(ep) for ep in run.development.frozen.archive_rows(Path(data)/kind)]
    if len(rows)!=run.COUNTS[kind] or len(rows)!=summary['episodes']:raise ValueError('Incomplete formal reporting census')
    separate=grouped(rows);all_conditions=grouped(rows,all_conditions=True);pooled=grouped(rows,pooled=True)
    strict=strict_groups(summary)
    for actual in strict:
        matches=[v for v in all_conditions if all(v[k]==actual[k] for k in ('phase','budget_ms','mode'))]
        if len(matches)!=1:raise ValueError('Ambiguous formal group')
        checked=matches[0]
        for a,b in (('episodes','episodes'),('requests','submitted'),('successes','success'),('on_time','on_time'),
                    ('native_converged','native_kkt_converged_requests'),('applied_violations','applied_samples')):
            if actual[a]!=checked[b]:raise ValueError('Raw/physical metric mismatch: '+a)
        # Equivalent conversion (ns/1e6 versus ns*1e-6) can differ at a final bit.
        import numpy as np
        for a,b in (('p95_ms','requests_p95_ms'),('first_p95_ms','first_request_p95_ms')):
            if actual[a] is None or checked[b] is None:
                if actual[a] is not checked[b]:raise ValueError('Unknown tail mismatch')
            elif not np.isclose(actual[a],checked[b],rtol=2e-15,atol=2e-15):raise ValueError('Raw tail mismatch')
        expected_tick='0' if kind=='immediate' else '1'
        if actual['first_tick']!=checked['first_install_delay_ticks'].get(expected_tick,0):raise ValueError('Actual first-installation census differs')
        if actual['raw_violations'] is not None and actual['raw_violations']!=checked['raw_samples']:raise ValueError('Raw violation count differs')
    comparison=paired(rows,count=COUNT)
    costs=cost_contrasts(rows,count=COUNT)
    return {'kind':kind,'episodes':len(rows),'unique_starts':len({r['start_id'] for r in rows}),
        'grouped':separate,'all_conditions':all_conditions,'pooled':pooled,'strict_groups':strict,
        'paired':comparison,'relative_cost':costs,'common_gates':summary['common_gates'],
        'confirmation_gates':summary['confirmation_gates'],'confirmation_passed':summary['confirmation_passed'],
        'bootstrap_draws':COUNT,'cohort_scope':('Original eight development starts; post-freeze confirmation, no reselection' if kind=='confirmation' else
            'Original 24 retained starts, previously observed; no new holdout claim')},rows


def one(rows,**match):
    found=[r for r in rows if all(r.get(k)==v for k,v in match.items())]
    if len(found)!=1:raise ValueError('Expected one complete reporting row: '+str(match))
    return found[0]


def plot_data(cohorts,identity=None):
    measured=cohorts['measured'];groups=[]
    for phase in run.design.PHASES:
        for budget in run.design.BUDGETS:
            methods={mode:{'label':LABELS[mode],
                'statistics':deepcopy(one(measured['all_conditions'],phase=phase,budget_ms=budget,mode=mode)),
                'physical_checks':deepcopy(one(measured['strict_groups'],phase=phase,budget_ms=budget,mode=mode)),
                'cost_vs_fixed':deepcopy(one(measured['relative_cost'],phase=phase,condition='all',budget_ms=budget,mode=mode,comparator='fixed_refined'))}
                for mode in MODES}
            contrasts={mode:deepcopy(one(measured['paired'],phase=phase,condition='all',budget_ms=budget,comparator=mode))
                       for mode in ('full','previous_paces','fixed_refined')}
            groups.append({'phase':phase,'budget_ms':budget,'methods':methods,'current_minus_comparator':contrasts})
    return {'schema':1,'measured_groups':groups,'same_input':identity,
        'confirmation':{'passed':cohorts['confirmation']['confirmation_passed'],
            'gates':deepcopy(cohorts['confirmation']['confirmation_gates']),
            'groups':deepcopy(cohorts['confirmation']['strict_groups'])},
        'layout_contract':'Main plot: four measured order/budget groups × four methods. Separate six-pass same-input panel; never pool away a reverse-order regression.',
        'confidence_interval_scope':'Unchanged 1000 paired start-cluster draws within cohort/quadrant; repeated conditions/orders retained. P95/delivery/success differences and ratio-of-cost-sums CIs, not hardware scheduling uncertainty.'}


def identity_ready(proof):
    if not proof:return False
    gates=proof.get('verification_gates',{})
    required=('new_full_paces_bitwise','new_source_replay_bitwise','every_arm_cross_pass_identity',
              'current_full_paces_initialization_and_residuals','current_source_replay_initialization_and_residuals')
    return bool(proof.get('verified') is True and proof.get('pairs')==proof.get('expected_pairs')==864 and
        proof.get('bitwise_matches')==proof.get('source_replay_bitwise_matches')==864 and
        all(gates.get(k) is True for k in required) and selection.all_true(gates) and
        proof.get('validation_pi_summary',{}).get('verified') is True)


def same_input_data(proof):
    if proof is None:return None
    rows=[]
    for group in proof['timing_by_order']:
        row={k:deepcopy(v) for k,v in group.items() if k not in ('components_ms',)}
        row['pass']=row.pop('order');rows.append(row)
    passes={r['pass'] for r in rows}
    if len(passes)!=6 or any(sum(r['pass']==p for r in rows)!=3 for p in passes):raise ValueError('Incomplete six-pass/three-arm timing population')
    return {'timing':rows,'components':[{'pass':g['order'],'mode':g['mode'],'components_ms':g.get('components_ms',{})} for g in proof['timing_by_order']],
        'full_vs_current':deepcopy(proof['repeat_sensitivity']),
        'previous_vs_current':deepcopy(proof['previous_paces_repeat_sensitivity']),
        'first_tick':deepcopy(proof['first_tick_by_order']),
        'backend_change_by_pass':deepcopy(proof.get('backend_change_by_pass',[])),
        'verification_gates':deepcopy(proof['verification_gates']),
        'validation_pi_summary':deepcopy(proof.get('validation_pi_summary')),
        'current_identity_counts':{key:deepcopy(proof.get(key)) for key in
            ('pairs','expected_pairs','matches','bitwise_matches','source_replay_matches','source_replay_bitwise_matches',
             'current_initialization_bitwise_matches','excluded_candidate_checks','excluded_candidate_failures')},
        'comparison_policy':deepcopy(proof.get('comparison_policy')),
        'current_identity_complete':identity_ready(proof),
        'previous_current_bitwise_matches_diagnostic_only':proof.get('old_backend_regression_bitwise_matches'),
        'pairs':proof['pairs'],'scope':'Six repeated passes of 144 complete inputs. Old/current differences are diagnostics; current Full/source identity is mandatory.'}


def audited_identity(data,audit_path,selection_path):
    """Verifier is imported only when the independent audit is supplied."""
    if audit_path is None:return None,None
    from . import audit
    audit_path=Path(audit_path)
    before=selection.census(audit_path)
    with TemporaryDirectory(prefix='formal-identity-report-') as directory:
        scratch=Path(directory)/'audit';shutil.copytree(audit_path,scratch,copy_function=shutil.copyfile)
        proof=audit.verify(Path(data)/'immediate',scratch,selection_path)
    if before!=selection.census(audit_path):raise ValueError('Original identity archive changed')
    if proof!=read(audit_path/'summary.json'):raise ValueError('Independent identity reconstruction differs')
    return proof,{'original_files_unchanged':True,'summary_sha256':digest(audit_path/'summary.json'),
        'audit_sources':{str(Path(audit.__file__).relative_to(ROOT)):digest(audit.__file__)}}


def csv_file(path,rows):
    rows=list(rows);keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,sort_keys=True,separators=(',',':')) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def table(cohort,out):
    def value(v,digits=3):return '--' if v is None else f'{v:.{digits}f}'
    latency=[r'\begin{tabular}{@{}llrrrrrr@{}}',r'\toprule',
        r'Order/budget & Method & P95 & First P95 & First tick & Delivery & Success & Cost \\',r'\midrule']
    quality=[r'\begin{tabular}{@{}llrrrrrr@{}}',r'\toprule',
        r'Order/budget & Method & Native KKT & Valid & Raw & Applied & QP$_p$ & QP$_r$ \\',r'\midrule']
    for row in cohort['strict_groups']:
        mode,phase,budget=(row[k] for k in ('mode','phase','budget_ms'))
        metric=one(cohort['all_conditions'],mode=mode,phase=phase,budget_ms=budget)
        scope=('P' if phase=='primary' else 'R')+'/'+str(budget)
        latency.append(' & '.join((scope,LABELS[mode],value(metric['requests_p95_ms']),value(metric['first_request_p95_ms']),
            str(row['first_tick'])+'/'+str(row['episodes']),value(metric['effective_delivery_percent'],1),
            str(row['successes'])+'/'+str(row['episodes']),value(row['total_cost'])))+r' \\')
        quality.append(' & '.join((scope,LABELS[mode],str(row['native_converged'])+'/'+str(row['requests']),
            str(row['contracts_passed'])+'/'+str(row['requests']),str(row['raw_violations']) if row['raw_violations'] is not None else '--',
            str(row['applied_violations']),str(metric['known_candidate_qps']) if metric.get('qp_count_unknown_requests',0)==0 else '--',
            str(metric['known_refinement_qps']) if metric.get('qp_count_unknown_requests',0)==0 else '--'))+r' \\')
    for filename,lines in (('latency_cost_table.tex',latency),('quality_work_table.tex',quality)):
        lines.extend([r'\bottomrule',r'\end{tabular}',
            '% Costs are full four-second sums. All methods use identical physical costs; missing costs remain --.',
            '% First tick is the actual cycle-0 installation: 1 for measured/confirmation; 0 for immediate.'])
        (out/filename).write_text('\n'.join(lines)+'\n')


def report(data,out,selection_path,identity_audit=None):
    data,out=Path(data),Path(out)
    if out.exists():raise FileExistsError('Use a fresh report-only output directory')
    registration,physical,physical_checks=validate_physical(data,selection_path)
    proof,identity_checks=audited_identity(data,identity_audit,selection_path)
    cohorts={};episode_rows={}
    for kind in run.KINDS:cohorts[kind],episode_rows[kind]=cohort_report(data,kind,physical[kind])
    identity=same_input_data(proof);visual=plot_data(cohorts,identity)
    result={'schema':1,'role':'selected_algorithm_formal_report','candidate_id':registration['candidate_id'],
        'registration_sha256':digest(data/'registration.json'),'completion_sha256':digest(data/'completion.json'),
        'source_hashes':source_hashes(),'physical_reconstruction':physical_checks,'identity_reconstruction':identity_checks,
        'episodes':sum(c['episodes'] for c in cohorts.values()),'scheduled_requests':sum(sum(r['scheduled'] for r in rows) for rows in episode_rows.values()),
        'cohorts':cohorts,'same_input':identity,'publication_ready':identity_ready(proof),
        'confirmation_passed':cohorts['confirmation']['confirmation_passed'],'selection_changed':False,
        'statistics':{'bootstrap_draws':COUNT,'bootstrap_unit':'start within cohort/quadrant; conditions and orders retained',
            'helpers_reused_without_changes':['first_tick.report.paired','first_tick.report.cost_contrasts','first_tick.report.draws'],
            'cost_estimator':'100*(sum paired complete costs / sum paired complete comparator costs - 1); all incomplete exclusions explicit',
            'first_tick':'Actual installation event, distinct from first-request latency and the 50/100-ms planning deadline',
            'scope':'Same-run physical comparisons can have different feedback states. The separate 864 audit isolates complete same-input decision preservation.'}}
    if result['episodes']!=1216 or result['scheduled_requests']!=24320:raise ValueError('Original formal population changed')
    out.mkdir(parents=True)
    for kind,cohort in cohorts.items():
        target=out/kind;target.mkdir()
        for name in ('grouped','all_conditions','pooled','strict_groups','paired','relative_cost'):csv_file(target/(name+'.csv'),cohort[name])
        csv_file(target/'episodes.csv',episode_rows[kind]);table(cohort,target)
        write(target/'all.json',cohort)
    if identity is not None:
        csv_file(out/'same_input_timing.csv',identity['timing']);csv_file(out/'same_input_components.csv',identity['components'])
        csv_file(out/'same_input_full_repeats.csv',identity['full_vs_current']['per_pass'])
        csv_file(out/'same_input_previous_repeats.csv',identity['previous_vs_current']['per_pass'])
        csv_file(out/'same_input_first_tick.csv',identity['first_tick']);csv_file(out/'same_input_algorithm_changes.csv',identity['backend_change_by_pass'])
    write(out/'all.json',result);write(out/'plot_data.json',visual)
    publication={'schema':1,'ready':result['publication_ready'],'candidate_id':result['candidate_id'],
        'registration_sha256':result['registration_sha256'],'report_source_sha256':digest(__file__),
        'physical_reconstruction':physical_checks,'identity_reconstruction':identity_checks,
        'measured_groups':visual['measured_groups'],'same_input':identity,'confirmation':visual['confirmation'],
        'reason':None if result['publication_ready'] else 'Independent 144-input six-pass identity/selected-pi audit is missing or has failed; physical statistics remain available.'}
    write(out/'publication_metrics.json',publication)
    files={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}
    write(out/'completion.json',{'schema':1,'files':files,'report_sources':source_hashes(),'physical_registration_sha256':result['registration_sha256'],
        'publication_ready':result['publication_ready'],'figures_rendered':False,'selection_changed':False})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','out','selection'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--identity-audit',type=Path)
    args=parser.parse_args();value=report(args.data,args.out,args.selection,args.identity_audit)
    print(json.dumps({k:value[k] for k in ('episodes','scheduled_requests','publication_ready','confirmation_passed')},indent=2))


if __name__=='__main__':main()
