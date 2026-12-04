"""Summarize admitted physical evidence; no simulation or timing is performed."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.scout_execution_reuse import run
from experiments.scout_actuation import report
from scripts import scout_actuation_verify as verifier


def analyze(data):
    phases={};all_groups=[];affected=[]
    for phase in ('development','immediate','measured'):
        _,meta,rows=run.load_archive(data/phase)
        proof=run.read(data/phase/'verification.json')
        report.validate_physics_proof(rows,proof,meta['archive_sha256'],require_cache=True)
        evidence=data/'replays'/phase
        manifest=run.read(evidence/'manifest.json')
        replay_path=evidence/'physical_replay.jsonl.gz'
        if (manifest.get('passed') is not True or manifest.get('expected_episodes')!=len(rows)
                or manifest['source_hashes']['archive_sha256']!=meta['archive_sha256']
                or manifest['replay_sha256']!=run.digest(replay_path)
                or manifest['verification_sha256']!=run.digest(evidence/'verification.json')
                or run.read(evidence/'verification.json')!=proof):
            raise ValueError('Physical evidence manifest does not bind this complete archive')
        computed={}
        with gzip.open(replay_path,'rt') as stream:
            records=[json.loads(line) for line in stream]
        if len(records)!=len(rows): raise ValueError('Incomplete per-episode physical proof')
        for index,(row,record) in enumerate(zip(rows,records,strict=True)):
            expected_hash=verifier.value_digest(verifier.comparable(row))
            job=dict(index=index,key={key:row[key] for key in verifier.KEYS},row=row,
                episode_sha256=verifier.value_digest(row),expected_replay_sha256=expected_hash,
                study_module='experiments.scout_execution_reuse.run')
            verifier.validate_record(job,record)
            if record['passed'] is not True: raise ValueError('Failed physical replay remains unresolved')
            key=tuple(row[field] for field in report.KEYS)
            total=computed.setdefault(key,dict(inverse_infeasible=0,inverse_unconverged=0,
                control_overruns=0,control_skipped=0))
            for field in total:total[field]+=row[field]
            audit=record['execution_audit'];cells=audit['violation_attribution']
            if (row['inverse_infeasible'] or row['inverse_unconverged']
                    or any(row['violation_ticks'].values())):
                affected.append(dict(**record['key'],
                    computed_infeasible=row['inverse_infeasible'],computed_unconverged=row['inverse_unconverged'],
                    applied_infeasible=cells['feedback_updated']['applied_infeasible_calls'],
                    applied_unconverged=cells['feedback_updated']['applied_unconverged_calls'],
                    control_overruns=row['control_overruns'],control_skipped=row['control_skipped'],
                    attribution=cells,maximum_independent_next_step_error_mps=audit['maximum_independent_next_step_error_mps']))
        all_groups.extend(group|dict(computed_statuses=computed[tuple(group[key] for key in report.KEYS)])
                          for group in proof['attribution_groups'])
        phases[phase]=dict(episodes=len(rows),maximum_observation_error=proof['maximum_observation_error'],
            raw_sha256=meta['archive_sha256'],verification_sha256=run.digest(data/phase/'verification.json'),
            replay_sha256=manifest['replay_sha256'],manifest_sha256=run.digest(evidence/'manifest.json'),
            audited_feedback_calls=sum(g['audited_feedback_calls'] for g in proof['attribution_groups']),
            cache_identity_checks=sum(g['cache_identity_checks'] for g in proof['attribution_groups']))
    totals=[]
    for method in ('full','paces','fixed'):
        selected=[g for g in all_groups if g['phase']=='measured' and g['method']==method]
        cells={}
        for category in ('feedback_updated','feedback_held'):
            cells[category]=dict(physics_ticks=sum(g['attribution'][category]['physics_ticks'] for g in selected),
                violation_ticks={key:sum(g['attribution'][category]['violation_ticks'][key] for g in selected)
                                 for key in report.VIOLATIONS},
                maximum_excess={key:max(g['attribution'][category]['maximum_excess'][key] for g in selected)
                                for key in report.VIOLATIONS},
                applied_infeasible_calls=sum(g['attribution'][category]['applied_infeasible_calls'] for g in selected),
                applied_unconverged_calls=sum(g['attribution'][category]['applied_unconverged_calls'] for g in selected))
        totals.append(dict(method=method,episodes=sum(g['episodes'] for g in selected),
            computed_statuses={key:sum(g['computed_statuses'][key] for g in selected)
                               for key in selected[0]['computed_statuses']},attribution=cells))
    return dict(scope='Complete physical/cache/event proof only. Numerical plan audit and formal publication admission remain separate. The measured batch is retained including infeasible installed proposals and held-command violations.',
        script_sha256=run.digest(__file__),validator_sha256=run.digest(report.__file__),
        event_validator_sha256=run.digest(verifier.__file__),source_data=str(data),
        phases=phases,measured_totals=totals,all_phase_groups=all_groups,
        episodes_with_inverse_status_or_violations=affected)


def write(result,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/'physical_findings.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Physical findings: reused-Jacobian execution study','',
        'This frozen campaign is retained in full. Its physical, cache and sampled-event evidence '
        'passes the final proof checks; numerical plan-audit and publication admission are separate '
        'requirements. This document reports the observed execution failure as well as the improvements.','',
        '| Phase | Replayed episodes | Maximum observation error | Cache identity checks |',
        '|---|---:|---:|---:|']
    for phase,row in result['phases'].items():
        lines.append(f"| {phase} | {row['episodes']} | {row['maximum_observation_error']} | {row['cache_identity_checks']} |")
    lines+=['','Each measured method retains all 192 episodes (48 starts × two budgets × two orders). '
        'The next table concerns individual wheels and counts 2 ms samples. Excess is above the '
        'unchanged 1 m/s² limit.','',
        '| Method | Updated violating ticks | Held violating ticks | Updated peak excess | Held peak excess | Computed/applied infeasible | Computed/applied unconverged |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in result['measured_totals']:
        updated,held=row['attribution']['feedback_updated'],row['attribution']['feedback_held']
        raw=row['computed_statuses']
        lines.append('| '+' | '.join((row['method'],str(updated['violation_ticks']['motor_acceleration']),
            str(held['violation_ticks']['motor_acceleration']),f"{updated['maximum_excess']['motor_acceleration']:.8g}",
            f"{held['maximum_excess']['motor_acceleration']:.8g}",
            f"{raw['inverse_infeasible']}/{updated['applied_infeasible_calls']}",
            f"{raw['inverse_unconverged']}/{updated['applied_unconverged_calls']}"))+' |')
    lines+=['','The inherited [control wrapper](../../scout_actuation/plant.py) returns '
        '`result.motor_targets_mps` while recording `feasible` and `converged` as diagnostics. '
        'The inherited [dispatch loop](../../scout_actuation/run.py) replaces a proposal with the '
        'previous command on a sampled overrun or skip, but has no rejection branch for an in-budget '
        'infeasible proposal. Thus a feasibility flag is not an admission gate in this frozen study. '
        'The verified fresh-command violations show that this missing gate can reach physical execution.','',
        'A faster inverse cannot be assumed to preserve safety merely because its prediction and '
        'status are correct. Computed-versus-applied counts distinguish proposals discarded on overrun '
        'from proposals actually installed. Held ticks have no fresh inverse status. Nonconvergence '
        'and infeasibility can overlap and are not interchangeable; all are retained.','',
        'Updated and held categories reproduce every original count and peak. This is observed '
        'execution-mode attribution, not a counterfactual causal comparison with another campaign. '
        'Neither zero sampled violations in a subset nor exact copied-state prediction proves '
        'continuous-time or hardware safety. Timing is shared-host service coupled to the sampled '
        'single-core scheduler, not actual concurrent hardware execution.','',
        'Any common rejection/recovery controller must be registered and evaluated as a separate '
        'campaign. This corpus, its unsafe applied proposals, task failures, service tails and complete '
        'worker evidence must not be overwritten by that follow-up. The JSON preserves all group '
        'and affected-episode records, raw/proof hashes, and computed/applied counters.','',
        'Reproduce from the repository root after retrieving the complete physical evidence:',
        '```sh',
        'python -B scripts/scout_reuse_physical_findings.py \\',
        '  --data experiments/scout_execution_reuse/data \\',
        '  --out experiments/scout_execution_reuse/diagnostic_data',
        '```']
    (out/'PHYSICAL_FINDINGS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    findings=analyze(args.data)
    write(findings,args.out)
    print(json.dumps(dict(phases=findings['phases'],measured=findings['measured_totals'])))
