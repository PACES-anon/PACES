"""Integrity and real-plant replay checks; no performance conclusions."""
from copy import deepcopy
from contextlib import nullcontext, redirect_stderr
import gzip
import io
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import scout_actuation_verify as verify

MODEL = Path('build/reviewer-live-deps/scout/plant/model.xml')
REUSE_SMOKE = Path('build/scout-actuation/reuse-runner-smoke')


def fixture():
    rows = [dict(phase='measured', case_id='case', method='fixed', horizon=12,
        budget_ms=50, order='primary', interface=interface, completed=True,
        scheduled_releases=40, physics_ticks=4000,
        plans=[dict(cycle=i, release_ns=i*200_000_000, status='on_time',
                    wall_ns=1_000_000, reference_wall_ns=0, service_wall_ns=1_000_000,
                    completed_ns=i*200_000_000+1_000_100, modeled_duration_ns=1_000_100,
                    installed_tick=i*100+1) for i in range(40)],
        control_wall_ns=[100]*4000, control_cpu_ns=[80]*4000,
        control_overruns=0, control_skipped=0,
        inverse_infeasible=0, inverse_unconverged=0,
        violation_ticks=dict.fromkeys(verify.VIOLATIONS,0),
        **dict.fromkeys(verify.EXCESS_FIELDS.values(),0.),
        maximum_replay_observation_error=0., physics_trace_sha256='physics',
        applied_trace_sha256='four-wheel-commands') for interface in ('step', 'feedback')]
    jobs = verify.make_jobs(rows)
    records = [verify.replay_record(job, fake_audit_probe(job['row']), None, None,
        lambda *args, replay_row: deepcopy(replay_row)) for job in jobs]
    return rows, jobs, records


def fake_audit_probe(row):
    calls=row['physics_ticks']-row['control_skipped']
    n=calls if row['interface']=='feedback' else 0
    audit=dict(passed=True,errors=[],audited_control_calls=n,eligible_control_calls=n,
        feedback_calls=n,exact_feedback_calls=n,step_calls=calls-n,
        skipped_calls=row['control_skipped'],skipped_control_ticks=row['control_skipped'],
        live_state_checks=2*n,clone_state_checks=n,independent_next_step_checks=n,
        inverse_infeasible_calls=row['inverse_infeasible'],
        inverse_unconverged_calls=row['inverse_unconverged'],
        maximum_independent_next_step_error_mps=0.,computed_feedback_command_sha256='0'*64)
    attribution=verify.empty_attribution()
    attribution['feedback_updated' if n else 'legacy_step']['physics_ticks']=row['physics_ticks']
    audit['violation_attribution']=attribution
    return SimpleNamespace(execution_audit_result=lambda:deepcopy(audit))


def write_shard(path, records):
    with gzip.open(path, 'wt') as stream:
        for record in records:
            stream.write(json.dumps(record)+'\n')


class ReplayIntegrityTests(unittest.TestCase):
    def test_guard_status_identity_and_group_totals_are_bound(self):
        rows,_,_=fixture();row=rows[1]
        counts=dict.fromkeys(verify.GUARD_FIELDS,0)
        counts.update(computed_calls=4000,applied_calls=4000,rejected_calls=2,
            proposal_hold_infeasible_calls=2,
            restoration_attempted_calls=2,restoration_succeeded_calls=1,
            exhausted_calls=1,failed_hold_calls=1,applied_failed_hold_calls=1)
        row['guard_counts']=counts
        job=verify.make_jobs([row],verify.GUARD_STUDY)[0]
        audit=fake_audit_probe(row).execution_audit_result()
        audit.update(cache_identity_checks=4000,guard_identity_checks=4000,
            guard_counts=deepcopy(counts),guard_diagnostics_sha256='1'*64)
        probe=SimpleNamespace(execution_audit_result=lambda:deepcopy(audit))
        record=verify.replay_record(job,probe,None,None,lambda *a,replay_row:deepcopy(replay_row))
        self.assertTrue(record['passed'],record)
        groups={};verify.accumulate_attribution(groups,job,record)
        group=next(iter(groups.values()))
        self.assertEqual(group['guard_counts'],counts)
        self.assertEqual(group['guard_identity_checks'],4000)
        for field in ('guard_identity_checks','guard_counts','guard_diagnostics_sha256'):
            changed=deepcopy(record);changed['execution_audit'].pop(field)
            with self.subTest(field=field),self.assertRaises(ValueError):
                verify.validate_record(job,changed)
        changed=deepcopy(record)
        changed['execution_audit']['guard_counts']['failed_hold_calls']=0
        with self.assertRaises(ValueError):verify.validate_record(job,changed)

    def test_default_study_preserves_sequence_and_unknown_module_is_rejected(self):
        from experiments.scout_actuation import run
        from scripts.scout_actuation_execution import AuditedProbe
        required=['--data','data','--out','out','--registration','reg','--model','model']
        args=verify.argument_parser().parse_args(required)
        self.assertEqual(args.study_module,verify.DEFAULT_STUDY)
        self.assertIs(verify.load_study(),run)
        self.assertIs(verify.audit_probe_type(run),AuditedProbe)
        rows,jobs,_=fixture()
        self.assertEqual(jobs,verify.make_jobs(rows,args.study_module))
        with patch.object(verify.importlib,'import_module') as imported:
            with self.assertRaises(ValueError):verify.load_study('os')
            imported.assert_not_called()
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            verify.argument_parser().parse_args(required+['--study-module','os'])

    def test_new_study_requires_explicit_auditor_and_complete_cache_census(self):
        name='experiments.scout_execution_reuse.run'
        with self.assertRaises(ValueError):
            verify.audit_probe_type(SimpleNamespace(__name__=name))
        class ExplicitProbe:
            pass
        self.assertIs(verify.audit_probe_type(SimpleNamespace(__name__=name,AUDIT_PROBE=ExplicitProbe)),ExplicitProbe)
        rows,_,_=fixture()
        job=verify.make_jobs(rows[1:],name)[0]
        probe=fake_audit_probe(rows[1])
        missing=verify.replay_record(job,probe,None,None,lambda *a,replay_row:deepcopy(replay_row))
        self.assertFalse(missing['passed'])
        audit=probe.execution_audit_result()
        audit['cache_identity_checks']=4000
        probe.execution_audit_result=lambda:deepcopy(audit)
        record=verify.replay_record(job,probe,None,None,lambda *a,replay_row:deepcopy(replay_row))
        self.assertTrue(record['passed'])
        verify.validate_record(job,record)
        record['execution_audit']['cache_identity_checks']-=1
        with self.assertRaises(ValueError):verify.validate_record(job,record)

    def test_complete_episode_release_and_tick_census_and_unique_interfaces(self):
        rows, jobs, _ = fixture()
        self.assertNotEqual(jobs[0]['episode_sha256'], jobs[1]['episode_sha256'])
        variants = []
        x=deepcopy(rows);x.append(deepcopy(x[0]));variants.append(x)
        x=deepcopy(rows);x[0]['plans'].pop();variants.append(x)
        x=deepcopy(rows);x[0]['plans'][0]['release_ns']=1;variants.append(x)
        x=deepcopy(rows);x[0]['control_wall_ns'].pop();variants.append(x)
        x=deepcopy(rows);x[0]['completed']=False;variants.append(x)
        x=deepcopy(rows);x[0]['physics_ticks']=3999;variants.append(x)
        for selected in variants:
            with self.subTest(selected=selected[0]['interface']), self.assertRaises(ValueError):
                verify.make_jobs(selected)

    def test_replay_checks_every_field_trace_and_observation_tolerance(self):
        _, jobs, _ = fixture()
        for mutation in ('command_hash', 'timer', 'extra_field', 'error', 'exception'):
            def changed(*args, replay_row):
                row = deepcopy(replay_row)
                if mutation == 'command_hash': row['applied_trace_sha256']='changed'
                elif mutation == 'timer': row['control_cpu_ns'][-1] += 1
                elif mutation == 'extra_field': row['unbound']='changed'
                elif mutation == 'error': row[verify.DIAGNOSTIC]=1e-7
                else: raise RuntimeError('retained physical failure')
                return row
            with self.subTest(mutation=mutation):
                result=verify.replay_record(jobs[0],fake_audit_probe(jobs[0]['row']),None,None,changed)
                self.assertFalse(result['passed'])
                self.assertTrue(result['error'])

    def test_merge_rejects_missing_duplicate_reordered_changed_or_extra_results(self):
        _, jobs, records = fixture()
        variants = [records[:1], records[::-1], records+[records[-1]]]
        x=deepcopy(records);x[1]['index']=0;variants.append(x)
        x=deepcopy(records);x[0]['episode_sha256']='changed';variants.append(x)
        x=deepcopy(records);x[0]['applied_trace_sha256']='changed';variants.append(x)
        x=deepcopy(records);x[1]['execution_audit']['audited_control_calls']-=1;variants.append(x)
        for selected in variants:
            with self.subTest(indices=[r['index'] for r in selected]), TemporaryDirectory() as temp:
                root=Path(temp)
                write_shard(root/'a.gz',selected)
                with self.assertRaises(ValueError):
                    verify.merge_shards(jobs,[root/'a.gz'],root/'merged.gz')

    def test_complete_merge_preserves_failures_in_report_compatible_schema(self):
        _, jobs, records = fixture()
        for failed in (False, True):
            selected=deepcopy(records)
            if failed:
                selected[1]=dict(index=1,key=jobs[1]['key'],episode_sha256=jobs[1]['episode_sha256'],
                    expected_replay_sha256=jobs[1]['expected_replay_sha256'],passed=False,
                    error='recorded inverse replay failure')
            with self.subTest(failed=failed), TemporaryDirectory() as temp:
                root=Path(temp)
                write_shard(root/'a.gz',selected[:1]);write_shard(root/'b.gz',selected[1:])
                result=verify.merge_shards(jobs,[root/'a.gz',root/'b.gz'],root/'merged.gz')
                self.assertEqual(result['passed'],not failed)
                self.assertEqual(result['episodes'],2)
                self.assertEqual(len(result['failures']),int(failed))
                self.assertEqual(sum(g['episodes'] for g in result['attribution_groups']),2)
                self.assertEqual(sum(g['scheduled_physics_ticks'] for g in result['attribution_groups']),8000)
                self.assertEqual(sum(g['verified_physics_ticks'] for g in result['attribution_groups']),4000 if failed else 8000)
                self.assertEqual(sum(g['failed_episodes'] for g in result['attribution_groups']),int(failed))
                for group in result['attribution_groups']:
                    if group['complete_attribution']:
                        self.assertEqual(sum(c['physics_ticks'] for c in group['attribution'].values()),4000)
                        self.assertEqual(group['raw_violation_ticks'],dict.fromkeys(verify.VIOLATIONS,0))
                with gzip.open(root/'merged.gz','rt') as stream:
                    self.assertEqual(list(map(json.loads,stream)),selected)

    def test_independent_events_rebuild_debt_busy_late_and_unfinished_boundaries(self):
        rows, _, _ = fixture()
        debt=deepcopy(rows[0])
        debt['control_wall_ns'][:3]=[5_000_000,0,0]
        debt['control_cpu_ns'][:3]=[5_000_000,0,0]
        debt['control_overruns'],debt['control_skipped']=1,2
        debt['plans'][0].update(wall_ns=3_000_000,service_wall_ns=3_000_000,
            completed_ns=8_000_200,modeled_duration_ns=8_000_200,installed_tick=5)
        self.assertTrue(verify.verify_events(debt)['passed'])
        busy=deepcopy(rows[0])
        busy['plans'][0].update(wall_ns=250_000_000,service_wall_ns=250_000_000,
            completed_ns=250_012_600,modeled_duration_ns=250_012_600,status='late')
        busy['plans'][0].pop('installed_tick')
        busy['plans'][1]=dict(cycle=1,release_ns=200_000_000,status='busy')
        busy['plans'][-1].update(wall_ns=300_000_000,service_wall_ns=300_000_000,status='unfinished')
        for key in ('completed_ns','modeled_duration_ns','installed_tick'):
            busy['plans'][-1].pop(key)
        self.assertTrue(verify.verify_events(busy)['passed'])
        for source, mutation in ((debt,'skip'),(debt,'arrival'),(busy,'busy'),(busy,'unfinished')):
            changed=deepcopy(source)
            if mutation=='skip':changed['control_wall_ns'][1]=1
            elif mutation=='arrival':changed['plans'][0]['installed_tick']-=1
            elif mutation=='busy':changed['plans'][1]['status']='late'
            else:changed['plans'][-1]['status']='on_time'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                verify.verify_events(changed)

    def test_grouped_attribution_sums_nonzero_counts_and_retains_raw_maxima(self):
        rows,_,_=fixture()
        selected=[deepcopy(rows[1]),deepcopy(rows[1])]
        for i,row in enumerate(selected,1):
            row['case_id']=f'case-{i}'
            row['violation_ticks']=dict.fromkeys(verify.VIOLATIONS,i)
            row['inverse_infeasible']=i
            for key,field in verify.EXCESS_FIELDS.items():row[field]=i*(.01 if 'speed' in key else .1)
        jobs=verify.make_jobs(selected)
        records=[]
        for job in jobs:
            row=job['row'];audit=fake_audit_probe(row).execution_audit_result()
            cell=audit['violation_attribution']['feedback_updated']
            cell['violation_ticks']=deepcopy(row['violation_ticks'])
            cell['maximum_excess']={key:row[field] for key,field in verify.EXCESS_FIELDS.items()}
            cell['applied_infeasible_calls']=row['inverse_infeasible']
            probe=SimpleNamespace(execution_audit_result=lambda value=audit:deepcopy(value))
            record=verify.replay_record(job,probe,None,None,lambda *a,replay_row:deepcopy(replay_row))
            self.assertTrue(record['passed'],record.get('error'));records.append(record)
        with TemporaryDirectory() as temp:
            root=Path(temp);write_shard(root/'a.gz',records)
            result=verify.merge_shards(jobs,[root/'a.gz'],root/'all.gz')
            self.assertTrue(result['passed'])
            self.assertEqual(len(result['attribution_groups']),1)
            group=result['attribution_groups'][0]
            self.assertTrue(group['complete_attribution'])
            self.assertEqual(group['raw_violation_ticks'],dict.fromkeys(verify.VIOLATIONS,3))
            cell=group['attribution']['feedback_updated']
            self.assertEqual(cell['physics_ticks'],8000)
            self.assertEqual(cell['violation_ticks'],group['raw_violation_ticks'])
            self.assertEqual(cell['maximum_excess'],{key:selected[1][field] for key,field in verify.EXCESS_FIELDS.items()})
            self.assertEqual(cell['applied_infeasible_calls'],3)

    def test_violation_attribution_records_actual_updated_held_and_legacy_ticks(self):
        import numpy as np
        class PhysicalFixture:
            def reset(self,case):
                self.dt=.002
                self.robot=SimpleNamespace(data=SimpleNamespace(qvel=np.zeros(4)),
                                           _wheels=np.arange(4),radius=1.)
                self.counts=dict.fromkeys(verify.VIOLATIONS,0)
            def observe(self):
                v=self.robot.data.qvel
                return np.r_[0.,0.,0.,v[:2].mean(),v[2:].mean()]
            def physical_step(self,command,prediction=None):
                before=self.robot.data.qvel.copy()
                self.robot.data.qvel[:]=command
                side_before=before.reshape(2,2).mean(axis=1)
                side_after=np.asarray(command).reshape(2,2).mean(axis=1)
                metrics=(np.max(abs(side_after)),np.max(abs(side_after-side_before))/self.dt,
                         np.max(abs(command)),np.max(abs(command-before))/self.dt)
                for key,value,bound in zip(verify.VIOLATIONS,metrics,(.75,1.,.75,1.)):
                    self.counts[key]+=int(value>bound)
            def execution_audit_result(self):return {}
        wrapped=verify.attributed_probe_type(PhysicalFixture)
        seen=set()
        for category in verify.CATEGORIES:
            probe=wrapped();probe.reset(None)
            probe._interface='step' if category=='legacy_step' else 'feedback'
            prediction=SimpleNamespace(feasible=False,converged=False) if category=='feedback_updated' else None
            probe.physical_step(np.ones(4),prediction)
            attribution=probe.execution_audit_result()['violation_attribution']
            row=dict(interface=probe._interface,phase='measured',physics_ticks=1,
                     control_overruns=int(category=='feedback_held'),control_skipped=0,
                     inverse_infeasible=int(prediction is not None),inverse_unconverged=int(prediction is not None),
                     violation_ticks=dict.fromkeys(verify.VIOLATIONS,1),
                     **{field:(.25 if 'speed' in key else 499.) for key,field in verify.EXCESS_FIELDS.items()})
            verify.validate_attribution(row,attribution)
            self.assertEqual(attribution[category]['violation_ticks'],dict.fromkeys(verify.VIOLATIONS,1))
            self.assertEqual(attribution[category]['applied_infeasible_calls'],int(prediction is not None))
            self.assertTrue(all(cell['physics_ticks']==0 for key,cell in attribution.items() if key!=category))
            changed=deepcopy(attribution);changed[category]['violation_ticks']['motor_acceleration']=0
            with self.assertRaises(ValueError):verify.validate_attribution(row,changed)
            changed=deepcopy(attribution);changed[category]['maximum_excess']['motor_speed']=.251
            with self.assertRaises(ValueError):verify.validate_attribution(row,changed)
            seen.add(category)
        self.assertEqual(seen,set(verify.CATEGORIES))


@unittest.skipUnless(MODEL.exists(), 'prepare the pinned Scout model first')
class NativeSpawnReplayTests(unittest.TestCase):
    def test_spawned_real_plant_replay_equals_serial_and_detects_native_model_tampering(self):
        from experiments.scout_actuation import run
        from scripts.scout_actuation_execution import AuditedProbe
        registration = run.HERE/'registration.json'
        _, frozen = run.check_registration(registration)
        case = frozen['cases'][0]
        probe, template = verify.attributed_probe_type(AuditedProbe)(MODEL), run.make_template()

        def synthetic_request(controller, template, guidance, observation):
            x=guidance(observation)
            return dict(requested_x0=x.tolist(),guidance_phase=guidance.phase,
                        T=12,J=1.,queue=[[.1,.1]]*12,wall_ns=0,cpu_ns=0)

        rows=[]
        with patch.object(run, 'request', side_effect=synthetic_request):
            for interface in ('step','feedback'):
                job=dict(phase='measured',case_id=case['case_id'],method='fixed',horizon=12,
                         budget_ms=50,order='primary',interface=interface)
                rows.append(run.episode(probe,None,template,case,job))
        jobs=verify.make_jobs(rows)
        serial=[verify.replay_record(job,probe,template,case,run.episode) for job in jobs]
        self.assertTrue(all(record['passed'] for record in serial))
        with TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';out=root/'verify'
            data.mkdir();out.mkdir();(out/'shards').mkdir()
            write_shard(data/'episodes.jsonl.gz',rows)
            (data/'protocol.json').write_text('{}')
            config=dict(out=str(out),data=str(data),registration=str(registration),
                model=str(MODEL.resolve()),cores=None,runtime=run.runtime(),
                model_manifest=probe.manifest,source_hashes=verify.source_hashes(data,registration))
            ctx=multiprocessing.get_context('spawn')
            processes=[ctx.Process(target=verify.worker,args=(i,[job],config)) for i,job in enumerate(jobs)]
            for process in processes: process.start()
            for process in processes: process.join(timeout=90)
            self.assertTrue(all(p.exitcode==0 for p in processes))
            records=[]
            for i,job in enumerate(jobs):
                directory=out/'shards'/f'worker-{i:02d}'
                manifest=verify.original.read(directory/'manifest.json')
                path=directory/'records.jsonl.gz'
                verify.validate_worker(manifest,[job],i,processes[i].pid,config,path)
                with gzip.open(path,'rt') as stream: records.extend(map(json.loads,stream))
                for mutation in ('model','native','affinity'):
                    changed=deepcopy(manifest)
                    if mutation=='model': changed['model_manifest']={}
                    elif mutation=='native': changed['runtime_after']['native_sha256']={}
                    else: changed['runtime_after']['affinity']=[9999]
                    with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                        verify.validate_worker(changed,[job],i,processes[i].pid,config,path)
            self.assertEqual(serial,records)


@unittest.skipUnless(MODEL.exists() and (REUSE_SMOKE/'episodes.jsonl.gz').exists(),
                     'prepare the pinned model and two-episode reuse engineering smoke first')
class NativeReuseSmokeReplayTests(unittest.TestCase):
    def test_new_module_two_complete_smoke_episodes_replay_serial_and_spawn_exactly(self):
        name='experiments.scout_execution_reuse.run'
        run=verify.load_study(name)
        registration=run.HERE/'registration.json'
        _,frozen=run.check_registration(registration)
        meta=run.read(REUSE_SMOKE/'protocol.json')
        verify.original._runtime_equal(run.runtime(),meta['runtime_before'])
        with gzip.open(REUSE_SMOKE/'episodes.jsonl.gz','rt') as stream:
            rows=list(map(json.loads,stream))
        self.assertEqual(len(rows),2)
        self.assertEqual(len(run.schedule(frozen,'development')),24)
        # This local loader is deliberately NOT formal archive admission.
        # The engineering smoke has no complete development population.
        with self.assertRaises(ValueError):run.load_archive(REUSE_SMOKE,registration)
        jobs=verify.make_jobs(rows,name)
        probe,template=verify.attributed_probe_type(verify.audit_probe_type(run))(MODEL),run.make_template()
        self.assertEqual(probe.manifest,meta['model_manifest'])
        cases={c['case_id']:c for c in frozen['cases']}
        serial=[verify.replay_record(j,probe,template,cases[j['key']['case_id']],run.episode) for j in jobs]
        for record in serial:
            self.assertTrue(record['passed'],record.get('error'))
            self.assertEqual(record['maximum_observation_error'],0.)
            for key in ('cache_identity_checks','audited_control_calls','eligible_control_calls'):
                self.assertEqual(record['execution_audit'][key],4000)
        proof=os.environ.get('SCOUT_REUSE_REPLAY_PROOF_DIR')
        with (nullcontext(proof) if proof else TemporaryDirectory()) as temp:
            root=Path(temp)
            if proof:root.mkdir(parents=True,exist_ok=False)
            out=root/'parallel';out.mkdir();(out/'shards').mkdir()
            config=dict(out=str(out),data=str(REUSE_SMOKE.resolve()),registration=str(registration),
                model=str(MODEL.resolve()),cores=None,runtime=run.runtime(),study_module=name,
                model_manifest=probe.manifest,source_hashes=verify.source_hashes(REUSE_SMOKE,registration,name))
            context=multiprocessing.get_context('spawn')
            processes=[context.Process(target=verify.worker,args=(i,[job],config)) for i,job in enumerate(jobs)]
            for process in processes:process.start()
            for process in processes:process.join(timeout=90)
            self.assertTrue(all(p.exitcode==0 for p in processes))
            paths,evidence=[],[]
            for i,job in enumerate(jobs):
                directory=out/'shards'/f'worker-{i:02d}'
                path=directory/'records.jsonl.gz'
                manifest=verify.original.read(directory/'manifest.json')
                verify.validate_worker(manifest,[job],i,processes[i].pid,config,path)
                paths.append(path);evidence.append(manifest)
            merged=root/'parallel_records.jsonl.gz'
            result=verify.merge_shards(jobs,paths,merged)
            self.assertTrue(result['passed'])
            with gzip.open(merged,'rt') as stream:parallel=list(map(json.loads,stream))
            self.assertEqual(serial,parallel)
            write_shard(root/'serial_records.jsonl.gz',serial)
            run.check_registration(registration)
            verify.original.save_new(root/'engineering_summary.json',dict(
                scope='Two retained engineering smoke episodes; direct record and spawned-worker validation only',
                formal_admission=False,formal_development_episodes=24,observed_episodes=2,
                source_protocol_registration_sha256=meta['registration_sha256'],
                study_module=name,source_hashes=config['source_hashes'],
                serial_spawn_exact=True,cache_checks_per_episode=[4000,4000],
                serial_records_sha256=verify.original.digest(root/'serial_records.jsonl.gz'),
                parallel_records_sha256=verify.original.digest(merged),workers_evidence=evidence,
                replay_result=result))


if __name__ == '__main__':
    unittest.main()
