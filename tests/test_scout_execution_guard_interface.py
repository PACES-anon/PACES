"""Guard integration invariants; synthetic cases are not performance evidence."""
from copy import deepcopy
from contextlib import nullcontext
import gzip
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.scout_execution_guard import run
from experiments.scout_execution_guard.execution_audit import identical
from experiments.scout_execution_guard.plant import GuardMetrics, GUARD_COUNT_FIELDS
from experiments.scout_actuation import run as original
from scripts import scout_actuation_verify as verify


class GuardIntegrationTests(unittest.TestCase):
    def test_original_episode_and_population_are_preserved(self):
        self.assertIs(run.episode,original.episode)
        frozen=original.design.load_design(original.OLD/'inputs.json')
        for phase,count in (('development',24),('immediate',144),('measured',576)):
            self.assertEqual(run.schedule(frozen,phase),[j for j in original.schedule(frozen,phase)
                if j['interface']=='feedback'])
            self.assertEqual(len(run.schedule(frozen,phase)),count)
        self.assertEqual(tuple(GUARD_COUNT_FIELDS),verify.GUARD_FIELDS)

    def test_selection_must_bind_actual_defaults(self):
        with TemporaryDirectory() as temp,patch.object(run,'HERE',Path(temp)), \
                patch.object(run,'selection_evidence',return_value={}):
            with self.assertRaises(FileNotFoundError):run.guard_configuration()
            evidence=Path(temp)/'development_evidence';evidence.mkdir()
            defaults=run.inspect.signature(run.GuardedWheelGovernor.__init__).parameters
            selected=dict(chosen_hold_steps=defaults['hold_steps'].default,
                restoration_iterations=defaults['restoration_iterations'].default,
                constructor_reference_speed_reserve=defaults['reference_speed_reserve'].default,
                reference_speed_reserve_mps=.05,reference_reserve_policy='synthetic_test_policy',
                engineering_scope='synthetic admission only')
            original.save(evidence/'selection.json',selected)
            self.assertEqual(run.guard_configuration()['hold_steps'],selected['chosen_hold_steps'])
            selected['chosen_hold_steps']=99
            original.save(evidence/'selection.json',selected)
            with self.assertRaises(ValueError):run.guard_configuration()

    def test_engineering_evidence_hash_and_census_are_mandatory(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);here=root/'guard';evidence=here/'development_evidence';evidence.mkdir(parents=True)
            files=[here/'actuator.py',here/'development.py',evidence/'census.json',evidence/'source.py']
            for p in files:p.write_text(p.name)
            selected=dict(evidence_sha256={str(p.relative_to(root)):run.digest(p) for p in files[2:]},
                selected_actuator_sha256=run.digest(files[0]),development_entrypoint_sha256=run.digest(files[1]))
            with patch.object(run,'HERE',here),patch.object(run,'ROOT',root):
                self.assertEqual(run.selection_evidence(selected),selected['evidence_sha256'])
                files[-1].write_text('changed historical implementation')
                with self.assertRaises(ValueError):run.selection_evidence(selected)
                files[-1].write_text(files[-1].name)
                (evidence/'extra.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'census'):run.selection_evidence(selected)

    def test_complete_cache_and_status_comparison_rejects_structure_or_value_changes(self):
        state=dict(jacobian=np.eye(4),previous=np.arange(4.),nested=[True,None,dict(bound=0.)])
        self.assertTrue(identical(state,deepcopy(state)))
        variants=[]
        other=deepcopy(state);other['jacobian'][0,1]=1e-15;variants.append(other)
        other=deepcopy(state);other['nested'][0]=1;variants.append(other)
        other=deepcopy(state);other['unbound']='extra';variants.append(other)
        other=deepcopy(state);other['previous']=other['previous'].astype(np.float32);variants.append(other)
        for other in variants:self.assertFalse(identical(state,other))

    def test_computed_guard_failure_and_applied_failure_have_separate_census(self):
        result=SimpleNamespace(feasible=False,converged=False)
        diagnostics=dict(proposal_feasible=False,proposal_hold_feasible=False,proposal_converged=False,
            guard_rejected=True,restoration_attempted=True,restoration_succeeded=False,
            guard_exhausted=True,final_accepted=False,held_fallback_predicted_feasible=False)
        class Base:
            def reset(self,case):self.governor=SimpleNamespace(last_diagnostics=diagnostics)
            def control(self,*args,skip=False,**kwargs):return [0.]*4,1,None if skip else result
            def physical_step(self,command,prediction=None):pass
            def result(self,planning_ok=True):return dict(ordinary_result=True)
        class Probe(GuardMetrics,Base):pass
        probe=Probe();probe.reset(None)
        # First result is discarded by the sampled scheduler, not applied.
        probe.control(None,'feedback');probe.physical_step([0.]*4,None)
        probe.control(None,'feedback',skip=True);probe.physical_step([0.]*4,None)
        # Second computed result is an explicit unaccepted held fallback.
        probe.control(None,'feedback');probe.physical_step([0.]*4,result)
        counts=probe.result()['guard_counts']
        self.assertEqual(counts['computed_calls'],2)
        self.assertEqual(counts['failed_hold_calls'],2)
        self.assertEqual(counts['proposal_hold_infeasible_calls'],2)
        self.assertEqual(counts['applied_calls'],1)
        self.assertEqual(counts['applied_failed_hold_calls'],1)
        self.assertEqual(counts['applied_infeasible_calls'],1)


@unittest.skipUnless((run.ROOT/'build/reviewer-live-deps/scout/plant/model.xml').exists(),
                     'prepare the pinned official Scout physical model')
class NativeGuardReplayTests(unittest.TestCase):
    def test_final_guard_two_complete_episodes_match_serial_and_spawn(self):
        model=run.ROOT/'build/reviewer-live-deps/scout/plant/model.xml'
        proof=os.environ.get('SCOUT_GUARD_INTERFACE_PROOF_DIR')
        with (nullcontext(proof) if proof else TemporaryDirectory()) as temporary:
            root=Path(temporary).resolve()
            if proof:root.mkdir(parents=True,exist_ok=False)
            registration=root/'engineering_registration.json'
            run.registration(registration,model)
            _,frozen=run.check_registration(registration)
            cases={c['case_id']:c for c in frozen['cases']}
            scheduled=run.schedule(frozen,'development')
            # Complete engineering episodes, not a synthetic or partial census
            # presented as formal 24-start admission.
            selected=[scheduled[0],scheduled[-1]]
            data=root/'data';data.mkdir()
            probe,template=run.Probe(model),run.make_template()
            controller=run.Controller(template,'fixed',12)
            rows=[run.episode(probe,controller,template,cases[j['case_id']],j) for j in selected]
            archive=data/run.RAW
            with gzip.open(archive,'wt') as stream:
                for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
            runtime=run.runtime()
            run.save(data/'protocol.json',dict(phase='development',archive_sha256=run.digest(archive),
                registration_sha256=run.digest(registration),guard_configuration=run.guard_configuration(probe.governor),
                model_manifest=probe.manifest,runtime_before=runtime))
            with self.assertRaisesRegex(ValueError,'campaign'):run.load_archive(data,registration)
            jobs=verify.make_jobs(rows,verify.GUARD_STUDY)
            auditor=verify.attributed_probe_type(run.AUDIT_PROBE)(model)
            serial=[verify.replay_record(j,auditor,template,cases[j['key']['case_id']],run.episode) for j in jobs]
            for record in serial:
                self.assertTrue(record['passed'],record.get('error'))
                self.assertEqual(record['maximum_observation_error'],0.)
                for field in ('cache_identity_checks','guard_identity_checks','audited_control_calls'):
                    self.assertEqual(record['execution_audit'][field],4000)
            out=root/'parallel';out.mkdir();(out/'shards').mkdir()
            config=dict(out=str(out),data=str(data),registration=str(registration),model=str(model),cores=None,
                runtime=runtime,study_module=verify.GUARD_STUDY,model_manifest=probe.manifest,
                source_hashes=verify.source_hashes(data,registration,verify.GUARD_STUDY))
            context=multiprocessing.get_context('spawn')
            processes=[context.Process(target=verify.worker,args=(i,[job],config)) for i,job in enumerate(jobs)]
            for process in processes:process.start()
            for process in processes:process.join(timeout=90)
            self.assertTrue(all(p.exitcode==0 for p in processes))
            paths,evidence=[],[]
            for i,job in enumerate(jobs):
                directory=out/'shards'/f'worker-{i:02d}'
                path=directory/'records.jsonl.gz';manifest=run.read(directory/'manifest.json')
                verify.validate_worker(manifest,[job],i,processes[i].pid,config,path)
                paths.append(path);evidence.append(manifest)
            merged=root/'parallel_records.jsonl.gz'
            checked=verify.merge_shards(jobs,paths,merged)
            self.assertTrue(checked['passed'])
            with gzip.open(merged,'rt') as stream:parallel=list(map(json.loads,stream))
            self.assertEqual(serial,parallel)
            run.save(root/'engineering_summary.json',dict(formal_admission=False,
                scope='Two complete 8 s engineering episodes; original episode and independent spawned physical replay; no performance conclusion',
                guard_configuration=run.guard_configuration(probe.governor),cases=[j['case_id'] for j in selected],
                serial_spawn_exact=True,source_hashes=config['source_hashes'],worker_evidence=evidence,
                verification=checked))
            run.check_registration(registration)


if __name__=='__main__':unittest.main()
