"""Pre-freeze semantic integration smoke; never formal performance evidence.

Each isolated arm executes one complete near-goal episode and one reset request.
The first episode request and the reset request must preserve all complete float
arrays after transport. Parent-side replay uses recorded delivery times, not a
second solver call. Outputs and all failed checks are archived before raising.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from experiments.shared_face import audit_policy, controller, design, report, run, workers
from experiments.execution_tail import audit as numerical
from experiments.fixed_nmpc import run as physical


def bits(value):
    array = np.asarray(value, dtype=np.float64)
    return {"shape":list(array.shape), "sha256":hashlib.sha256(array.tobytes()).hexdigest()}


def write(path, value):
    path.write_text(json.dumps(physical.safe_json(value),indent=2,allow_nan=False)+'\n')


def files(directory):
    extensions={'.so','.json','.c','.h'}
    return {str(p.relative_to(directory)):workers.digest(p) for p in sorted(directory.rglob('*'))
            if p.is_file() and p.suffix in extensions}


def semantic_smoke(hop, generated, out):
    generated,out=Path(generated),Path(out)
    if out.exists() or generated.exists():
        raise FileExistsError('Use fresh smoke output and generated directories')
    out.mkdir(parents=True)
    frozen_sources=run.sources()
    runtimes=workers.runtime_provenance()
    state=np.asarray(physical.backend.GOAL,dtype=float).copy()
    state[:3] += np.asarray([.015,-.01,.008])
    initial_bits=bits(state)
    plant=physical.physical.plant(Path(hop))
    active={};results={};first_outputs={};raw={};all_checks={};built={}
    write(out/'registration.json',{'role':__doc__,'sources':frozen_sources,
        'runtime_provenance':runtimes,'x0':state.tolist(),'state_float64':initial_bits,
        'hop_revision':physical.physical.HOP_COMMIT,'plant_sha256':physical.physical.SYSTEMS_SHA256,
        'script_sha256':workers.digest(__file__),'cpu_affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        'cases':'One near-goal numerical smoke per arm; no formal start or performance selection'})
    try:
        for mode in design.MODES:
            config=run.mode_configuration(mode,controller.SHARED_FACE_CONFIG)
            active[mode]=workers.Worker(mode,config,generated,hop,runtimes)
            worker=active[mode];role=workers.role_for(mode)
            directory=generated/'isolated'/role/mode
            built[mode]={'directory':str(directory),'files':files(directory)}
            metadata=worker.metadata
            runtime=metadata['worker_runtime_attestation']
            expected=runtimes['dependencies'][role]['runtime']
            checks={
                'real_distinct_worker_pid':metadata['worker_pid']==worker.process.pid and metadata['worker_pid']!=os.getpid(),
                'correct_runtime_role':metadata['worker_runtime_role']==role,
                'registered_dependency':metadata['worker_dependency_sha256']==runtimes['dependencies'][role]['sha256'],
                'registered_binary_manifest':runtime['manifest_sha256']==runtimes['dependencies'][role]['runtime_sha256'],
                'actual_loaded_library_paths':all(runtime['libraries'][name]==[str(Path(path).resolve())]
                                                   for name,path in expected['library_paths'].items()),
                'same_single_numerical_thread':set(metadata['worker_threads'].values())=={'1'},
                'same_affinity':metadata['worker_affinity']==(sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None),
                'mode_owned_generated_directory':directory.is_dir() and bool(built[mode]['files']),
            }
            audit_policy.check_metadata(mode,metadata,controller.SHARED_FACE_CONFIG)
            episode=worker.episode(state,'nominal',50,immediate=False)
            first=episode['plans'][0]
            checks.update({
                'whole_episode_completed':episode['completed'] and episode['elapsed_ticks']==design.TICKS,
                'whole_episode_structure':len(episode['states'])==design.TICKS+1 and len(episode['motors'])==design.TICKS and len(episode['plans'])==design.RELEASES,
                'whole_episode_success':episode['success'] and episode['exit'] is None,
                'no_invalid_or_applied_violation':episode['invalid_requests']==episode['applied_violating_motor_samples']==0,
                'first_observation_float64_preserved':bits(first['state'])==initial_bits,
                'all_complete_request_timers':all(run.timing_valid(p) for p in episode['plans'] if p['delivery_status']!='busy'),
                'episode_transport_encloses_planning':episode['worker_roundtrip_ns']>=sum(p.get('wall_ns',0) for p in episode['plans']),
            })
            worker.reset()
            direct=worker.timed_request(state,0)
            first_outputs[mode]=direct
            complete_fields=('queue','raw_queue','raw_controls','states','nominal_states','residuals')
            vectors={key:{'episode_first':bits(first.get(key)), 'reset_request':bits(direct.get(key))}
                     for key in complete_fields}
            checks['all_complete_float_arrays_preserved']=all(v['episode_first']==v['reset_request'] for v in vectors.values())
            checks['selected_horizon_and_scalars_preserved']=all(first.get(key)==direct.get(key) for key in
                ('T','J','solver_nominal_J','common_rollout_J','status','converged','iteration_limit'))
            n=direct.get('T',-1)
            shapes={key:bits(direct.get(key))['shape'] for key in complete_fields}
            checks['complete_shapes']=(shapes=={'queue':[n,4],'raw_queue':[n,4],'raw_controls':[n,4],
                'states':[n+1,12],'nominal_states':[n+1,12],'residuals':[4]})
            checks['standalone_complete_timer']=run.timing_valid(direct) and direct['worker_roundtrip_ns']>=direct['wall_ns']
            # Replay every motor/state using the recorded planning clock. No
            # solver or random disturbance is sampled in this independent host.
            recorded=iter(episode['plans'])
            def replay_request(observation,elapsed):
                plan=next(recorded)
                assert bits(observation)==bits(plan['state'])
                assert elapsed==plan['elapsed_stages']
                return plan
            replay=physical.simulate(plant,replay_request,state,'nominal',50,immediate=False)
            checks['complete_episode_float64_replay']=(bits(replay['states'])==bits(episode['states']) and
                                                      bits(replay['motors'])==bits(episode['motors']))
            checks['actual_installation_replay']=replay['installed']==episode['installed']
            checks['physical_cost_replay']=bits(replay['observed_cost'])==bits(episode['observed_cost'])
            # Exercise the new report adapter on actual complete worker data.
            annotated=episode|{'phase':'primary','cohort':'development','condition':'nominal',
                'case_id':'smoke_near_goal_nominal','start_id':'smoke_near_goal','mode':mode,
                'horizon':30 if mode=='fixed_refined' else None,'budget_ms':50,'x0':state.tolist()}
            compact=report.compact(annotated)
            aggregated=report.aggregate([compact])
            checks['report_adapter_census']=(aggregated['episodes']==1 and aggregated['scheduled']==design.RELEASES and
                aggregated['submitted']==len([p for p in episode['plans'] if p['delivery_status']!='busy']))
            raw[mode]={'metadata':metadata,'episode':annotated,'request':direct,'replay':replay,'report':aggregated}
            results[mode]={'checks':checks,'vectors':vectors,'metadata':metadata,
                           'generated_file_count':len(built[mode]['files'])}
            all_checks[mode]=all(checks.values())
            print(mode+': '+str(all_checks[mode]),flush=True)
        whole=numerical.compare(first_outputs['full'],first_outputs['paces'],full_reference=True)
        all_checks['new_full_paces_complete_output']=whole['bitwise']
        previous=numerical.compare(first_outputs['previous_paces'],first_outputs['paces'])
        all_checks['previous_new_complete_output']=previous['bitwise']
        all_checks['all_arms_use_same_avx']=all(v.metadata['worker_runtime_attestation']['target']=='AVX'
                                             for v in active.values())
        all_checks['mode_pids_distinct']=len({v.metadata['worker_pid'] for v in active.values()})==len(design.MODES)
        all_checks['generation_files_not_overwritten']=all(files(Path(item['directory']))==item['files'] for item in built.values())
        all_checks['sources_unchanged']=run.sources()==frozen_sources
        all_checks['runtimes_unchanged']=workers.runtime_provenance()==runtimes
        result={'verified':all(all_checks.values()),'checks':all_checks,'arms':results,
            'new_full_paces':whole,'previous_new':previous,'source_hashes':frozen_sources,'generated_artifacts':built,
            'scope':'Semantic integration only. Four near-goal episodes and four reset requests are not formal performance observations.'}
        write(out/'summary.json',result)
        with gzip.open(out/'observations.jsonl.gz','wt') as stream:
            for mode in design.MODES:
                stream.write(json.dumps(physical.safe_json({'mode':mode,**raw[mode]}),allow_nan=False,separators=(',',':'))+'\n')
        if not result['verified']:
            raise AssertionError('Worker semantic integration failed; all checks archived')
        return result
    finally:
        for worker in active.values():
            worker.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hop',type=Path,required=True)
    parser.add_argument('--generated',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=semantic_smoke(args.hop,args.generated,args.out)
    print(json.dumps({'verified':result['verified'],'checks':result['checks']},indent=2))
