"""Offline cached Diffusion Policy: fixed-population batched inference and hold-position comparison."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import gymnasium as gym
import gym_pusht
import numpy as np
import torch

from robot_agent.action_scaling import scale_and_clip_action
from robot_agent.current_policy import LEGACY_CHECKPOINT
from robot_agent.data_io import OUTPUTS
from robot_agent.failure_analysis import index_batch_failures
from robot_agent.pretrained_diffusion import MODEL_DIR, OfficialDiffusionAdapter, load_official_policy, set_reference_caches
from robot_agent.rollout import export_gif, run_episode, timestamp, write_image
from scripts.check_pretrained_diffusion import validate_provenance
from scripts.evaluate_action_scales import assert_same_scene, write_csv, write_json
from scripts.prepare_pretrained_diffusion import MODEL_SHA256, sha


def run_chunk(policy, folder, seeds, max_steps, sampler_seed, save_video=True, verbose=True, *,
              checkpoint=MODEL_DIR / 'model.safetensors', model_name='OfficialPretrainedDiffusionPolicy',
              execution_steps=None):
    adapter = OfficialDiffusionAdapter(policy, execution_steps)
    execution_steps = adapter.execution_steps
    torch.manual_seed(sampler_seed)
    device = next(policy.parameters()).device
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    envs, states, writers, streams, tables = [], [], [], [], []
    initial, observations = [], []
    start = time.perf_counter()
    denoising = [0]
    select_action_seconds = 0.0
    handle = policy.diffusion.unet.register_forward_hook(lambda *args: denoising.__setitem__(0,denoising[0]+1))
    try:
        for seed in seeds:
            directory = folder / 'model' / f'seed_{seed}'
            directory.mkdir(parents=True, exist_ok=False)
            env = gym.make('gym_pusht/PushT-v0', obs_type='pixels_agent_pos', render_mode='rgb_array',
                           observation_width=96, observation_height=96, visualization_width=384, visualization_height=384)
            envs.append(env)
            observation, info = env.reset(seed=seed)
            observations.append(observation)
            image = env.render()
            write_image(directory / 'initial.png', image)
            initial.append({'initial_position': observation['agent_pos'].tolist(), 'initial_block_pose': list(info['block_pose']),
                            'initial_state': np.r_[observation['agent_pos'],info['block_pose']].tolist(),
                            'initial_coverage': float(env.unwrapped._get_coverage()),
                            'initial_image_sha256': hashlib.sha256(observation['pixels'].tobytes()).hexdigest(),
                            'environment_max_steps': env.spec.max_episode_steps})
            writer = None
            if save_video:
                writer = cv2.VideoWriter(str(directory/'rollout.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10.,(384,384))
                if not writer.isOpened():
                    raise RuntimeError('Cannot write model video.')
                writer.write(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            writers.append(writer)
            states.append({'active':True,'rows':[],'stop_reason':'step_limit','directory':directory})
            streams.append((directory/'trajectory.csv').open('w',newline='',encoding='utf-8'))
            tables.append(None)
        for step in range(max_steps):
            if not any(state['active'] for state in states):
                break
            calls = denoising[0]
            actions, trace = adapter.select_actions(observations,step)
            calls = denoising[0]-calls
            select_action_seconds += trace['select_action_latency_seconds']
            if calls != (100 if trace['plan_generated'] else 0):
                raise ValueError('DDPM/cache call count mismatch.')
            for slot,(env,state) in enumerate(zip(envs,states)):
                if not state['active']:
                    continue  # Freeze terminal observations; never step/reset a finished scene.
                before = observations[slot]['agent_pos'].copy()
                raw = actions[slot]
                action,scaled,clipped = scale_and_clip_action(before,raw,1.,env.action_space.low,env.action_space.high)
                observation,reward,terminated,truncated,info = env.step(action)
                observations[slot] = observation
                coverage = float(info['coverage'])
                success = bool(info['is_success'])
                if success != (coverage > .95) or not env.action_space.contains(action):
                    raise ValueError('Success threshold or action bounds mismatch.')
                position,pose = observation['agent_pos'],info['block_pose']
                row = {'step':step+1,'before_x':float(before[0]),'before_y':float(before[1]),
                       'raw_target_x':float(raw[0]),'raw_target_y':float(raw[1]),
                       'scaled_target_x':float(scaled[0]),'scaled_target_y':float(scaled[1]),
                       'target_x':float(action[0]),'target_y':float(action[1]),
                       'after_x':float(position[0]),'after_y':float(position[1]),
                       'block_x':float(pose[0]),'block_y':float(pose[1]),'block_angle':float(pose[2]),
                       'reward':float(reward),'coverage':coverage,'success':success,'terminated':bool(terminated),
                       'truncated':bool(truncated),'action_clipped':clipped,'action_delta_scale':1.,**trace,
                       'batch_slot':slot,'denoising_calls_for_whole_batch':calls}
                if tables[slot] is None:
                    tables[slot] = csv.DictWriter(streams[slot],fieldnames=list(row)); tables[slot].writeheader()
                tables[slot].writerow(row); streams[slot].flush(); state['rows'].append(row)
                if writers[slot] is not None:
                    writers[slot].write(cv2.cvtColor(env.render(),cv2.COLOR_RGB2BGR))
                if terminated or truncated:
                    state['active'] = False
                    state['stop_reason'] = 'success' if success else ('environment_truncated' if truncated else 'environment_terminated')
                    if verbose:
                        print(f"Finished seed {seeds[slot]} | success={success} | steps={step+1} | coverage={coverage:.4f}",flush=True)
            if trace['plan_generated'] and verbose:
                print(f"Batch step {step+1:03d} | active {sum(state['active'] for state in states)}/{len(seeds)} | plan {trace['plan_id']} | {trace['select_action_latency_seconds']:.2f}s",flush=True)
        results = []
        for slot,(env,state,seed) in enumerate(zip(envs,states,seeds)):
            rows = state['rows']; first = initial[slot]
            write_image(state['directory']/'final.png',env.render())
            plans = [{**plan,'raw_absolute_targets':plan['raw_absolute_targets'][slot]} for plan in adapter.plans if plan['observation_step'] < len(rows)]
            (state['directory']/'plans.json').write_text(json.dumps(plans,indent=2),encoding='utf-8')
            summary = {'schema_version':3,'output_dir':str(state['directory'].resolve()),'policy':'model',
                       'checkpoint':str(checkpoint),'model':model_name,
                       'observation_mode':'two_frame','history_steps':2,'execution_steps':execution_steps,'action_horizon':16,
                       'seed':seed,'sampler_seed_for_batch':sampler_seed,'batch_seeds':seeds,'batch_slot':slot,
                       'requested_steps':max_steps,'steps_executed':len(rows),'stop_reason':state['stop_reason'],
                       'success':rows[-1]['success'],'initial_success':first['initial_coverage']>.95,**first,
                       'final_coverage':rows[-1]['coverage'],'max_coverage':max(first['initial_coverage'],*[r['coverage'] for r in rows]),
                       'coverage_gain':rows[-1]['coverage']-first['initial_coverage'],
                       'final_position':[rows[-1]['after_x'],rows[-1]['after_y']],
                       'final_block_pose':[rows[-1]['block_x'],rows[-1]['block_y'],rows[-1]['block_angle']],
                       'final_reward':rows[-1]['reward'],'max_reward':max(r['reward'] for r in rows),
                       'action_delta_scale':1.,'action_clipped_steps':sum(r['action_clipped'] for r in rows),
                       'policy_calls':len(plans),'select_action_calls':len(rows),'denoising_steps_per_plan':100,
                       'whole_batch_denoiser_forward_calls':denoising[0],
                       'video':'rollout.mp4' if save_video else None,'gif_preview':None,'trajectory':'trajectory.csv',
                       'video_frames':len(rows)+1 if save_video else 0,'video_fps':10.,'parameters_updated':False,
                       'peak_torch_cuda_allocated_mib':torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                       'stochastic_protocol':'one global seeded RNG per fixed batch; batch composition affects sampled trajectories'}
            if len(plans) != math.ceil(len(rows)/execution_steps):
                raise ValueError('Episode plan count mismatch.')
            write_json(state['directory']/'summary.json',summary); results.append(summary)
        stats = {'seeds':seeds,'sampler_seed':sampler_seed,'batch_size':len(seeds),'batch_plan_calls':adapter.plan_id,
                 'batch_denoiser_calls':denoising[0],'wall_seconds':time.perf_counter()-start,
                 'execution_steps':execution_steps,'select_action_seconds':select_action_seconds,
                 'planning_seconds':sum(plan['latency_seconds'] for plan in adapter.plans),
                 'terminal_observations_frozen':True,'terminated_scenes_never_stepped_again':True}
        return results,stats
    finally:
        handle.remove()
        for stream in streams: stream.close()
        for writer in writers:
            if writer is not None: writer.release()
        for env in envs: env.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(100,110))+list(range(200,220)))
    parser.add_argument('--max-steps',type=int,default=300)
    parser.add_argument('--batch-size',type=int,default=30)
    parser.add_argument('--sampler-seed',type=int,default=42)
    parser.add_argument('--execution-steps',type=int,choices=range(1,9),default=8)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--cpu-threads',type=int,default=1)
    parser.add_argument('--no-video',action='store_true')
    parser.add_argument('--gif',action='store_true')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args(argv)
    if len(set(args.seeds))!=len(args.seeds) or not args.seeds or min(args.max_steps,args.batch_size,args.cpu_threads)<1 or args.max_steps>300:
        parser.error('Use nonempty unique seeds and positive sizes; max steps <=300.')
    if args.gif and args.no_video: parser.error('GIF requires videos.')
    set_reference_caches();torch.set_num_threads(args.cpu_threads)
    provenance=validate_provenance()
    folder=(args.output_dir or OUTPUTS/'batch_evaluations'/f'batch_{timestamp()}').resolve()
    folder.mkdir(parents=True,exist_ok=False)
    old_hash=sha(LEGACY_CHECKPOINT)
    report={'schema_version':2,'batch_id':folder.name,'status':'loading','checkpoint':str(MODEL_DIR/'model.safetensors'),
            'checkpoint_sha256':MODEL_SHA256,'seeds':args.seeds,'max_steps':args.max_steps,'policies':['model','hold_position'],
            'policy_backend':'pretrained_diffusion','batch_size':args.batch_size,'sampler_seed':args.sampler_seed,
            'execution_steps':args.execution_steps,
            'sampling_protocol':'global RNG seeded with sampler_seed + batch index; fixed batch slots, terminal slots frozen',
            'device':args.device,'dtype':'float32','denoising_steps':100,'save_video':not args.no_video,'save_gif':args.gif,
            'episodes':[],'aggregate':{},'training_performed':False,'local_reserved_test_evaluated':False,
            'scope':'Repeated development scenes, external pretrained data/budget differ from local training.'}
    write_json(folder/'protocol.json',report.copy());write_json(folder/'batch_summary.json',report)
    write_json(folder/'provenance_snapshot.json',provenance)
    print('Offline diffusion batch:',folder,flush=True)
    try:
        policy,inspection=load_official_policy(device=args.device)
        write_json(folder/'model_inspection.json',inspection)
        chunks=[]
        for index,start in enumerate(range(0,len(args.seeds),args.batch_size)):
            chosen=args.seeds[start:start+args.batch_size]
            results,stats=run_chunk(policy,folder,chosen,args.max_steps,args.sampler_seed+index,not args.no_video,
                                    execution_steps=args.execution_steps)
            chunks.append(stats)
            for result in results:
                seed=result['seed']
                control=run_episode(checkpoint_path=LEGACY_CHECKPOINT,policy='hold_position',seed=seed,max_steps=args.max_steps,
                                    output_dir=folder/'hold_position'/f'seed_{seed}',save_video=False,verbose=False)
                assert_same_scene(control,result)
                old=OUTPUTS/'action_sequence_experiments/sequence_20261117_130830_664464/evaluation/sequence_execute1'/f'seed_{seed}/summary.json'
                if old.is_file(): assert_same_scene(json.loads(old.read_text(encoding='utf-8')),result)
                for item in (result,control):
                    directory=Path(item['output_dir'])
                    if args.gif and item['video']:
                        item['gif_preview']=export_gif(directory/item['video']).name
                        write_json(directory/'summary.json',item)
                    report['episodes'].append({'policy':item['policy'],'seed':seed,'steps':item['steps_executed'],
                        'success':item['success'],'initial_success':item['initial_success'],'initial_coverage':item['initial_coverage'],
                        'final_coverage':item['final_coverage'],'max_coverage':item['max_coverage'],'coverage_gain':item['coverage_gain'],
                        'stop_reason':item['stop_reason'],'episode_summary':str((directory/'summary.json').relative_to(folder)),
                        'video':str((directory/item['video']).relative_to(folder)) if item['video'] else None,
                        'gif_preview':str((directory/item['gif_preview']).relative_to(folder)) if item['gif_preview'] else None})
                report['status']='evaluating';write_json(folder/'batch_summary.json',report)
        for name in report['policies']:
            rows=[r for r in report['episodes'] if r['policy']==name]
            report['aggregate'][name]={'episodes':len(rows),'successes':sum(r['success'] for r in rows),
                'success_rate':sum(r['success'] for r in rows)/len(rows),
                'initially_successful_episodes':sum(r['initial_success'] for r in rows),
                'mean_steps':float(np.mean([r['steps'] for r in rows])),
                'mean_initial_coverage':float(np.mean([r['initial_coverage'] for r in rows])),
                'mean_final_coverage':float(np.mean([r['final_coverage'] for r in rows])),
                'mean_max_coverage':float(np.mean([r['max_coverage'] for r in rows])),
                'mean_coverage_gain':float(np.mean([r['coverage_gain'] for r in rows]))}
        if sha(MODEL_DIR/'model.safetensors')!=MODEL_SHA256 or sha(LEGACY_CHECKPOINT)!=old_hash:
            raise ValueError('A checkpoint changed.')
        report.update(status='complete',paired_initial_states_verified=True,checkpoint_unchanged=True,
                      legacy_checkpoint_unchanged=True,batch_runtime=chunks)
        write_csv(folder/'episodes.csv',report['episodes'])
        write_csv(folder/'comparison.csv',[{'policy':p,**v} for p,v in report['aggregate'].items()])
        write_json(folder/'batch_summary.json',report)
        failures=index_batch_failures(folder)
        print('Completed:',folder,flush=True)
        for name,row in report['aggregate'].items():
            print(f"{name}: success {row['successes']}/{row['episodes']} | final {row['mean_final_coverage']:.4f}",flush=True)
        print('Failure index:',folder/'analysis/failure_cases.json',flush=True)
    except Exception as error:
        report.update(status='failed',error=repr(error));write_json(folder/'batch_summary.json',report);raise
    return folder


if __name__=='__main__': main()
