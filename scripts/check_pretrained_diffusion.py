"""Single-scene integration and VRAM check for the pinned official PushT diffusion policy."""

import argparse
import csv
import hashlib
import importlib.metadata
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
from robot_agent.data_io import OUTPUTS
from robot_agent.pretrained_diffusion import MODEL_DIR, SOURCE_DIR, OfficialDiffusionAdapter, load_official_policy, set_reference_caches
from robot_agent.rollout import DEFAULT_CHECKPOINT, export_gif, timestamp, write_image
from scripts.evaluate_action_scales import assert_same_scene, write_json
from scripts.prepare_pretrained_diffusion import MODEL_SHA256, MODEL_SIZE, sha


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_provenance():
    provenance = read_json(MODEL_DIR / 'provenance.json')
    checkpoint = MODEL_DIR / 'model.safetensors'
    if checkpoint.stat().st_size != MODEL_SIZE or sha(checkpoint) != MODEL_SHA256:
        raise ValueError('Official checkpoint digest mismatch.')
    for name, digest in provenance['source_files_sha256'].items():
        if sha(SOURCE_DIR / name) != digest:
            raise ValueError(f'Pinned official source changed: {name}')
    for name, digest in provenance['model_files_sha256'].items():
        if sha(MODEL_DIR / name) != digest:
            raise ValueError(f'Official metadata changed: {name}')
    return provenance


def run_scene(policy, folder, seed, sampler_seed, max_steps, save_gif=True, save_video=True, verbose=True, *,
              execution_steps=None):
    if save_gif and not save_video:
        raise ValueError('GIF preview requires video recording.')
    adapter = OfficialDiffusionAdapter(policy, execution_steps)
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(sampler_seed)
    device = next(policy.parameters()).device
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    denoiser_calls = [0]
    handle = policy.diffusion.unet.register_forward_hook(lambda *args: denoiser_calls.__setitem__(0, denoiser_calls[0] + 1))
    env = gym.make('gym_pusht/PushT-v0', obs_type='pixels_agent_pos', render_mode='rgb_array',
                   observation_width=96, observation_height=96, visualization_width=384, visualization_height=384)
    writer = None
    rows = []
    start = time.perf_counter()
    try:
        observation, info = env.reset(seed=seed)
        initial_position = observation['agent_pos'].copy()
        initial_pose = np.asarray(info['block_pose']).copy()
        initial_coverage = float(env.unwrapped._get_coverage())
        initial_hash = hashlib.sha256(observation['pixels'].tobytes()).hexdigest()
        initial_state = np.r_[initial_position, initial_pose].tolist()
        frame = env.render()
        write_image(folder / 'initial.png', frame)
        write_image(folder / 'observation_initial.png', observation['pixels'])
        fps = float(env.unwrapped.control_hz)
        if save_video:
            writer = cv2.VideoWriter(str(folder / 'rollout.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame.shape[1], frame.shape[0]))
            if not writer.isOpened():
                raise RuntimeError('Cannot create the reference rollout video.')
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        fields = ['step', 'before_x', 'before_y', 'raw_target_x', 'raw_target_y', 'target_x', 'target_y',
                  'after_x', 'after_y', 'block_x', 'block_y', 'block_angle', 'coverage', 'reward', 'success',
                  'terminated', 'truncated', 'action_clipped', 'plan_id', 'plan_start_observation_step',
                  'plan_action_index', 'generated_action_index', 'input_previous_observation_step',
                  'input_current_observation_step', 'current_observation_step', 'plan_generated',
                  'select_action_latency_seconds', 'history_queue_verified', 'official_action_queue_verified',
                  'denoising_forward_calls']
        with (folder / 'trajectory.csv').open('w', newline='', encoding='utf-8') as stream:
            output = csv.DictWriter(stream, fieldnames=fields); output.writeheader()
            stop_reason = 'step_limit'
            for step in range(max_steps):
                before = observation['agent_pos'].copy()
                count = denoiser_calls[0]
                raw, trace = adapter.select_action(observation, step)
                evaluations = denoiser_calls[0] - count
                if evaluations != (policy.diffusion.num_inference_steps if trace['plan_generated'] else 0):
                    raise ValueError('The denoising call count disagrees with the official action cache.')
                action, _, clipped = scale_and_clip_action(before, raw, 1., env.action_space.low, env.action_space.high)
                if not env.action_space.contains(action):
                    raise ValueError('Action bounds mismatch.')
                observation, reward, terminated, truncated, info = env.step(action)
                position = observation['agent_pos']
                coverage = float(info['coverage'])
                success = bool(info['is_success'])
                if success != (coverage > .95):
                    raise ValueError('Success threshold mismatch with local evaluation.')
                pose = info['block_pose']
                row = {'step': step+1, 'before_x': float(before[0]), 'before_y': float(before[1]),
                       'raw_target_x': float(raw[0]), 'raw_target_y': float(raw[1]),
                       'target_x': float(action[0]), 'target_y': float(action[1]),
                       'after_x': float(position[0]), 'after_y': float(position[1]),
                       'block_x': float(pose[0]), 'block_y': float(pose[1]), 'block_angle': float(pose[2]),
                       'coverage': coverage, 'reward': float(reward), 'success': success,
                       'terminated': bool(terminated), 'truncated': bool(truncated), 'action_clipped': clipped,
                       **trace, 'denoising_forward_calls': evaluations}
                output.writerow(row); stream.flush(); rows.append(row)
                if writer is not None:
                    writer.write(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))
                if verbose and (trace['plan_generated'] or terminated or truncated):
                    print(f"Seed {seed} step {step+1:03d} | coverage {coverage:.4f} | plan {trace['plan_id']} | planning {trace['select_action_latency_seconds']:.3f}s", flush=True)
                if terminated or truncated:
                    stop_reason = 'success' if success else ('environment_truncated' if truncated else 'environment_terminated')
                    break
        write_image(folder / 'final.png', env.render())
        write_image(folder / 'observation_final.png', observation['pixels'])
        (folder / 'plans.json').write_text(json.dumps(adapter.plans, indent=2), encoding='utf-8')
        wall = time.perf_counter() - start
        summary = {'seed': seed, 'sampler_seed': sampler_seed, 'checkpoint': str(MODEL_DIR / 'model.safetensors'),
                   'schema_version': 3, 'output_dir': str(folder.resolve()), 'policy': 'model',
                   'model': 'OfficialPretrainedDiffusionPolicy', 'observation_mode': 'two_frame', 'history_steps': 2,
                   'execution_steps': adapter.execution_steps, 'action_horizon': 16, 'policy_calls': adapter.plan_id,
                   'action_delta_scale': 1.0, 'final_position': [rows[-1]['after_x'], rows[-1]['after_y']],
                   'final_block_pose': [rows[-1]['block_x'], rows[-1]['block_y'], rows[-1]['block_angle']],
                   'final_reward': rows[-1]['reward'], 'max_reward': max(r['reward'] for r in rows),
                   'initial_position': initial_position.tolist(), 'initial_block_pose': initial_pose.tolist(),
                   'initial_state': initial_state, 'initial_image_sha256': initial_hash,
                   'initial_coverage': initial_coverage, 'environment_max_steps': env.spec.max_episode_steps,
                   'initial_success': initial_coverage > .95, 'requested_steps': max_steps,
                   'steps_executed': len(rows), 'success': rows[-1]['success'], 'stop_reason': stop_reason,
                   'final_coverage': rows[-1]['coverage'], 'max_coverage': max(initial_coverage, *[r['coverage'] for r in rows]),
                   'coverage_gain': rows[-1]['coverage']-initial_coverage, 'action_clipped_steps': sum(r['action_clipped'] for r in rows),
                   'select_action_calls': len(rows), 'diffusion_plans': adapter.plan_id,
                   'denoiser_forward_calls': denoiser_calls[0], 'control_hz': fps, 'simulation_seconds': len(rows)/fps,
                   'wall_seconds_including_checks_and_video': wall,
                   'first_plan_latency_seconds': adapter.plans[0]['latency_seconds'],
                   'mean_plan_latency_seconds': float(np.mean([p['latency_seconds'] for p in adapter.plans])),
                   'max_plan_latency_seconds': max(p['latency_seconds'] for p in adapter.plans),
                   'peak_torch_cuda_allocated_mib': torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                   'peak_torch_cuda_reserved_mib': torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None,
                   'history_queue_verified_every_step': all(r['history_queue_verified'] for r in rows),
                   'absolute_action_cache_verified_every_step': all(r['official_action_queue_verified'] for r in rows),
                   'video_frames': len(rows)+1 if save_video else 0, 'video_fps': fps,
                   'video': 'rollout.mp4' if save_video else None, 'gif_preview': 'rollout_preview.gif' if save_gif else None,
                   'trajectory': 'trajectory.csv',
                   'dtype': str(next(policy.parameters()).dtype), 'parameters_updated': False,
                   'scope': 'A single fixed-scene integration example; not a success-rate estimate or matched training comparison.'}
        if adapter.plan_id != math.ceil(len(rows)/adapter.execution_steps) or denoiser_calls[0] != 100*adapter.plan_id:
            raise ValueError('Action and denoising horizons are inconsistent.')
    finally:
        handle.remove()
        env.close()
        if writer is not None:
            writer.release()
    if save_gif:
        export_gif(folder / 'rollout.mp4')
    write_json(folder / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=[100])
    parser.add_argument('--sampler-seed', type=int, default=42)
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--no-gif', action='store_true')
    args = parser.parse_args(argv)
    set_reference_caches()
    if min(args.max_steps,args.cpu_threads) < 1 or args.max_steps > 300 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use unique scenes and a positive horizon no greater than the reference 300-step limit.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available; use --device cpu.')
    torch.set_num_threads(args.cpu_threads)
    provenance = validate_provenance()
    folder = (args.output_dir or OUTPUTS / 'pretrained_diffusion_checks' / f'check_{timestamp()}').resolve()
    folder.mkdir(parents=True, exist_ok=False)
    old_hash = sha(DEFAULT_CHECKPOINT)
    protocol = {'seeds': args.seeds, 'sampler_seed_per_scene': args.sampler_seed, 'max_steps': args.max_steps,
                'device': args.device, 'cpu_threads': args.cpu_threads, 'checkpoint_sha256': MODEL_SHA256,
                'model_revision': provenance['model_revision'], 'source_revision': provenance['source_revision'],
                'observation_horizon': 2, 'prediction_horizon': 16, 'execution_horizon': 8,
                'denoising_steps': 100, 'dtype': 'float32', 'amp': False, 'training_performed': False,
                'default_baseline': str(DEFAULT_CHECKPOINT), 'default_baseline_sha256': old_hash,
                'scope': 'External pretrained capability reference. Training split and budget differ from local models.',
                'local_reserved_test_evaluated': False}
    write_json(folder / 'protocol.json', protocol)
    write_json(folder / 'provenance_snapshot.json', provenance)
    versions = {name: importlib.metadata.version(name) for name in ('torch','torchvision','diffusers','huggingface-hub','safetensors','draccus','gym-pusht')}
    versions['gpu'] = torch.cuda.get_device_name(0) if args.device=='cuda' else None
    versions['cuda_total_mib'] = torch.cuda.get_device_properties(0).total_memory/2**20 if args.device=='cuda' else None
    write_json(folder / 'runtime_environment.json', versions)
    write_json(folder / 'experiment.json', {'status':'loading','training_performed':False})
    print('Official pretrained integration check:', folder, flush=True)
    try:
        policy, details = load_official_policy(device=args.device)
        write_json(folder / 'model_inspection.json', details)
        print('Strictly loaded parameters:', details['parameters'], '| FP32 | 100 DDPM steps per plan', flush=True)
        episodes = []
        for seed in args.seeds:
            summary = run_scene(policy, folder/f'seed_{seed}', seed, args.sampler_seed, args.max_steps, not args.no_gif)
            old = OUTPUTS / 'action_sequence_experiments/sequence_20261117_130830_664464/evaluation/sequence_execute1' / f'seed_{seed}/summary.json'
            if old.is_file():
                assert_same_scene(read_json(old), summary)
                summary['initial_scene_matches_local_reference'] = True
                write_json(folder/f'seed_{seed}/summary.json', summary)
            episodes.append(summary)
        if sha(MODEL_DIR/'model.safetensors') != MODEL_SHA256 or sha(DEFAULT_CHECKPOINT) != old_hash:
            raise ValueError('A checkpoint changed during inference.')
        report = {'status':'complete', 'training_performed':False, 'episodes':episodes,
                  'official_checkpoint_unchanged':True, 'default_baseline_unchanged':True,
                  'local_reserved_test_evaluated':False}
        write_json(folder/'experiment.json', report)
        print('Integration completed:', folder, flush=True)
        for row in episodes:
            print(f"seed={row['seed']} success={row['success']} steps={row['steps_executed']} final_coverage={row['final_coverage']:.4f} peak_allocated_mib={row['peak_torch_cuda_allocated_mib']}", flush=True)
    except Exception as error:
        write_json(folder/'experiment.json', {'status':'failed','error':repr(error),'training_performed':False})
        raise
    return folder


if __name__ == '__main__':
    main()
