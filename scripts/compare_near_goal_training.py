"""Compare matched fine-tuning with near-goal PushT teacher demonstrations."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from statistics import mean

import gymnasium as gym
import gym_pusht
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.local_diffusion import DROP_TAIL
from robot_agent.policy_inputs import make_policy_dataset
from robot_agent.pretrained_diffusion import MODEL_DIR, load_official_policy
from robot_agent.rollout import timestamp
from scripts.check_pretrained_diffusion import validate_provenance
from scripts.compare_cnn_recovery_training import BASE_RUN, RecoveryActionSequences, collate, fine_tune
from scripts.compare_diffusion_recovery_training import BATCH_SIZE, LR, RECOVERY_SLOTS, UPDATES
from scripts.compare_handoff_recovery_sampling import read_csv, tensor_sha
from scripts.compare_iterative_recovery import EXECUTION_STEPS, rollouts, schedule, verify_training
from scripts.evaluate_action_scales import assert_same_scene, write_csv, write_json
from scripts.evaluate_diffusion_handoff import (Case, MAX_STEPS, capture_frame, image_hash,
                                               replay_rows, replay_to_fork, run_takeovers)
from scripts.evaluate_diffusion_recovery_training import run_cnn_takeovers, summarize
from scripts.evaluate_light_act import read_json, sha
from scripts.prepare_pretrained_diffusion import MODEL_SHA256


START = OUTPUTS / 'cnn_recovery_training/recovery_prefixes_20261121_104950_054760/seed_81/with_prefix'
REFERENCE = OUTPUTS / 'batch_evaluations/batch_20261117_185004_515063/model'
TRAINING_SEEDS = (111, 121, 131)
TRAIN_NEAR_SEEDS = list(range(12800, 12836))
TEST_NEAR_SEEDS = list(range(12900, 12930))
TEST_RESET_SEEDS = list(range(13000, 13030))
KINDS = {'angle': '位置接近、朝向偏', 'position': '朝向接近、位置偏', 'mixed': '位置和朝向都偏'}
GOAL = (256.0, 256.0, math.pi / 4)
TEACHER_SEEDS = (42, 43)
MIN_CLIPS_PER_KIND = 4
LABELS = {'starting_policy': '微调前', 'original_only': '只用原示范', 'near_goal': '加入近目标示范'}


@dataclass(frozen=True)
class NearGoalCase:
    seed: int
    state: tuple
    kind: str
    fork_step: int = 0


def make_env():
    return gym.make('gym_pusht/PushT-v0', obs_type='pixels_agent_pos', render_mode='rgb_array',
                    observation_width=96, observation_height=96, visualization_width=384, visualization_height=384)


def pose_errors(pose):
    return math.dist(pose[:2], GOAL[:2]), abs(math.degrees(math.remainder(pose[2] - GOAL[2], math.tau)))


def generate_states(seeds):
    """Generate controlled pose errors and accept them by their actual simulator state."""
    if len(seeds) % len(KINDS):
        raise ValueError('Expected equal scenario budgets for the three pose error types.')
    cases = []
    env = make_env()
    try:
        env.reset(seed=seeds[0])
        center_of_gravity = env.unwrapped.block.center_of_gravity
        for index, seed in enumerate(seeds):
            kind = tuple(KINDS)[index // (len(seeds) // len(KINDS))]
            rng = np.random.default_rng(seed)
            radius_limits, angle_limits = {'angle': ((0, 5), (10, 27)),
                                           'position': ((12, 28), (0, 3)),
                                           'mixed': ((8, 23), (9, 22))}[kind]
            for _ in range(300):
                bearing, side = rng.uniform(-math.pi, math.pi, size=2)
                position = np.array(GOAL[:2]) + rng.uniform(*radius_limits) * np.array((math.cos(bearing), math.sin(bearing)))
                angle = GOAL[2] + math.radians(rng.uniform(*angle_limits) * rng.choice([-1, 1]))
                pusher = position + rng.uniform(40, 155) * np.array((math.cos(side), math.sin(side)))
                # The legacy reset sets position first, then rotates around the center of gravity.
                requested_position = position + np.asarray(center_of_gravity.rotated(angle) - center_of_gravity)
                state = (*map(float, pusher), *map(float, requested_position), angle)
                _, info = env.reset(seed=seed, options={'reset_to_state': state})
                world = env.unwrapped
                gap = min(shape.point_query(world.agent.position).distance for shape in world.block.shapes) - 15
                coverage = world._get_coverage()
                pos_error, angle_error = pose_errors(info['block_pose'])
                actual = {'angle': pos_error <= 6 and angle_error >= 9,
                          'position': pos_error >= 10 and angle_error <= 4,
                          'mixed': pos_error >= 8 and angle_error >= 8}[kind]
                if 10 <= gap <= 45 and .58 <= coverage <= .88 and actual:
                    cases.append(NearGoalCase(seed, state, kind))
                    break
            else:
                raise ValueError(f'Could not generate the planned near-goal state for scene {seed}.')
    finally:
        env.close()
    return cases


def restore_near_goal(case, stack):
    env = make_env()
    stack.callback(env.close)
    obs, info = env.reset(seed=case.seed, options={'reset_to_state': case.state})
    fingerprint = image_hash(obs)
    fork = {'step': 0, 'coverage': float(env.unwrapped._get_coverage()),
            'state': np.r_[obs['agent_pos'], info['block_pose']].tolist(),
            'previous_frame_sha256': fingerprint, 'current_frame_sha256': fingerprint,
            'replay_max_absolute_error': 0.0}
    return env, obs, obs, info, fork


def near_controls(cases, output):
    controls, inventory = {}, []
    for case in cases:
        with ExitStack() as stack:
            env, _, observation, _, fork = restore_near_goal(case, stack)
            _, _, terminated, truncated, info = env.step(observation['agent_pos'].astype(np.float32))
            # These reset states start at rest and outside contact, so holding does not change coverage.
            if terminated or truncated or not math.isclose(float(info['coverage']), fork['coverage'], abs_tol=1e-12):
                raise ValueError('The generated near-goal state did not start at rest.')
        d, angle = pose_errors(fork['state'][2:])
        controls[case.seed] = {'fork': fork, 'final_coverage': fork['coverage'], 'success': False}
        inventory.append({'seed': case.seed, 'category': case.kind, 'initial_coverage': fork['coverage'],
                          'position_error': d, 'angle_error_degrees': angle, 'reset_state': case.state})
    write_csv(output, inventory)
    return controls


def save_clip(target, fork, steps, frames):
    target.mkdir(parents=True)
    pixels, positions = zip(*frames, strict=True)
    write_csv(target / 'trajectory.csv', steps)
    np.savez_compressed(target / 'observations.npz', pixels=np.stack(pixels), pusher_xy=np.stack(positions),
                        observation_steps=np.arange(fork - 1, int(steps[-1]['step']) + 1))


def export_archived(folder):
    folder.mkdir()
    clips = []
    pins = {}
    for path in sorted(REFERENCE.glob('seed_*')):
        summary_path, trace_path = path / 'summary.json', path / 'trajectory.csv'
        episode = read_json(summary_path)
        if episode['model'] != 'OfficialPretrainedDiffusionPolicy' or not episode['success']:
            continue
        rows = read_csv(trace_path)
        fork_step = next((int(row['step']) for row in rows if .65 <= float(row['coverage']) <= .85
                          and math.hypot(float(row['block_x']) - 256, float(row['block_y']) - 256) <= 20), None)
        if fork_step is None or len(rows) - fork_step <= DROP_TAIL:
            continue
        case = Case(episode['seed'], fork_step, path, episode, rows)
        suffix = rows[fork_step:]
        with ExitStack() as stack:
            env, before, current, info, fork = replay_to_fork(case, stack)
            frames = [capture_frame(before), capture_frame(current)]
            for row in suffix:
                _, current, info, _ = replay_rows(env, current, info, [row])
                frames.append(capture_frame(current))
        if not info['is_success'] or not math.isclose(info['coverage'], episode['final_coverage'], abs_tol=1e-12):
            raise ValueError('An archived success did not replay.')
        sampler = episode['sampler_seed_for_batch']
        save_clip(folder / f'sampler_{sampler}' / f'seed_{case.seed}', fork_step, suffix, frames)
        clips.append({'seed': case.seed, 'sampler_seed': sampler, 'fork_step': fork_step, 'fork_coverage': fork['coverage'],
                      'teacher_final': float(info['coverage']), 'teacher_success': True, 'teacher_steps': len(suffix)})
        pins.update({p: sha(p) for p in (summary_path, trace_path)})
    write_csv(folder / 'paired_results.csv', clips)
    return len(clips), pins


def collect_teacher(folder, cases, controls):
    folder.mkdir()
    policy, _ = load_official_policy(device='cuda')
    categories = {case.seed: case.kind for case in cases}
    trials, used = [], {}
    for sampler in TEACHER_SEEDS:
        counts = Counter(categories[seed] for seed in used)
        candidates = [case for case in cases if case.seed not in used and (sampler == TEACHER_SEEDS[0]
                       or counts[case.kind] < MIN_CLIPS_PER_KIND)]
        if not candidates:
            break
        # Keep the same bounded batch size that the archived CUDA evaluator used successfully.
        for i in range(0, len(candidates), 18):
            group = candidates[i:i + 18]
            results = run_takeovers(policy, group, controls, folder, sampler, restore_case=restore_near_goal)
            for row in results:
                seed = row['seed']
                row['category'] = categories[seed]
                trials.append(row)
                if row['teacher_success'] and row['teacher_steps'] > DROP_TAIL:
                    used[seed] = row
        print(f'Teacher sampler {sampler}: {dict(Counter(categories[seed] for seed in used))}', flush=True)
    del policy
    torch.cuda.empty_cache()
    write_csv(folder / 'teacher_trials.csv', trials)
    if not used:
        raise ValueError('The teacher produced no usable near-goal demonstrations.')
    write_csv(folder / 'paired_results.csv', list(used.values()))
    return {'attempts': len(trials), 'successes': sum(row['teacher_success'] for row in trials),
            'usable': len(used), 'by_category': dict(Counter(categories[seed] for seed in used))}


def train_groups(folder, start, base, archive, generated, labels, validation):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    checkpoints = {'starting_policy': start}
    saved = torch.load(start, map_location='cpu', weights_only=True)
    archive_labels = {clip['seed']: 'archive' for clip in archive.episodes}
    mixed = ConcatDataset([base, archive, generated])
    for seed in TRAINING_SEEDS:
        stage = folder / f'seed_{seed}'
        stage.mkdir()
        original, experimental = schedule(base, [(archive, archive_labels), (generated, labels)], 1, seed=seed)
        if not torch.equal(original[:, :-RECOVERY_SLOTS], experimental[:, :-RECOVERY_SLOTS]):
            raise ValueError('Original training draws differ between groups.')
        write_json(stage / 'schedule.json', {'original_sha256': tensor_sha(original),
                                             'experiment_sha256': tensor_sha(experimental),
                                             'matched_original_samples': BATCH_SIZE - RECOVERY_SLOTS})
        for label, dataset, batches, slots in (('original_only', base, original, 0),
                                                ('near_goal', mixed, experimental, RECOVERY_SLOTS)):
            print(f'Training seed {seed}, {label}.', flush=True)
            fine_tune(saved, dataset, validation, batches, stage / label, slots, seed=seed)
            path = stage / label / 'last.pt'
            verify_training(path)
            checkpoints[f'seed_{seed}_{label}'] = path
    return checkpoints


def evaluate(folder, cases, controls, checkpoints):
    near = {case.seed: {'seed': case.seed, 'category': case.kind, 'initial_coverage': controls[case.seed]['fork']['coverage']}
            for case in cases}
    resets = {seed: {'seed': seed} for seed in TEST_RESET_SEEDS}
    for label, checkpoint in checkpoints.items():
        print(f'Evaluating {label} on {len(cases)} near-goal poses and {len(TEST_RESET_SEEDS)} regular resets.', flush=True)
        destination = folder / 'evaluation' / label
        destination.mkdir(parents=True)
        rows = run_cnn_takeovers(checkpoint, cases, controls, destination / 'near_goal', label,
                                 {'execution_steps': EXECUTION_STEPS, 'evaluation_max_steps': MAX_STEPS},
                                 restore_case=restore_near_goal)
        for row in rows:
            near[row['seed']].update({f'{label}_success': row[f'{label}_success'], f'{label}_final': row[f'{label}_final'],
                                      f'{label}_peak': row[f'{label}_peak_after_fork']})
        episodes = rollouts(checkpoint, TEST_RESET_SEEDS, destination / 'reset')
        if label == 'starting_policy':
            originals = episodes
        for first, other in zip(originals, episodes, strict=True):
            assert_same_scene(first, other)
            resets[other['seed']].update({f'{label}_success': other['success'], f'{label}_final': other['final_coverage'],
                                          f'{label}_peak': other['max_coverage']})
    write_csv(folder / 'evaluation' / 'near_goal_pairs.csv', list(near.values()))
    write_csv(folder / 'evaluation' / 'reset_pairs.csv', list(resets.values()))
    return {'near_goal': {label: summarize(list(near.values()), label) for label in checkpoints},
            'from_reset': {label: summarize(list(resets.values()), label) for label in checkpoints},
            'near_goal_by_category': {kind: {label: summarize([row for row in near.values() if row['category'] == kind], label)
                                             for label in checkpoints} for kind in KINDS}}


def report(folder, collected, archived, results):
    rows = []
    for family, metrics in results.items():
        if family == 'near_goal_by_category':
            continue
        for seed in TRAINING_SEEDS:
            row = {'evaluation': family, 'training_seed': seed}
            for label in ('original_only', 'near_goal'):
                stats = metrics[f'seed_{seed}_{label}']
                row.update({f'{label}_{key}': value for key, value in stats.items()})
            rows.append(row)
    write_csv(folder / 'training_seed_pairs.csv', rows)
    lines = [
        '# PushT 近目标微调', '',
        f"训练复用 {archived['clips']} 段官方仿真回放，导出 {archived['anchors']} 个八步动作窗口。"
        f"新建的 36 个采集初态中，教师产生 {collected['usable']} 段可训练的成功轨迹，共 {collected['anchors']} 个窗口。", '',
        '两个组每个种子从同一份起始权重进行 1,620 次更新。实验组每批保留 14 个原示范样本，'
        '另外两个分别来自历史官方回放和新近目标采集。对照组使用 16 个原示范。', '',
        '近目标评测使用 30 个预设的独立位置与角度组合，普通开局使用另外 30 个独立仿真种子。', '',
        '| 评测 | 训练种子 | 成功（原示范 / 加近目标） | 平均最终覆盖率（原示范 / 加近目标） |',
        '|---|---:|---:|---:|',
    ]
    for row in rows:
        name = '近目标开局' if row['evaluation'] == 'near_goal' else '普通开局'
        original, near = row['original_only_successes'], row['near_goal_successes']
        n = row['original_only_scenes']
        lines.append(f"| {name} | {row['training_seed']} | {original}/{n} / {near}/{n} | "
                     f"{row['original_only_mean_final']:.2%} / {row['near_goal_mean_final']:.2%} |")
    lines.extend(['', '三个训练种子复用相同的评测场景。', '',
                  '[近目标逐场结果](evaluation/near_goal_pairs.csv) · [普通开局逐场结果](evaluation/reset_pairs.csv) · '
                  '[按种子对照](training_seed_pairs.csv) · [汇总和类别结果](comparison.json)', ''])
    (folder / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
    return rows


def main():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if not torch.cuda.is_available():
        raise RuntimeError('The existing CUDA runtime is required.')
    torch.set_num_threads(1)
    validate_provenance()
    start = START / 'last.pt'
    verify_training(start)
    manifest, policy_config = BASE_RUN / 'data_manifest.json', PROJECT / 'policy_config.json'
    pinned = {path: sha(path) for path in (start, manifest, policy_config, MODEL_DIR / 'model.safetensors')}
    if pinned[MODEL_DIR / 'model.safetensors'] != MODEL_SHA256:
        raise ValueError('Unexpected cached teacher checkpoint.')
    ids = TRAIN_NEAR_SEEDS + TEST_NEAR_SEEDS + TEST_RESET_SEEDS
    if len(set(ids)) != len(ids):
        raise ValueError('Near-goal scenarios overlap across training and evaluation.')
    folder = OUTPUTS / 'cnn_recovery_training' / f'near_goal_{timestamp()}'
    folder.mkdir()
    write_json(folder / 'protocol.json', {'training_seeds': TRAINING_SEEDS, 'collection_seeds': TRAIN_NEAR_SEEDS,
                                          'test_near_goal_seeds': TEST_NEAR_SEEDS, 'test_reset_seeds': TEST_RESET_SEEDS,
                                          'near_goal_coverage_range': [.58, .88], 'categories': KINDS, 'start': str(start),
                                          'updates': UPDATES, 'batch_size': BATCH_SIZE, 'learning_rate': LR,
                                          'execution_steps': EXECUTION_STEPS, 'max_steps': MAX_STEPS,
                                          'teacher_sampler_seeds': TEACHER_SEEDS})
    print('Near-goal demonstration comparison:', folder, flush=True)
    count, reference_pins = export_archived(folder / 'archived')
    pinned.update(reference_pins)
    config = torch.load(start, map_location='cpu', weights_only=True)['config']
    archive = RecoveryActionSequences(folder / 'archived', config['position_scale'])
    print(f'Replayed {count} archived near-goal clips, {len(archive)} valid windows.', flush=True)
    train = generate_states(TRAIN_NEAR_SEEDS)
    test = generate_states(TEST_NEAR_SEEDS)
    train_controls = near_controls(train, folder / 'collection_states.csv')
    test_controls = near_controls(test, folder / 'near_goal_test_states.csv')
    collected = collect_teacher(folder / 'generated', train, train_controls)
    generated = RecoveryActionSequences(folder / 'generated', config['position_scale'])
    collected['anchors'] = len(generated)
    write_json(folder / 'collection_summary.json', collected)
    base = make_policy_dataset('train', config, manifest)
    validation = DataLoader(make_policy_dataset('val', config, manifest), batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate, generator=torch.Generator().manual_seed(97))
    checkpoints = train_groups(folder, start, base, archive, generated, {case.seed: case.kind for case in train}, validation)
    results = evaluate(folder, test, test_controls, checkpoints)
    if any(sha(path) != digest for path, digest in pinned.items()):
        raise ValueError('An archived input changed during the experiment.')
    archived = {'clips': count, 'anchors': len(archive)}
    rows = report(folder, collected, archived, results)
    write_json(folder / 'comparison.json', {'status': 'complete', 'archived': archived, 'collected': collected,
                                            'by_training_seed': rows, **results,
                                            'checkpoint_sha256': {label: sha(path) for label, path in checkpoints.items()},
                                            'input_sha256': {str(path): digest for path, digest in pinned.items()}})
    print('Results:', folder / 'results.md', flush=True)
    return folder


if __name__ == '__main__':
    main()
