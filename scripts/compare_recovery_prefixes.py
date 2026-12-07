"""Compare full recoveries with a mix of full and sustained-recovery prefixes."""

import hashlib
import math
import os
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.policy_inputs import make_policy_dataset
from robot_agent.rollout import timestamp
from scripts.compare_cnn_recovery_training import BASE_RUN, RecoveryActionSequences, collate, fine_tune
from scripts.compare_coverage_drop_recovery import START, TRAINING_SEEDS, select_drop_cases
from scripts.compare_diffusion_recovery_training import BATCH_SIZE, LR, RECOVERY_SLOTS, UPDATES
from scripts.compare_handoff_recovery_sampling import read_csv, recovery_progress, tensor_sha
from scripts.compare_iterative_recovery import evaluate, schedule, verify_training
from scripts.evaluate_action_scales import write_csv, write_json
from scripts.evaluate_light_act import read_json, sha


SOURCE = OUTPUTS / 'cnn_recovery_training/coverage_drop_20261121_094327_717623'
EVALUATION_SEEDS = list(range(12700, 12760))
ANCHOR_STEPS = (80, 100)
MIN_GAIN = .05
MIN_ADVANTAGE = .10
KINDS = ('full_only', 'with_prefix')


def qualified_prefix(teacher, student, fork_step, fork_coverage):
    gains, margins = [], []
    for horizon in ANCHOR_STEPS:
        if min(len(teacher), len(student)) < horizon:
            return None
        teach, original = teacher[horizon - 1], student[horizon - 1]
        if int(teach['step']) != int(original['step']) or int(teach['step']) != fork_step + horizon:
            raise ValueError('Teacher and student horizons do not match.')
        value = float(teach['coverage'])
        gains.append(value - fork_coverage)
        margins.append(value - float(original['coverage']))
    return (gains, margins) if min(gains) >= MIN_GAIN and min(margins) >= MIN_ADVANTAGE else None


def export_prefixes(collection, destination, successful_seeds):
    destination.mkdir()
    chosen = {}
    controls = read_json(collection / 'controls.json')
    for trial in read_csv(collection / 'teacher_trials.csv'):
        seed, sampler, fork = (int(trial[key]) for key in ('seed', 'sampler_seed', 'fork_step'))
        if seed in successful_seeds or trial['teacher_success'] == 'True':
            continue
        if trial['source_fork_verified'] != 'True':
            raise ValueError(f'Teacher did not have a verified handoff for scene {seed}.')
        folder = collection / f'sampler_{sampler}' / f'seed_{seed}'
        teacher = read_csv(folder / 'trajectory.csv')
        student_path = collection / 'student' / f'seed_{seed}' / 'trajectory.csv'
        student = read_csv(student_path)[fork:]
        state = controls[str(seed)]['fork']
        initial = float(trial['fork_coverage'])
        if state['step'] != fork or not math.isclose(initial, state['coverage'], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f'Incorrect archived prefix for scene {seed}.')
        scores = qualified_prefix(teacher, student, fork, initial)
        if scores is not None and (seed not in chosen or min(scores[1]) > min(chosen[seed][0][1])):
            chosen[seed] = (scores, trial, teacher[:ANCHOR_STEPS[-1]], folder, student_path)
    if not chosen:
        raise ValueError('No new source scene met the sustained-coverage criterion.')
    keep, evidence, pins = [], [], {}
    end = ANCHOR_STEPS[-1]
    for seed, (scores, row, trajectory, folder, student_path) in sorted(chosen.items()):
        sampler = int(row['sampler_seed'])
        target = destination / f'sampler_{sampler}' / f'seed_{seed}'
        target.mkdir(parents=True)
        write_csv(target / 'trajectory.csv', trajectory)
        obs = folder / 'observations.npz'
        with np.load(obs, allow_pickle=False) as states:
            frames = states['pixels'][:end + 2]
            fork = controls[str(seed)]['fork']
            for frame, key in zip(frames[:2], ('previous_frame_sha256', 'current_frame_sha256'), strict=True):
                if hashlib.sha256(frame.tobytes()).hexdigest() != fork[key]:
                    raise ValueError(f'Teacher frames differ from the replayed handoff for scene {seed}.')
            np.savez_compressed(target / 'observations.npz', pixels=frames, pusher_xy=states['pusher_xy'][:end + 2],
                                observation_steps=states['observation_steps'][:end + 2])
        keep.append({**row, 'teacher_steps': end, 'teacher_final': trajectory[-1]['coverage'], 'verified_prefix': True})
        evidence.append({'seed': seed, 'sampler_seed': sampler, 'fork_step': int(row['fork_step']),
                         'teacher_gain_80': scores[0][0], 'teacher_gain_100': scores[0][1],
                         'teacher_margin_80': scores[1][0], 'teacher_margin_100': scores[1][1],
                         'source_teacher_final': float(row['teacher_final']), 'prefix_end': end})
        pins.update({path: sha(path) for path in (student_path, folder / 'trajectory.csv', obs)})
    write_csv(destination / 'paired_results.csv', keep)
    write_csv(destination / 'selection.csv', evidence)
    return evidence, pins


def train_comparison(folder, start, base, full, prefix, validation, archived_comparison):
    original_labels = {clip['seed']: 'regression' for clip in full.episodes}
    prefix_labels = {clip['seed']: 'regression' for clip in prefix.episodes}
    control_sources = [(full, original_labels)]
    experimental_sources = [*control_sources, (prefix, prefix_labels)]
    all_data = ConcatDataset([base, full, prefix])
    initial = torch.load(start, map_location='cpu', weights_only=True)
    checkpoints = {'starting_policy': start}
    pinned = {}
    for seed in TRAINING_SEEDS:
        stage = folder / f'seed_{seed}'
        stage.mkdir()
        original, control = schedule(base, control_sources, 1, seed=seed)
        _, experimental = schedule(base, experimental_sources, 1, seed=seed)
        prior = SOURCE / f'seed_{seed}'
        protocol = read_json(prior / 'schedule.json')
        control_checkpoint = prior / 'coverage_drop' / 'last.pt'
        verify_training(control_checkpoint)
        expected = archived_comparison['checkpoint_sha256'][f'seed_{seed}_coverage_drop']
        if tensor_sha(original) != protocol['original_sha256'] or tensor_sha(control) != protocol['corrective_sha256']:
            raise ValueError('The archived control batches do not match the reconstructed schedule.')
        if (sha(control_checkpoint) != expected or not torch.equal(experimental[:, :-1], control[:, :-1])
                or not bool(torch.all(experimental[:, -1] >= len(base) + len(full)))):
            raise ValueError('Expected a pinned control and exactly one prefix sample per matched batch.')
        pinned[control_checkpoint] = expected
        write_json(stage / 'schedule.json', {'seed': seed, 'original_sha256': tensor_sha(original),
                                             'control_sha256': tensor_sha(control), 'experiment_sha256': tensor_sha(experimental),
                                             'identical_batch_slots': BATCH_SIZE - 1, 'prefix_samples': len(experimental),
                                             'archived_control': str(control_checkpoint), 'archived_control_sha256': expected})
        print(f'Training seed {seed} | one full correction and one recovery prefix per batch.', flush=True)
        fine_tune(initial, all_data, validation, experimental, stage / 'with_prefix', RECOVERY_SLOTS, seed=seed)
        path = stage / 'with_prefix' / 'last.pt'
        verify_training(path)
        checkpoints.update({f'seed_{seed}_full_only': control_checkpoint, f'seed_{seed}_with_prefix': path})
    return checkpoints, pinned


def report(folder, results, selection, full_count, prefix_anchors):
    stats = []
    for seed in TRAINING_SEEDS:
        row = {'training_seed': seed}
        for kind in KINDS:
            key = f'seed_{seed}_{kind}'
            row[f'{kind}_gain_100'] = results['short_horizon'][key]['mean_gain_100']
            for mode in ('from_reset', 'same_state'):
                for metric in ('mean_final', 'successes'):
                    row[f'{kind}_{mode}_{metric}'] = results[mode][key][metric]
        stats.append(row)
    write_csv(folder / 'training_seed_pairs.csv', stats)
    overall = {key: (sum(row[key] for row in stats) if key.endswith('_successes') else mean(row[key] for row in stats))
               for key in stats[0] if key != 'training_seed'}
    full, prefix = KINDS
    shared = results['paired_recovery_states_verified']
    tested = results['paired_initial_states_verified']
    lines = [
        '# PushT 恢复片段筛选对照', '',
        f'控制组复用上一轮同种子的权重，当时每批两个纠偏样本都来自原有 {full_count} 段成功示范。'
        f'实验组从同一种子 71 权重开始训练，保留每批前 15 个样本，最后一个换为经验证的恢复片段。'
        f'两组各进行 {UPDATES:,} 次更新，每个种子配对。', '',
        f"经验证的片段来自 {len(selection)} 个原成功数据池以外的采集场景，共 {prefix_anchors} 个锚点。"
        '在交接后第 80 和第 100 步，教师都较交接时提高至少 5 个百分点，且比学生原样续推高至少 10 个百分点。'
        '取从交接到第 100 步的动作作为训练标签，保留真实的整场成功标记。', '',
        f'评测使用 {tested} 个新初态和其中 {shared} 个共同的回落状态。续推 100 步的覆盖率变化均相对交接时刻。', '',
        '| 种子 | 续推 100 步变化（完整 / 混合） | 续推最终覆盖率 | 续推成功 | 整场最终覆盖率 | 整场成功 |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for row in stats:
        lines.append(f"| {row['training_seed']} | {100 * row[f'{full}_gain_100']:+.2f} / {100 * row[f'{prefix}_gain_100']:+.2f} pp | "
                     f"{row[f'{full}_same_state_mean_final']:.2%} / {row[f'{prefix}_same_state_mean_final']:.2%} | "
                     f"{row[f'{full}_same_state_successes']}/{shared} / {row[f'{prefix}_same_state_successes']}/{shared} | "
                     f"{row[f'{full}_from_reset_mean_final']:.2%} / {row[f'{prefix}_from_reset_mean_final']:.2%} | "
                     f"{row[f'{full}_from_reset_successes']}/{tested} / {row[f'{prefix}_from_reset_successes']}/{tested} |")
    lines.extend(['', '三个训练种子复用相同的评测初态和交接状态。', '',
                  '[片段筛选](partial_recovery/selection.csv) · [整场逐场结果](evaluation/reset_pairs.csv) · '
                  '[同状态续推](evaluation/recovery_pairs.csv) · [100 步逐场进展](evaluation/recovery_progress.csv) · '
                  '[汇总](comparison.json)', ''])
    (folder / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
    return stats, overall


def main():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if not torch.cuda.is_available():
        raise RuntimeError('The existing CUDA environment is required.')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    archive_protocol = read_json(SOURCE / 'protocol.json')
    archive_comparison = read_json(SOURCE / 'comparison.json')
    if (archive_comparison['status'] != 'complete' or tuple(archive_protocol['training_seeds']) != TRAINING_SEEDS
            or (archive_protocol['updates'], archive_protocol['batch_size'], archive_protocol['learning_rate'],
                archive_protocol['corrective_slots_per_batch']) != (UPDATES, BATCH_SIZE, LR, RECOVERY_SLOTS)
            or set(EVALUATION_SEEDS) & set(archive_protocol['collection_seeds'] + archive_protocol['evaluation_seeds'])):
        raise ValueError('The archived budgets or the new scene split do not match.')
    start, manifest = START / 'last.pt', BASE_RUN / 'data_manifest.json'
    pinned = {path: archive_protocol['input_sha256'][str(path)] for path in (start, manifest, PROJECT / 'policy_config.json')}
    collection = SOURCE / 'collection'
    pinned.update({Path(path): digest for clip in archive_comparison['collection']['clips'] for path, digest in clip['files'].items()})
    for name in ('paired_results.csv', 'teacher_trials.csv', 'controls.json'):
        path = collection / name
        pinned[path] = sha(path)
    if any(sha(path) != digest for path, digest in pinned.items()):
        raise ValueError('The archived training inputs changed.')
    folder = OUTPUTS / 'cnn_recovery_training' / f'recovery_prefixes_{timestamp()}'
    folder.mkdir()
    write_json(folder / 'protocol.json', {'source': str(SOURCE), 'training_seeds': TRAINING_SEEDS,
                                          'evaluation_seeds': EVALUATION_SEEDS, 'screening_steps': ANCHOR_STEPS,
                                          'minimum_teacher_gain': MIN_GAIN, 'minimum_teacher_advantage': MIN_ADVANTAGE,
                                          'updates': UPDATES, 'batch_size': BATCH_SIZE, 'prefix_slots': 1,
                                          'deterministic_training': True})
    print('Recovery prefix comparison:', folder, flush=True)
    config = torch.load(start, map_location='cpu', weights_only=True)['config']
    full = RecoveryActionSequences(collection, config['position_scale'])
    partial_source = folder / 'partial_recovery'
    selection, source_pins = export_prefixes(collection, partial_source, {row['seed'] for row in full.episodes})
    pinned.update(source_pins)
    prefix = RecoveryActionSequences(partial_source, config['position_scale'], include_verified_prefixes=True)
    print(f'Selected {len(selection)} additional clip origins; {len(prefix)} valid action windows.', flush=True)
    base = make_policy_dataset('train', config, manifest)
    validation = DataLoader(make_policy_dataset('val', config, manifest), batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate, generator=torch.Generator().manual_seed(97))
    checkpoints, control_pins = train_comparison(folder, start, base, full, prefix, validation, archive_comparison)
    pinned.update(control_pins)
    results = evaluate(folder, checkpoints, seeds=EVALUATION_SEEDS, case_selector=select_drop_cases)
    results['short_horizon'] = recovery_progress(folder, checkpoints, horizons=(30, *ANCHOR_STEPS))
    if any(sha(path) != digest for path, digest in pinned.items()):
        raise ValueError('An archived training or evaluation input changed during the comparison.')
    rows, overall = report(folder, results, selection, len(full.episodes), len(prefix))
    write_json(folder / 'comparison.json', {'status': 'complete', 'selection': selection, 'prefix_anchors': len(prefix),
                                            'by_training_seed': rows, 'across_training_seeds': overall,
                                            'input_sha256': {str(path): digest for path, digest in pinned.items()}, **results})
    print('Results:', folder / 'results.md', flush=True)
    return folder


if __name__ == '__main__':
    main()
