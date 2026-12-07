"""Compare within-clip sampling near PushT handoffs with the archived schedule."""

from collections import Counter
import argparse
import csv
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
from scripts.compare_diffusion_recovery_training import BATCH_SIZE, RECOVERY_SLOTS, SEED, UPDATES
from scripts.compare_iterative_recovery import evaluate, schedule, verify_training
from scripts.evaluate_action_scales import write_csv, write_json
from scripts.evaluate_light_act import read_json, sha
from scripts.evaluate_zero_coverage_handoff import STUDENT


SOURCE = OUTPUTS / 'cnn_recovery_training/iterative_20261120_234417_675498'
EVALUATION_SEEDS = list(range(12300, 12340))
EARLY_STEPS = 8
CHECK_STEPS = (8, 30)
SAMPLING_SEED = 2043
REPLICATION_SEEDS = (51, 61, 71)
FIRST_COMPARISON = OUTPUTS / 'cnn_recovery_training/handoff_sampling_20261121_000826_212283'
LABELS = {'starting_policy': '起始权重', 'whole_clip': '原整段内采样', 'handoff': '交接起点加权'}


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def tensor_sha(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def focus_handoff(whole_clip, base_size, datasets, round_number, *, seed=SEED):
    """Replace one of two corrective offsets per batch in the very same clip."""
    if RECOVERY_SLOTS != 2 or whole_clip.shape[1] != BATCH_SIZE:
        raise ValueError('Expected two corrective slots in each original batch.')
    clip_starts, offsets, widths = [], [], []
    start = base_size
    for dataset in datasets:
        counts = Counter(episode for episode, _ in dataset.anchors)
        for index, (episode, offset) in enumerate(dataset.anchors):
            clip_starts.append(start + index - offset)
            offsets.append(offset)
            widths.append(min(EARLY_STEPS, counts[episode]))
        start += len(dataset)
    rng = np.random.default_rng(SAMPLING_SEED + round_number + seed - SEED)
    focused = whole_clip.clone()
    for batch in range(len(focused)):
        slot = BATCH_SIZE - RECOVERY_SLOTS + batch % RECOVERY_SLOTS
        index = int(whole_clip[batch, slot]) - base_size
        if index < 0 or index >= len(offsets):
            raise ValueError('A corrective slot did not select a correction clip.')
        # Cycle all four combinations of corrective slot and starting/nearby offset.
        offset = 0
        if (batch // RECOVERY_SLOTS) % 2 and widths[index] > 1:
            offset = int(rng.integers(1, widths[index]))
        focused[batch, slot] = clip_starts[index] + offset

    stats = {}
    for label, draws in (('whole_clip', whole_clip), ('handoff', focused)):
        indices = (draws[:, -RECOVERY_SLOTS:].flatten() - base_size).tolist()
        if not all(0 <= index < len(offsets) for index in indices):
            raise ValueError('A corrective draw is outside its valid range.')
        stats[label] = {
            'draws': len(indices), 'exact_handoff': sum(offsets[index] == 0 for index in indices),
            'first_eight': sum(offsets[index] < EARLY_STEPS for index in indices),
            'clips': [clip_starts[index] for index in indices],
        }
    if (stats['whole_clip'].pop('clips') != stats['handoff'].pop('clips')
            or not torch.equal(whole_clip[:, :-RECOVERY_SLOTS], focused[:, :-RECOVERY_SLOTS])
            or stats['handoff']['first_eight'] <= stats['whole_clip']['first_eight']):
        raise ValueError('The experiment must preserve clip identities and increase early exposure.')
    return focused, stats


def archive_inputs():
    archived = read_json(SOURCE / 'protocol.json')
    if (archived['seed'], archived['updates_per_round'], archived['batch_size'], archived['recovery_slots']) != (
            SEED, UPDATES, BATCH_SIZE, RECOVERY_SLOTS):
        raise ValueError('The current training protocol differs from the archived one.')
    if set(EVALUATION_SEEDS) & set(archived['evaluation_seeds'] + sum(archived['collection_seeds'], [])):
        raise ValueError('Fresh evaluation scenes overlap the archived protocol.')
    checked = {path: archived['input_sha256'][str(path)]
               for path in (STUDENT / 'last.pt', BASE_RUN / 'data_manifest.json', PROJECT / 'policy_config.json')}
    protocol_path, comparison_path = SOURCE / 'protocol.json', SOURCE / 'comparison.json'
    checked.update({path: sha(path) for path in (protocol_path, comparison_path)})
    comparison = read_json(comparison_path)
    if comparison['status'] != 'complete' or len(comparison['collections']) != 2:
        raise ValueError('The archived experiment is incomplete.')
    for round_number, collection in enumerate(comparison['collections'], 1):
        stage = SOURCE / f'round_{round_number}'
        verified = [stage / 'schedule.json', stage / 'collection/paired_results.csv']
        checked.update({path: sha(path) for path in verified})
        for clip in collection['clips']:
            checked.update({Path(path): digest for path, digest in clip['files'].items()})
    if any(sha(path) != expected for path, expected in checked.items()):
        raise ValueError('An archived experiment input has changed.')
    return archived, checked


def recovery_progress(folder, labels=LABELS, *, horizons=CHECK_STEPS):
    output = folder / 'evaluation'
    pairs = read_csv(output / 'recovery_pairs.csv')
    rows = []
    for pair in pairs:
        seed, fork, initial = int(pair['seed']), int(pair['fork_step']), float(pair['fork_coverage'])
        row = {'seed': seed, 'category': pair['category'], 'fork_step': fork, 'fork_coverage': initial}
        for label in labels:
            if label == 'starting_policy':
                trajectory = read_csv(output / label / 'reset' / f'seed_{seed}' / 'trajectory.csv')[fork:]
            else:
                trajectory = read_csv(output / label / 'recovery' / f'seed_{seed}' / 'trajectory.csv')
            if int(trajectory[0]['step']) != fork + 1:
                raise ValueError(f'Unexpected first action in scene {seed}.')
            for horizon in horizons:
                value = float(trajectory[min(horizon, len(trajectory)) - 1]['coverage'])
                row[f'{label}_gain_{horizon}'] = value - initial
        rows.append(row)
    write_csv(output / 'recovery_progress.csv', rows)
    return {label: {f'mean_gain_{horizon}': mean(r[f'{label}_gain_{horizon}'] for r in rows)
                    for horizon in horizons} for label in labels}


def report(folder, exposures, results):
    lines = [
        '# PushT 纠偏交接起点采样对照', '',
        '复用两轮的同一批 13 段教师轨迹。两组从同一权重开始，每轮更新 1,620 次。'
        '每批 14 个原示范和 2 个纠偏样本的来源都一致，交接组只在原来选中的片段内更换一个时间位置。', '',
        '交接组每批有一个纠偏样本固定从片段开头选取。半数批次使用交接状态，半数在交接后第 1 至第 7 步均匀抽样。', '',
        '| 训练组 | 纠偏抽取次数 | 交接起点 | 交接最初八个时刻 |',
        '|---|---:|---:|---:|',
    ]
    for label in ('whole_clip', 'handoff'):
        values = {key: sum(row[label][key] for row in exposures) for key in ('draws', 'exact_handoff', 'first_eight')}
        lines.append(f"| {LABELS[label]} | {values['draws']:,} | {values['exact_handoff']:,} | {values['first_eight']:,} |")
    lines.extend(['', '| 评测 | 策略 | 成功 | 平均最终覆盖率 | 平均峰值 |', '|---|---|---:|---:|---:|'])
    for key, section in (('from_reset', '从新初态运行'), ('same_state', '同状态续推')):
        for label, row in results[key].items():
            lines.append(f"| {section} | {LABELS[label]} | {row['successes']}/{row['scenes']} | "
                         f"{row['mean_final']:.2%} | {row['mean_peak']:.2%} |")
    lines.extend(['', '| 策略 | 续推 8 步后的平均覆盖率变化 | 续推 30 步后的平均覆盖率变化 |', '|---|---:|---:|'])
    for label, row in results['short_horizon'].items():
        lines.append(f"| {LABELS[label]} | {100 * row['mean_gain_8']:+.2f} 个百分点 | "
                     f"{100 * row['mean_gain_30']:+.2f} 个百分点 |")
    lines.extend(['', '短期变化从交接覆盖率开始计算。若在指定步数前结束，沿用回合终止时的覆盖率。', '',
                  '评测种子在本轮前固定，与旧采集和评测集合分开。本文使用同一个训练随机种子。', '',
                  '[整场逐场对照](evaluation/reset_pairs.csv) · [续推逐场对照](evaluation/recovery_pairs.csv) · '
                  '[续推前期变化](evaluation/recovery_progress.csv) · [汇总](comparison.json)', ''])
    (folder / 'results.md').write_text('\n'.join(lines), encoding='utf-8')


def train_pair(folder, start, base, validation, sources, seed):
    current = {'whole_clip': start, 'handoff': start}
    exposures = []
    for index in (1, 2):
        stage = folder / f'round_{index}'
        stage.mkdir()
        active = sources[:index]
        original, whole_clip = schedule(base, active, index, seed=seed)
        if seed == SEED:
            expected = read_json(SOURCE / stage.name / 'schedule.json')
            if (tensor_sha(original), tensor_sha(whole_clip)) != (expected['original_sha256'], expected['corrective_sha256']):
                raise ValueError('The whole-clip control could not reproduce the archived draws.')
        datasets = [dataset for dataset, _ in active]
        handoff, exposure = focus_handoff(whole_clip, len(base), datasets, index, seed=seed)
        exposures.append(exposure)
        write_json(stage / 'exposure.json', {'original_sha256': tensor_sha(original),
                                             'whole_clip_sha256': tensor_sha(whole_clip),
                                             'handoff_sha256': tensor_sha(handoff), **exposure})
        mixed = ConcatDataset([base, *datasets])
        for label, batches in (('whole_clip', whole_clip), ('handoff', handoff)):
            print(f'Training seed {seed} | round {index} | {label}.', flush=True)
            checkpoint = torch.load(current[label], map_location='cpu', weights_only=True)
            fine_tune(checkpoint, mixed, validation, batches, stage / label, RECOVERY_SLOTS, seed=seed)
            current[label] = stage / label / 'last.pt'
            verify_training(current[label])
    return current, exposures


def verify_fixed_scenes(folder):
    archived = FIRST_COMPARISON / 'evaluation'
    evaluated = folder / 'evaluation'
    prior = read_csv(archived / 'recovery_pairs.csv')
    current = read_csv(evaluated / 'recovery_pairs.csv')
    old_controls = read_json(archived / 'controls.json')
    new_controls = read_json(evaluated / 'controls.json')
    for before, after in zip(prior, current, strict=True):
        if (any(before[field] != after[field] for field in ('seed', 'category', 'fork_step'))
                or not math.isclose(float(before['fork_coverage']), float(after['fork_coverage']), rel_tol=0, abs_tol=1e-12)):
            raise ValueError('A shared initial state no longer matches the first experiment.')
        old, new = (controls[before['seed']]['fork'] for controls in (old_controls, new_controls))
        if any(old[key] != new[key] for key in ('state', 'previous_frame_sha256', 'current_frame_sha256')):
            raise ValueError('Evaluation observation hashes differ from the first experiment.')
    if [int(row['seed']) for row in read_csv(archived / 'reset_pairs.csv')] != EVALUATION_SEEDS:
        raise ValueError('Reset scene IDs no longer match the first experiment.')


def replication_report(folder, results, seeds):
    rows = []
    for seed in seeds:
        labels = (f'seed_{seed}_whole_clip', f'seed_{seed}_handoff')
        reset = [results['from_reset'][label] for label in labels]
        shared = [results['same_state'][label] for label in labels]
        gain_30 = [results['short_horizon'][label]['mean_gain_30'] for label in labels]
        rows.append({
            'training_seed': seed, 'reset_scenes': reset[0]['scenes'], 'shared_scenes': shared[0]['scenes'],
            'reset_control_successes': reset[0]['successes'], 'reset_handoff_successes': reset[1]['successes'],
            'reset_control_final': reset[0]['mean_final'], 'reset_handoff_final': reset[1]['mean_final'],
            'delta_reset_final': reset[1]['mean_final'] - reset[0]['mean_final'],
            'shared_control_successes': shared[0]['successes'], 'shared_handoff_successes': shared[1]['successes'],
            'shared_control_final': shared[0]['mean_final'], 'shared_handoff_final': shared[1]['mean_final'],
            'delta_shared_final': shared[1]['mean_final'] - shared[0]['mean_final'],
            'shared_control_gain_30': gain_30[0], 'shared_handoff_gain_30': gain_30[1],
            'delta_gain_30': gain_30[1] - gain_30[0],
        })
    write_csv(folder / 'training_seed_pairs.csv', rows)
    summary = {key: {'mean_delta': mean(row[key] for row in rows),
                     'positive_seeds': sum(row[key] > 0 for row in rows)}
               for key in ('delta_reset_final', 'delta_shared_final', 'delta_gain_30')}
    lines = [
        '# PushT 交接起点采样多种子对照', '',
        '三个新训练种子分别训练两组，每组从同一历史权重出发，共更新 3,240 次。'
        '每个种子内两组共享 13 段纠偏轨迹、片段选择和原示范采样。交接组仅调整片段内的采样位置。', '',
        '使用确定性 PyTorch 算子。两个策略在相同的 40 个评测初态和 17 个交接状态执行，与上轮评测场景相同。'
        '每场最多 300 步，覆盖率严格大于 95% 时成功。', '',
        '| 训练种子 | 整场成功（整段 / 加权） | 整场平均最终覆盖率（整段 / 加权） | '
        '续推成功（整段 / 加权） | 续推平均最终覆盖率（整段 / 加权） | 续推 30 步变化（整段 / 加权） |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        lines.append(f"| {row['training_seed']} | {row['reset_control_successes']}/{row['reset_scenes']} / "
                     f"{row['reset_handoff_successes']}/{row['reset_scenes']} | {row['reset_control_final']:.2%} / "
                     f"{row['reset_handoff_final']:.2%} | {row['shared_control_successes']}/{row['shared_scenes']} / "
                     f"{row['shared_handoff_successes']}/{row['shared_scenes']} | {row['shared_control_final']:.2%} / "
                     f"{row['shared_handoff_final']:.2%} | {row['shared_control_gain_30']:+.2%} / "
                     f"{row['shared_handoff_gain_30']:+.2%} |")
    lines.extend(['', '| 指标 | 加权相对整段的平均变化 | 正向变化的种子数 |', '|---|---:|---:|'])
    for key, name in (('delta_gain_30', '续推 30 步覆盖率变化'), ('delta_shared_final', '续推最终覆盖率'),
                      ('delta_reset_final', '从初态运行的最终覆盖率')):
        row = summary[key]
        lines.append(f"| {name} | {100 * row['mean_delta']:+.2f} 个百分点 | {row['positive_seeds']}/{len(seeds)} |")
    lines.extend(['', '汇总对三个训练种子等权平均，所有训练种子复用同一批评测场景。', '',
                  '[按训练种子结果](training_seed_pairs.csv) · [整场逐场对照](evaluation/reset_pairs.csv) · '
                  '[续推逐场对照](evaluation/recovery_pairs.csv) · [续推前期变化](evaluation/recovery_progress.csv) · '
                  '[汇总](comparison.json)', ''])
    (folder / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
    return rows, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--multi-seed', action='store_true', help='Run three additional deterministic training seed pairs.')
    args = parser.parse_args(argv)
    if args.multi_seed:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError('The existing CUDA runtime is required.')
    torch.set_num_threads(1)
    archived, checked = archive_inputs()
    start = STUDENT / 'last.pt'
    saved = torch.load(start, map_location='cpu', weights_only=True)
    config = saved['config']
    manifest = BASE_RUN / 'data_manifest.json'
    base = make_policy_dataset('train', config, manifest)
    if len(base) != archived['train_anchors']:
        raise ValueError('The original training split size has changed.')
    validation = DataLoader(make_policy_dataset('val', config, manifest), batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate, generator=torch.Generator().manual_seed(SEED + 3))
    seeds = REPLICATION_SEEDS if args.multi_seed else (SEED,)
    prefix = 'handoff_sampling_multi_seed' if args.multi_seed else 'handoff_sampling'
    folder = OUTPUTS / 'cnn_recovery_training' / f'{prefix}_{timestamp()}'
    folder.mkdir()
    scene_key = 'fixed_evaluation_seeds' if args.multi_seed else 'fresh_evaluation_seeds'
    if args.multi_seed:
        for name in ('evaluation/reset_pairs.csv', 'evaluation/recovery_pairs.csv', 'evaluation/controls.json'):
            path = FIRST_COMPARISON / name
            checked[path] = sha(path)
    protocol = {
        'source': str(SOURCE), 'biased_sampling_seed': SAMPLING_SEED,
        'updates_per_round': UPDATES, 'batch_size': BATCH_SIZE, scene_key: EVALUATION_SEEDS,
        'rule': 'one correction slot per batch changes only offset within its original clip',
        'short_horizons': CHECK_STEPS, 'input_sha256': {str(path): digest for path, digest in checked.items()},
    }
    if args.multi_seed:
        protocol.update(training_seeds=seeds, deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                        cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'], reference=str(FIRST_COMPARISON))
    else:
        protocol['seed'] = SEED
    write_json(folder / 'protocol.json', protocol)
    print('Handoff sampling comparison:', folder, flush=True)
    sources = []
    for index in (1, 2):
        collection = SOURCE / f'round_{index}' / 'collection'
        dataset = RecoveryActionSequences(collection, config['position_scale'])
        labels = {int(row['seed']): row['category'] for row in read_csv(collection / 'paired_results.csv')}
        sources.append((dataset, labels))
    checkpoints = {'starting_policy': start}
    exposures = {}
    for seed in seeds:
        run = folder / f'seed_{seed}' if args.multi_seed else folder
        if args.multi_seed:
            run.mkdir()
        current, exposures[seed] = train_pair(run, start, base, validation, sources, seed)
        checkpoints.update({f'seed_{seed}_{label}' if args.multi_seed else label: path for label, path in current.items()})
    results = evaluate(folder, checkpoints, seeds=EVALUATION_SEEDS)
    results['short_horizon'] = recovery_progress(folder, checkpoints)
    if any(sha(path) != digest for path, digest in checked.items()):
        raise ValueError('An archived experiment input changed during the comparison.')
    if args.multi_seed:
        verify_fixed_scenes(folder)
        seeds_table, summary = replication_report(folder, results, seeds)
        results['by_training_seed'] = seeds_table
        results['across_training_seeds'] = summary
        results['sampling_exposure'] = exposures
    else:
        results['sampling_exposure'] = exposures[SEED]
        report(folder, exposures[SEED], results)
    write_json(folder / 'comparison.json', {'status': 'complete', **results})
    print('Results:', folder / 'results.md', flush=True)
    return folder


if __name__ == '__main__':
    main()
