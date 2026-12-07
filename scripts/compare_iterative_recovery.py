"""Aggregate two rounds of corrective PushT labels and run a matched control."""

import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.local_diffusion import DROP_TAIL
from robot_agent.policy_inputs import make_policy_dataset
from robot_agent.pretrained_diffusion import MODEL_DIR, load_official_policy
from robot_agent.rollout import run_episode, timestamp
from scripts.check_pretrained_diffusion import validate_provenance
from scripts.compare_cnn_recovery_training import BASE_RUN, RecoveryActionSequences, collate, fine_tune
from scripts.compare_diffusion_recovery_training import BATCH_SIZE, LR, RECOVERY_SLOTS, SEED, UPDATES
from scripts.evaluate_action_scales import assert_same_scene, write_csv, write_json
from scripts.evaluate_diffusion_handoff import Case, MAX_STEPS, replay_controls, run_takeovers
from scripts.evaluate_diffusion_recovery_training import run_cnn_takeovers, summarize
from scripts.evaluate_light_act import read_json, sha
from scripts.evaluate_zero_coverage_handoff import STUDENT
from scripts.prepare_pretrained_diffusion import MODEL_SHA256


COLLECTION = (list(range(12000, 12024)), list(range(12100, 12124)))
EVALUATION = list(range(12200, 12240))
TEACHER_SEEDS = (42, 43)
EXECUTION_STEPS = 2
FORK_START, FORK_END = 24, 180
STALL_STEP, MIN_MOTION = 60, 5.0
NEAR_COVERAGE, MIN_PEAK, MIN_DROP = .65, .15, .10
CATEGORIES = {'near': '接近目标', 'regression': '覆盖率回落', 'stall': 'T 块未明显移动'}
GROUPS = {'starting_policy': '起始权重', 'original_only': '只用原示范', 'iterative': '两轮迭代纠偏'}


def find_fork(rows, initial_pose, initial_coverage):
    """Return a plan boundary classified using only the prefix at that boundary."""
    candidates = {}
    x0, y0, angle0 = initial_pose
    peak = initial_coverage
    moved = False
    for row in rows:
        step = int(row['step'])
        if step > FORK_END or row['terminated'] != 'False' or row['truncated'] != 'False':
            break
        coverage = float(row['coverage'])
        peak = max(peak, coverage)
        displacement = math.hypot(float(row['block_x']) - x0, float(row['block_y']) - y0)
        rotation = abs(math.degrees(math.remainder(float(row['block_angle']) - angle0, math.tau)))
        moved = moved or displacement >= MIN_MOTION or rotation >= MIN_MOTION
        if step < FORK_START or step % EXECUTION_STEPS:
            continue
        if coverage >= NEAR_COVERAGE:
            candidates.setdefault('near', step)
        elif moved and peak >= MIN_PEAK and peak - coverage >= MIN_DROP:
            candidates.setdefault('regression', step)
        elif step >= STALL_STEP and not moved:
            candidates.setdefault('stall', step)
    return next(((category, candidates[category]) for category in CATEGORIES if category in candidates), (None, None))


def rollouts(path, seeds, output):
    return [run_episode(checkpoint_path=path, seed=seed, max_steps=MAX_STEPS, output_dir=output / f'seed_{seed}',
                        execution_steps=EXECUTION_STEPS, save_video=False, verbose=False) for seed in seeds]


def select_cases(episodes, output):
    cases, inventory = [], []
    labels = {}
    for episode in episodes:
        source = Path(episode['output_dir'])
        trajectory = source / episode['trajectory']
        with trajectory.open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        category, step = find_fork(rows, episode['initial_block_pose'], episode['initial_coverage'])
        seed = episode['seed']
        if step is not None:
            cases.append(Case(seed, step, source, episode, rows))
            labels[seed] = category
        inventory.append({'seed': seed, 'category': category, 'fork_step': step, 'student_success': episode['success'],
                          'student_final': episode['final_coverage'], 'trajectory_sha256': sha(trajectory)})
    write_csv(output / 'collection_inventory.csv', inventory)
    return cases, labels


def collect(checkpoint, seeds, output, scale):
    output.mkdir()
    write_json(output / 'student.json', {'checkpoint': str(checkpoint), 'sha256': sha(checkpoint), 'seeds': seeds})
    cases, labels = select_cases(rollouts(checkpoint, seeds, output / 'student'), output)
    if not cases:
        raise ValueError('No collection scenes met a fork rule.')
    print(f'{output.name} | selected {len(cases)}/{len(seeds)} student states: {dict(Counter(labels.values()))}', flush=True)
    controls = replay_controls(cases, output)
    policy, _ = load_official_policy(device='cuda')
    trials, usable = [], []
    for sampler in TEACHER_SEEDS:
        results = run_takeovers(policy, cases, controls, output, sampler)
        trials.extend({**row, 'category': labels[row['seed']]} for row in results)
        usable = [row for row in trials if row['teacher_success'] and row['teacher_steps'] > DROP_TAIL]
        if usable:
            break
    del policy
    torch.cuda.empty_cache()
    write_csv(output / 'teacher_trials.csv', trials)
    if not usable:
        raise ValueError(f'No successful teacher clips with eight actions in {output}.')
    write_csv(output / 'paired_results.csv', usable)
    dataset = RecoveryActionSequences(output, scale)
    stats = {
        'collection_scenes': len(seeds), 'selected': len(cases), 'teacher_trials': len(trials),
        'teacher_successes': sum(row['teacher_success'] for row in trials), 'used_clips': len(usable),
        'anchors': len(dataset), 'categories_selected': dict(Counter(labels.values())),
        'categories_used': dict(Counter(row['category'] for row in usable)),
        'used_scenes': sorted({row['seed'] for row in usable}),
        'clips': [{'seed': row['seed'], 'sampler_seed': row['sampler_seed'],
                   'files': {str(path): sha(path) for path in row['source_paths']}} for row in dataset.episodes],
    }
    write_json(output / 'collection_summary.json', stats)
    print(f'{output.name} | teacher {stats["teacher_successes"]}/{len(trials)} | usable {len(usable)} clips, '
          f'{len(dataset)} anchors', flush=True)
    return dataset, labels, stats


def schedule(base, sources, trial, *, seed=SEED):
    """Keep original draws matched and balance the corrective slots across cases."""
    rng = np.random.default_rng(seed + trial)
    original = torch.from_numpy(rng.integers(len(base), size=(UPDATES, BATCH_SIZE)))
    corrective = original.clone()
    source_offset = len(base)
    per_source = []
    for dataset, labels in sources:
        buckets = defaultdict(lambda: defaultdict(list))
        for index, (episode_index, _) in enumerate(dataset.anchors):
            seed = dataset.episodes[episode_index]['seed']
            buckets[labels[seed]][seed].append(source_offset + index)
        per_source.append([list(scenes.values()) for scenes in buckets.values()])
        source_offset += len(dataset)
    for slot in range(RECOVERY_SLOTS):
        categories = per_source[slot % len(per_source)]
        indices = []
        for _ in range(UPDATES):
            scenes = categories[rng.integers(len(categories))]
            anchors = scenes[rng.integers(len(scenes))]
            indices.append(anchors[rng.integers(len(anchors))])
        corrective[:, BATCH_SIZE - RECOVERY_SLOTS + slot] = torch.tensor(indices)
    return original, corrective


def verify_training(path):
    summary = read_json(path.parent / 'training_summary.json')
    if summary['updates'] != UPDATES or sha(path) != summary['checkpoint_sha256']:
        raise ValueError(f'Incomplete or changed student checkpoint: {path}')


def evaluate(folder, checkpoints, *, seeds=EVALUATION, case_selector=select_cases):
    output = folder / 'evaluation'
    output.mkdir()
    hashes = {label: sha(path) for label, path in checkpoints.items()}
    from_reset = {seed: {'seed': seed} for seed in seeds}
    print(f'Evaluating starting_policy from reset on {len(seeds)} scenes.', flush=True)
    reference = rollouts(checkpoints['starting_policy'], seeds, output / 'starting_policy' / 'reset')
    for label, path in checkpoints.items():
        if label == 'starting_policy':
            episodes = reference
        else:
            print(f'Evaluating {label} from reset on {len(seeds)} scenes.', flush=True)
            episodes = rollouts(path, seeds, output / label / 'reset')
        for original, row in zip(reference, episodes, strict=True):
            if original['seed'] != row['seed']:
                raise ValueError('Evaluation scenes differ.')
            assert_same_scene(original, row)
            from_reset[row['seed']].update({f'{label}_success': row['success'], f'{label}_final': row['final_coverage'],
                                             f'{label}_peak': row['max_coverage']})
    resets = list(from_reset.values())
    write_csv(output / 'reset_pairs.csv', resets)
    cases, labels = case_selector(reference, output)
    if not cases:
        raise ValueError('No held-out starting-policy states met a fork rule.')
    controls = replay_controls(cases, output)
    same_state = {}
    for case in cases:
        suffix = case.rows[case.fork_step:]
        same_state[case.seed] = {
            'seed': case.seed, 'category': labels[case.seed], 'fork_step': case.fork_step,
            'fork_coverage': case.fork_coverage, 'starting_policy_success': controls[case.seed]['success'],
            'starting_policy_final': controls[case.seed]['final_coverage'],
            'starting_policy_peak': max(case.fork_coverage, *(float(row['coverage']) for row in suffix)),
        }
    for label in checkpoints:
        if label == 'starting_policy':
            continue
        print(f'Evaluating {label} from {len(cases)} shared states.', flush=True)
        rows = run_cnn_takeovers(checkpoints[label], cases, controls, output / label / 'recovery', label,
                                {'execution_steps': EXECUTION_STEPS, 'evaluation_max_steps': MAX_STEPS})
        for row in rows:
            same_state[row['seed']].update({f'{label}_success': row[f'{label}_success'],
                                           f'{label}_final': row[f'{label}_final'],
                                           f'{label}_peak': row[f'{label}_peak_after_fork']})
    pairs = list(same_state.values())
    write_csv(output / 'recovery_pairs.csv', pairs)
    if any(sha(path) != hashes[label] for label, path in checkpoints.items()):
        raise ValueError('An evaluation checkpoint changed.')
    return {
        'from_reset': {label: summarize(resets, label) for label in checkpoints},
        'same_state': {label: summarize(pairs, label) for label in checkpoints},
        'same_state_by_category': {
            category: {label: summarize(subset, label) for label in checkpoints}
            for category in CATEGORIES if (subset := [row for row in pairs if row['category'] == category])
        },
        'paired_initial_states_verified': len(resets), 'paired_recovery_states_verified': len(pairs),
        'checkpoint_sha256': hashes,
    }


def report(folder, collections, results):
    lines = [
        '# CNN＋MLP 两轮迭代纠偏', '',
        '第一轮用起始学生采集，第二轮用完成第一轮微调的学生采集。老师从学生到达的交接状态和最近两帧接管。'
        '每场最多选一个交接点，优先选择近目标、回落、停滞三类状态。训练使用成功接管且含至少八步动作的片段。', '',
        f'两个训练组各更新 {UPDATES:,} × 2 次，共享 14 个原示范样本。'
        '纠偏组每批替换两个样本，第二轮从两轮数据各抽一个。采样先选状态类别，再选场景和帧。'
        '本轮使用一个训练种子。', '',
        '| 轮次 | 采集场景 | 交接状态 | 教师成功 | 用于训练片段 | 训练锚点 |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for index, stats in enumerate(collections, 1):
        lines.append(f"| {index} | {stats['collection_scenes']} | {stats['selected']} | "
                     f"{stats['teacher_successes']}/{stats['teacher_trials']} | {stats['used_clips']} | {stats['anchors']} |")
        for category, name in CATEGORIES.items():
            lines.append(f"| {index} · {name} |  | {stats['categories_selected'].get(category, 0)} |  | "
                         f"{stats['categories_used'].get(category, 0)} |  |")
    lines.extend(['', '| 评测 | 组别 | 成功 | 平均最终覆盖率 | 平均峰值 |', '|---|---|---:|---:|---:|'])
    sections = [('从初态运行', results['from_reset']), ('同状态续推', results['same_state'])]
    sections.extend((CATEGORIES[category], values) for category, values in results['same_state_by_category'].items())
    for name, metrics in sections:
        for label, row in metrics.items():
            lines.append(f"| {name} | {GROUPS[label]} | {row['successes']}/{row['scenes']} | "
                         f"{row['mean_final']:.2%} | {row['mean_peak']:.2%} |")
    lines.extend(['', '评测场景与两轮采集场景完全分离。两组沿用原环境 300 步上限，覆盖率严格大于 95% 时成功。', '',
                  '[整场逐场对照](evaluation/reset_pairs.csv) · [续推逐场对照](evaluation/recovery_pairs.csv) · '
                  '[协议](protocol.json) · [汇总](comparison.json)', ''])
    (folder / 'results.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    validate_provenance()
    if not torch.cuda.is_available():
        raise RuntimeError('The existing CUDA diffusion runtime is required.')
    torch.set_num_threads(1)
    start = STUDENT / 'last.pt'
    verify_training(start)
    manifest = BASE_RUN / 'data_manifest.json'
    teacher = MODEL_DIR / 'model.safetensors'
    hashes = {path: sha(path) for path in (start, manifest, teacher, PROJECT / 'policy_config.json')}
    if hashes[teacher] != MODEL_SHA256 or len(set(sum(COLLECTION, []) + EVALUATION)) != sum(map(len, COLLECTION)) + len(EVALUATION):
        raise ValueError('Teacher provenance or scene separation failed.')
    saved = torch.load(start, map_location='cpu', weights_only=True)
    config = saved['config']
    scale = config['position_scale']
    if (config['model'], config['action_horizon'], config['supervised_action_steps'], scale) != (
            'ActionSequenceBehaviorCloningPolicy', 8, 8, 512.0):
        raise ValueError('Expected the eight-action CNN+MLP checkpoint.')
    base = make_policy_dataset('train', config, manifest)
    validation = DataLoader(make_policy_dataset('val', config, manifest), batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate, generator=torch.Generator().manual_seed(SEED + 3))
    folder = OUTPUTS / 'cnn_recovery_training' / f'iterative_{timestamp()}'
    folder.mkdir()
    protocol = {
        'collection_seeds': COLLECTION, 'evaluation_seeds': EVALUATION, 'teacher_sampler_seeds': TEACHER_SEEDS,
        'teacher_retry_rule': 'try second sampler only if the first yields zero usable clips',
        'seed': SEED, 'updates_per_round': UPDATES, 'batch_size': BATCH_SIZE, 'learning_rate': LR,
        'recovery_slots': RECOVERY_SLOTS, 'train_anchors': len(base),
        'max_steps': MAX_STEPS, 'student_execution_steps': EXECUTION_STEPS, 'teacher_execution_steps': 8,
        'fork_step_range': [FORK_START, FORK_END], 'stall_min_step': STALL_STEP, 'min_motion_units_or_degrees': MIN_MOTION,
        'near_coverage': NEAR_COVERAGE, 'regression_min_peak': MIN_PEAK, 'regression_min_drop': MIN_DROP,
        'category_priority': list(CATEGORIES), 'checkpoints': 'last update of every round',
        'input_sha256': {str(path): digest for path, digest in hashes.items()},
    }
    write_json(folder / 'protocol.json', protocol)
    print('Iterative correction:', folder, flush=True)
    current = {'original_only': start, 'iterative': start}
    sources, collections = [], []
    for index, seeds in enumerate(COLLECTION, 1):
        stage = folder / f'round_{index}'
        stage.mkdir()
        dataset, labels, stats = collect(current['iterative'], seeds, stage / 'collection', scale)
        collections.append(stats)
        sources.append((dataset, labels))
        original, corrective = schedule(base, sources, index)
        if not torch.equal(original[:, :-RECOVERY_SLOTS], corrective[:, :-RECOVERY_SLOTS]):
            raise ValueError('Original training draws were not matched.')
        write_json(stage / 'schedule.json', {
            'original_sha256': hashlib.sha256(original.numpy().tobytes()).hexdigest(),
            'corrective_sha256': hashlib.sha256(corrective.numpy().tobytes()).hexdigest(),
            'shared_original_slots': BATCH_SIZE - RECOVERY_SLOTS,
            'corrective_slots_by_round': [1, 1] if index == 2 else [2],
        })
        mixed = ConcatDataset([base, *(dataset for dataset, _ in sources)])
        for label, data, batches, slots in (('original_only', base, original, 0), ('iterative', mixed, corrective, RECOVERY_SLOTS)):
            checkpoint = torch.load(current[label], map_location='cpu', weights_only=True)
            fine_tune(checkpoint, data, validation, batches, stage / label, slots)
            current[label] = stage / label / 'last.pt'
            verify_training(current[label])
    results = evaluate(folder, {'starting_policy': start, **current})
    if any(sha(path) != expected for path, expected in hashes.items()):
        raise ValueError('A pinned input changed.')
    write_json(folder / 'comparison.json', {'status': 'complete', 'collections': collections, **results})
    report(folder, collections, results)
    print('Results:', folder / 'results.md', flush=True)
    return folder


if __name__ == '__main__':
    main()
