"""Test corrective demonstrations collected at the first clear coverage drop."""

from collections import Counter
import csv
import os
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import ConcatDataset, DataLoader

from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.local_diffusion import DROP_TAIL
from robot_agent.policy_inputs import make_policy_dataset
from robot_agent.pretrained_diffusion import MODEL_DIR, load_official_policy
from robot_agent.rollout import run_episode, timestamp
from scripts.check_pretrained_diffusion import validate_provenance
from scripts.compare_cnn_recovery_training import BASE_RUN, RecoveryActionSequences, collate, fine_tune
from scripts.compare_diffusion_recovery_training import BATCH_SIZE, LR, RECOVERY_SLOTS, UPDATES
from scripts.compare_handoff_recovery_sampling import recovery_progress, tensor_sha
from scripts.compare_iterative_recovery import EXECUTION_STEPS, evaluate, schedule, verify_training
from scripts.evaluate_action_scales import write_csv, write_json
from scripts.evaluate_diffusion_handoff import Case, MAX_STEPS, replay_controls, run_takeovers
from scripts.evaluate_light_act import read_json, sha
from scripts.prepare_pretrained_diffusion import MODEL_SHA256


START = OUTPUTS / 'cnn_recovery_training/handoff_sampling_multi_seed_20261121_002321_883435/seed_71/round_2/whole_clip'
PRIOR_EVALUATION = OUTPUTS / 'cnn_recovery_training/independent_71_20261121_093224_208881/protocol.json'
COLLECTION_SEEDS = list(range(12500, 12580))
EVALUATION_SEEDS = list(range(12600, 12660))
TRAINING_SEEDS = (81, 91, 101)
FORK_STEPS = (16, 180)
MIN_PEAK, MIN_GAIN, MIN_DROP = .35, .10, .10
TEACHER_SEEDS = (42, 43)
MIN_DIVERSE_CLIPS = 8


def first_coverage_drop(rows, initial):
    """Use only coverage observed before the handoff and require a plan boundary."""
    peak = initial
    for row in rows:
        step = int(row['step'])
        if step > FORK_STEPS[1] or row['terminated'] != 'False' or row['truncated'] != 'False':
            break
        coverage = float(row['coverage'])
        peak = max(peak, coverage)
        if (step >= FORK_STEPS[0] and step % EXECUTION_STEPS == 0 and peak >= MIN_PEAK
                and peak - initial >= MIN_GAIN and peak - coverage >= MIN_DROP):
            return step, peak
    return None, None


def select_drop_cases(episodes, output):
    cases, inventory = [], []
    for episode in episodes:
        source = Path(episode['output_dir'])
        path = source / episode['trajectory']
        with path.open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        step, peak = first_coverage_drop(rows, episode['initial_coverage'])
        if step is not None:
            cases.append(Case(episode['seed'], step, source, episode, rows))
        inventory.append({'seed': episode['seed'], 'fork_step': step, 'prefix_peak': peak,
                          'student_final': episode['final_coverage'], 'student_success': episode['success'],
                          'trajectory_sha256': sha(path)})
    write_csv(output / 'collection_inventory.csv', inventory)
    return cases, {case.seed: 'regression' for case in cases}


def collect(folder, checkpoint, scale):
    folder.mkdir()
    episodes = []
    for i, seed in enumerate(COLLECTION_SEEDS, 1):
        episode = run_episode(checkpoint_path=checkpoint, seed=seed, max_steps=MAX_STEPS,
                              output_dir=folder / 'student' / f'seed_{seed}', execution_steps=EXECUTION_STEPS,
                              save_video=False, verbose=False)
        episodes.append(episode)
        if i % 20 == 0:
            print(f'Collection progress {i}/{len(COLLECTION_SEEDS)}.', flush=True)
    cases, labels = select_drop_cases(episodes, folder)
    if not cases:
        raise ValueError('None of the collection cases met the coverage-drop rule.')
    print(f'Found {len(cases)} coverage-drop cases; replaying the exact handoff state.', flush=True)
    controls = replay_controls(cases, folder)
    teacher, _ = load_official_policy(device='cuda')
    trials, usable = [], {}
    for sampler in TEACHER_SEEDS:
        remaining = [case for case in cases if case.seed not in usable]
        if not remaining or len(usable) >= MIN_DIVERSE_CLIPS:
            break
        rows = run_takeovers(teacher, remaining, controls, folder, sampler)
        trials.extend(rows)
        for row in rows:
            if row['teacher_success'] and row['teacher_steps'] > DROP_TAIL:
                usable[row['seed']] = row
        print(f'Teacher seed {sampler} | {len(usable)} distinct usable successful clips.', flush=True)
    del teacher
    torch.cuda.empty_cache()
    write_csv(folder / 'teacher_trials.csv', trials)
    if not usable:
        raise ValueError('No teacher recovered a training clip with at least eight actions.')
    write_csv(folder / 'paired_results.csv', list(usable.values()))
    dataset = RecoveryActionSequences(folder, scale)
    summary = {'selected_scenes': len(cases), 'teacher_trials': len(trials),
               'teacher_successes': sum(row['teacher_success'] for row in trials), 'usable_clips': len(usable),
               'usable_scenes': sorted(usable), 'training_anchors': len(dataset),
               'success_counts_by_sampler': dict(Counter(row['sampler_seed'] for row in trials if row['teacher_success'])),
               'clips': [{'seed': row['seed'], 'sampler_seed': row['sampler_seed'],
                          'files': {str(path): sha(path) for path in row['source_paths']}} for row in dataset.episodes]}
    write_json(folder / 'collection_summary.json', summary)
    return dataset, labels, summary


def train_groups(folder, start, base, recovery, labels, validation):
    checkpoints = {'starting_policy': start}
    mixed = ConcatDataset([base, recovery])
    initial = torch.load(start, map_location='cpu', weights_only=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    for seed in TRAINING_SEEDS:
        group = folder / f'seed_{seed}'
        group.mkdir()
        original, corrective = schedule(base, [(recovery, labels)], 1, seed=seed)
        if not torch.equal(original[:, :-RECOVERY_SLOTS], corrective[:, :-RECOVERY_SLOTS]):
            raise ValueError('Original demonstration slots differ between groups.')
        write_json(group / 'schedule.json', {'seed': seed, 'original_sha256': tensor_sha(original),
                                              'corrective_sha256': tensor_sha(corrective),
                                              'shared_original_slots': BATCH_SIZE - RECOVERY_SLOTS})
        for label, data, batches, slots in (('original_only', base, original, 0),
                                          ('coverage_drop', mixed, corrective, RECOVERY_SLOTS)):
            print(f'Training seed {seed} | {label}.', flush=True)
            fine_tune(initial, data, validation, batches, group / label, slots, seed=seed)
            path = group / label / 'last.pt'
            verify_training(path)
            checkpoints[f'seed_{seed}_{label}'] = path
    return checkpoints


def report(folder, collection, results):
    with (folder / 'evaluation' / 'reset_pairs.csv').open(newline='', encoding='utf-8') as stream:
        resets = list(csv.DictReader(stream))
    rows = []
    for seed in TRAINING_SEEDS:
        item = {'training_seed': seed}
        for label in ('original_only', 'coverage_drop'):
            name = f'seed_{seed}_{label}'
            for mode in ('from_reset', 'same_state'):
                stats = results[mode][name]
                for metric in ('successes', 'mean_final'):
                    item[f'{mode}_{label}_{metric}'] = stats[metric]
            item[f'{label}_gain_30'] = results['short_horizon'][name]['mean_gain_30']
            item[f'{label}_large_drop_failures'] = sum(
                row[f'{name}_success'] == 'False' and float(row[f'{name}_peak']) - float(row[f'{name}_final']) >= MIN_DROP
                for row in resets)
        rows.append(item)
    write_csv(folder / 'training_seed_pairs.csv', rows)
    modes = ('from_reset', 'same_state')
    policies = ('original_only', 'coverage_drop')
    averages = {mode: {label: {'mean_final': mean(row[f'{mode}_{label}_mean_final'] for row in rows),
                               'successes': sum(row[f'{mode}_{label}_successes'] for row in rows)}
                        for label in policies} for mode in modes}
    shared = results['paired_recovery_states_verified']
    lines = [
        '# PushT 覆盖率回落纠偏实验', '',
        '从种子 71 的 CNN＋MLP 起步。先在采集场景找出峰值至少 35%、较开局提升至少 10 个百分点、'
        '随后下降至少 10 个百分点的首次偶数步交接。教师从原路回放得到的状态接手。', '',
        f"采集 {len(COLLECTION_SEEDS)} 个初态，命中 {collection['selected_scenes']} 个回落状态。"
        f"教师成功 {collection['teacher_successes']}/{collection['teacher_trials']} 次，"
        f"保留 {collection['usable_clips']} 段来自不同场景的成功片段，共 {collection['training_anchors']} 个训练锚点。", '',
        f'两个训练组从同一权重开始，各更新 {UPDATES:,} 次。纠偏组每批用两个回落样本替换原示范，'
        f'剩下 14 个样本与对照相同。三个训练种子使用同一批 {len(EVALUATION_SEEDS)} 个独立初态和 {shared} 个共用回落状态。', '',
        '| 训练种子 | 整场成功（原示范 / 加回落） | 整场平均最终覆盖率 | 同状态续推成功 | 同状态续推平均最终覆盖率 | 续推 30 步覆盖率变化（百分点） |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        a, b = policies
        n = len(EVALUATION_SEEDS)
        lines.append(f"| {row['training_seed']} | {row[f'from_reset_{a}_successes']}/{n} / {row[f'from_reset_{b}_successes']}/{n} | "
                     f"{row[f'from_reset_{a}_mean_final']:.2%} / {row[f'from_reset_{b}_mean_final']:.2%} | "
                     f"{row[f'same_state_{a}_successes']}/{shared} / {row[f'same_state_{b}_successes']}/{shared} | "
                     f"{row[f'same_state_{a}_mean_final']:.2%} / {row[f'same_state_{b}_mean_final']:.2%} | "
                     f"{100 * row[f'{a}_gain_30']:+.2f} / {100 * row[f'{b}_gain_30']:+.2f} |")
    lines.extend(['', '起始权重也在相同场景评测。三种训练种子复用同一批场景，逐场运行次数与独立场景数分别记录。', '',
                  '[按训练种子对照](training_seed_pairs.csv) · [逐场结果](evaluation/reset_pairs.csv) · '
                  '[同状态续推](evaluation/recovery_pairs.csv) · [汇总](comparison.json)', ''])
    (folder / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
    return rows, averages


def main():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if not torch.cuda.is_available():
        raise RuntimeError('A local CUDA runtime is required.')
    torch.set_num_threads(1)
    validate_provenance()
    start = START / 'last.pt'
    verify_training(start)
    manifest = BASE_RUN / 'data_manifest.json'
    archived_scenes = read_json(PRIOR_EVALUATION)['scene_seeds']
    if len(set(COLLECTION_SEEDS + EVALUATION_SEEDS + archived_scenes)) != sum(map(len, (COLLECTION_SEEDS, EVALUATION_SEEDS, archived_scenes))):
        raise ValueError('Collection and evaluation scenarios overlap.')
    weights = MODEL_DIR / 'model.safetensors'
    pinned = {path: sha(path) for path in (start, manifest, weights, PROJECT / 'policy_config.json', PRIOR_EVALUATION)}
    if pinned[weights] != MODEL_SHA256:
        raise ValueError('Teacher weights differ from the local archive.')
    folder = OUTPUTS / 'cnn_recovery_training' / f'coverage_drop_{timestamp()}'
    folder.mkdir()
    write_json(folder / 'protocol.json', {
        'collection_seeds': COLLECTION_SEEDS, 'evaluation_seeds': EVALUATION_SEEDS, 'training_seeds': TRAINING_SEEDS,
        'fork_steps': FORK_STEPS, 'min_peak': MIN_PEAK, 'min_gain': MIN_GAIN, 'min_drop': MIN_DROP,
        'teacher_sampler_seeds': TEACHER_SEEDS, 'retry_if_fewer_usable_scenes': MIN_DIVERSE_CLIPS,
        'student_execution_steps': EXECUTION_STEPS, 'teacher_execution_steps': 8, 'max_steps': MAX_STEPS,
        'batch_size': BATCH_SIZE, 'updates': UPDATES, 'learning_rate': LR, 'corrective_slots_per_batch': RECOVERY_SLOTS,
        'training_deterministic_algorithms': True, 'input_sha256': {str(path): digest for path, digest in pinned.items()},
    })
    print('Coverage-drop recovery comparison:', folder, flush=True)
    config = torch.load(start, map_location='cpu', weights_only=True)['config']
    recovery, labels, collection = collect(folder / 'collection', start, config['position_scale'])
    base = make_policy_dataset('train', config, manifest)
    validation = DataLoader(make_policy_dataset('val', config, manifest), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate,
                            generator=torch.Generator().manual_seed(97))
    checkpoints = train_groups(folder, start, base, recovery, labels, validation)
    results = evaluate(folder, checkpoints, seeds=EVALUATION_SEEDS, case_selector=select_drop_cases)
    results['short_horizon'] = recovery_progress(folder, checkpoints)
    if any(sha(path) != digest for path, digest in pinned.items()):
        raise ValueError('A pinned input changed.')
    rows, averages = report(folder, collection, results)
    write_json(folder / 'comparison.json', {'status': 'complete', 'collection': collection, 'by_training_seed': rows,
                                            'across_training_seeds': averages, **results})
    print('Results:', folder / 'results.md', flush=True)
    return folder


if __name__ == '__main__':
    main()
