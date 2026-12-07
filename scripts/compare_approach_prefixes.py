"""Test whether ordinary-start demonstrations improve the existing PushT handoff rate."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from robot_agent.data_io import OUTPUTS
from robot_agent.policy_inputs import make_policy_dataset
from robot_agent.rollout import timestamp
from scripts.compare_cnn_recovery_training import BASE_RUN, RecoveryActionSequences, collate, fine_tune
from scripts.compare_diffusion_recovery_training import BATCH_SIZE, LR, RECOVERY_SLOTS, UPDATES
from scripts.compare_handoff_recovery_sampling import read_csv, tensor_sha
from scripts.compare_iterative_recovery import schedule, verify_training
from scripts.compare_near_goal_training import REFERENCE, save_clip
from scripts.evaluate_action_scales import assert_same_scene, write_csv, write_json
from scripts.evaluate_diffusion_handoff import Case, capture_frame, replay_controls, replay_rows, replay_to_fork
from scripts.evaluate_diffusion_recovery_training import run_cnn_takeovers
from scripts.evaluate_light_act import read_json, sha
from scripts.replicate_near_goal_switch import limit_threads, run_baseline, switch_points


BENCHMARK = OUTPUTS / 'cnn_recovery_training/near_goal_switch_replication_20261121_133320_305862'
TRAINING_SEED = 141
LABELS = {'baseline': '原 81 号', 'original_only': '81 号仅用原示范微调', 'approach': '81 号加入交接前示范'}


def export_approaches(folder, protocol):
    folder.mkdir()
    clips, pins = [], {}
    for source in sorted(REFERENCE.glob('seed_*')):
        summary_path, trace_path = source / 'summary.json', source / 'trajectory.csv'
        episode = read_json(summary_path)
        if episode['model'] != 'OfficialPretrainedDiffusionPolicy' or not episode['success']:
            continue
        seed = episode['seed']
        if seed in protocol['scene_seeds']:
            raise ValueError(f'Teacher scene {seed} overlaps the evaluation set.')
        rows = read_csv(trace_path)
        hit = switch_points(rows, protocol)['all_near']
        if hit is None:
            continue
        prefix = rows[:hit['step']]
        if len(prefix) != hit['step'] or float(prefix[-1]['coverage']) > .95:
            raise ValueError(f'Invalid approach prefix in scene {seed}.')
        case = Case(seed, 0, source, episode, rows)
        with ExitStack() as stack:
            env, previous, current, info, fork = replay_to_fork(case, stack)
            frames = [capture_frame(previous), capture_frame(current)]
            for row in prefix:
                _, current, info, _ = replay_rows(env, current, info, [row])
                frames.append(capture_frame(current))
        sampler = episode['sampler_seed_for_batch']
        save_clip(folder / f'sampler_{sampler}' / f'seed_{seed}', 0, prefix, frames)
        clips.append({'seed': seed, 'sampler_seed': sampler, 'fork_step': 0, 'fork_coverage': fork['coverage'],
                      'teacher_steps': len(prefix), 'teacher_final': hit['coverage'], 'teacher_success': False,
                      'verified_prefix': True, 'source_episode_success': True,
                      'handoff_step': hit['step'], 'handoff_position_error': hit['position_error'],
                      'source_trajectory': str(trace_path)})
        pins.update({path: sha(path) for path in (summary_path, trace_path)})
    if not clips:
        raise ValueError('No successful teacher rollout reached the frozen gate.')
    write_csv(folder / 'paired_results.csv', clips)
    return clips, pins


def train(folder, start, manifest, prefixes):
    config = start['config']
    base = make_policy_dataset('train', config, manifest)
    validation = DataLoader(make_policy_dataset('val', config, manifest), batch_size=BATCH_SIZE,
                            shuffle=False, collate_fn=collate, generator=torch.Generator().manual_seed(97))
    labels = {clip['seed']: 'approach' for clip in prefixes.episodes}
    control, mixed = schedule(base, [(prefixes, labels)], 1, seed=TRAINING_SEED)
    if (not torch.equal(control[:, :-RECOVERY_SLOTS], mixed[:, :-RECOVERY_SLOTS])
            or not bool(torch.all(mixed[:, -RECOVERY_SLOTS:] >= len(base)))):
        raise ValueError('Only the designated demonstration slots may differ between groups.')
    write_json(folder / 'schedule.json', {'sample_seed': TRAINING_SEED, 'matched_slots': BATCH_SIZE - RECOVERY_SLOTS,
                                         'original_sha256': tensor_sha(control), 'mixed_sha256': tensor_sha(mixed)})
    groups = (('original_only', base, control, 0),
              ('approach', ConcatDataset([base, prefixes]), mixed, RECOVERY_SLOTS))
    paths = {}
    for label, data, batches, slots in groups:
        fine_tune(start, data, validation, batches, folder / label, slots, seed=TRAINING_SEED)
        paths[label] = folder / label / 'last.pt'
        verify_training(paths[label])
    return paths


def evaluate(folder, path, reference, protocol, workers):
    seeds = protocol['scene_seeds']
    jobs = [(seed, path, folder / 'rollouts', protocol['episode_cap'], protocol['execution_steps']) for seed in seeds]
    cases, rows = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=limit_threads) as pool:
        for i, episode in enumerate(pool.map(run_baseline, jobs), 1):
            seed = seeds[i - 1]
            if episode['seed'] != seed:
                raise ValueError('Unexpected evaluation seed.')
            assert_same_scene(reference[seed], episode)
            source = Path(episode['output_dir'])
            trajectory = read_csv(source / episode['trajectory'])
            hit = switch_points(trajectory, protocol)['all_near']
            if hit:
                cases.append(Case(seed, hit['step'], source, episode, trajectory))
            rows.append({'seed': seed, 'handoff_step': hit['step'] if hit else None,
                         'handoff_coverage': hit['coverage'] if hit else None,
                         'success': episode['success'], 'final': episode['final_coverage'],
                         'source_trajectory': str(source / episode['trajectory'])})
            if i % 50 == 0:
                print(f'{folder.name} | {i}/{len(seeds)} starts, {len(cases)} handoffs so far.', flush=True)
    if cases:
        handoff = folder / 'handoff'
        handoff.mkdir()
        controls = replay_controls(cases, handoff)
        continued = run_cnn_takeovers(Path(protocol['specialist']), cases, controls, handoff / 'specialist', 'specialist',
                                      {'execution_steps': protocol['execution_steps'], 'evaluation_max_steps': protocol['episode_cap']})
        rows_by_seed = {row['seed']: row for row in rows}
        for branch in continued:
            if not branch['source_fork_verified']:
                raise ValueError('Unverified replayed handoff.')
            row = rows_by_seed[branch['seed']]
            row.update(success=branch['specialist_success'], final=branch['specialist_final'])
    return {row['seed']: row for row in rows}


def archived_results(protocol):
    data, reference = {}, {}
    for row in read_csv(BENCHMARK / 'paired_results.csv'):
        seed = int(row['seed'])
        source = BENCHMARK / 'baseline' / f'seed_{seed}'
        reference[seed] = read_json(source / 'summary.json')
        hit = bool(row['all_near_switch_step'])
        data[seed] = {'seed': seed, 'handoff_step': int(row['all_near_switch_step']) if hit else None,
                      'handoff_coverage': float(row['all_near_switch_coverage']) if hit else None,
                      'success': row['all_near_success'] == 'True', 'final': float(row['all_near_final']),
                      'source_trajectory': str(source / 'trajectory.csv')}
    if list(data) != protocol['scene_seeds']:
        raise ValueError('The archived benchmark has missing or reordered scenes.')
    return data, reference


def report(folder, groups, protocol, clips, window_count):
    seeds = protocol['scene_seeds']
    table = [{'seed': seed, **{f'{label}_{key}': value for label, rows in groups.items()
                             for key, value in rows[seed].items() if key != 'seed'}} for seed in seeds]
    write_csv(folder / 'paired_results.csv', table)
    n = len(seeds)
    metrics = {}
    lines = ['# PushT 交接前推进训练对照', '',
             f'从 {len(clips)} 条已有官方策略轨迹复放交接前片段，得到 {window_count:,} 个训练窗口。'
             f'同一 81 号权重出发，两组各更新 {UPDATES:,} 次，实验组每批用 {RECOVERY_SLOTS} 个交接前示范替换原样本。', '',
             f'固定 111 号、交接规则和 300 步预算，使用同一批 {n} 个普通开局。原 81 号复用既有评测。', '',
             '| 前半段策略 | 到达交接点 | 到达步数中位数 | 整场成功 | 平均最终覆盖率 |',
             '|---|---:|---:|---:|---:|']
    for label, data in groups.items():
        hits = [row['handoff_step'] for row in data.values() if row['handoff_step'] is not None]
        metrics[label] = {'handoffs': len(hits), 'handoff_rate': len(hits) / n,
                          'median_handoff_step': median(hits) if hits else None,
                          'successes': sum(row['success'] for row in data.values()),
                          'mean_final': mean(row['final'] for row in data.values())}
        metric = metrics[label]
        lines.append(f"| {LABELS[label]} | {len(hits)}/{n} ({len(hits) / n:.2%}) | {median(hits) if hits else '—'} | "
                     f"{metric['successes']}/{n} | {metric['mean_final']:.2%} |")
    pairs = {}
    draws = np.random.default_rng(20261121).integers(n, size=(10_000, n))
    for label in ('baseline', 'original_only'):
        control, experiment = groups[label], groups['approach']
        delta = np.array([int(experiment[s]['handoff_step'] is not None)
                          - int(control[s]['handoff_step'] is not None) for s in seeds])
        pairs[label] = {'new_handoffs': [s for s, d in zip(seeds, delta, strict=True) if d == 1],
                        'lost_handoffs': [s for s, d in zip(seeds, delta, strict=True) if d == -1],
                        'difference': float(delta.mean()),
                        'paired_bootstrap_95': np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}
    write_json(folder / 'summary.json', {'status': 'complete', 'training_seed': TRAINING_SEED, 'clips': len(clips),
                                         'windows': window_count, 'by_strategy': metrics, 'paired_handoffs': pairs})
    lines += ['', '[逐场对照](paired_results.csv) · [汇总](summary.json) · [设置](protocol.json)', '']
    (folder / 'results.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if not torch.cuda.is_available():
        raise RuntimeError('The existing CUDA environment is required.')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol = read_json(BENCHMARK / 'protocol.json')
    start_path, manifest = Path(protocol['baseline']), BASE_RUN / 'data_manifest.json'
    pins = {Path(path): digest for path, digest in protocol['input_sha256'].items()}
    pins.update({p: sha(p) for p in (manifest, BENCHMARK / 'paired_results.csv', BENCHMARK / 'protocol.json')})
    if any(sha(path) != digest for path, digest in pins.items()):
        raise ValueError('A benchmark input differs from its archived fingerprint.')
    verify_training(start_path)
    folder = OUTPUTS / 'cnn_recovery_training' / f'approach_prefixes_{timestamp()}'
    folder.mkdir()
    print('Approach experiment:', folder, flush=True)
    archived, reference = archived_results(protocol)
    clips, source_pins = export_approaches(folder / 'demonstrations', protocol)
    pins.update(source_pins)
    checkpoint = torch.load(start_path, map_location='cpu', weights_only=True)
    prefixes = RecoveryActionSequences(folder / 'demonstrations', checkpoint['config']['position_scale'],
                                       include_verified_prefixes=True)
    write_json(folder / 'protocol.json', {**protocol, 'benchmark': str(BENCHMARK), 'teacher_rollouts': str(REFERENCE),
                                          'training_seed': TRAINING_SEED, 'updates': UPDATES, 'batch_size': BATCH_SIZE,
                                          'learning_rate': LR, 'approach_samples_per_batch': RECOVERY_SLOTS,
                                          'input_sha256': {str(p): digest for p, digest in pins.items()}})
    print(f'Verified {len(clips)} teacher prefixes with {len(prefixes)} action windows.', flush=True)
    paths = train(folder, checkpoint, manifest, prefixes)
    groups = {'baseline': archived}
    for label, path in paths.items():
        groups[label] = evaluate(folder / label, path, reference, protocol, workers=5)
    if any(sha(path) != digest for path, digest in pins.items()):
        raise ValueError('An archived input changed during the experiment.')
    report(folder, groups, protocol, clips, len(prefixes))
    print('Results:', folder / 'results.md', flush=True)


if __name__ == '__main__':
    main()
