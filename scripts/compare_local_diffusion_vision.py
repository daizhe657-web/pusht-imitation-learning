"""Compare random and transferred vision in the same small PushT Diffusion Policy."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.local_diffusion import MODEL_NAME, make_local_policy
from robot_agent.rollout import timestamp
from scripts.batch_diffusion_policy import run_chunk
from scripts.check_pretrained_diffusion import validate_provenance
from scripts.evaluate_action_scales import assert_same_scene, write_csv, write_json
from scripts.evaluate_light_act import read_json, sha
from scripts.train_local_diffusion import main as train


MANIFEST = OUTPUTS / 'local_diffusion/run_20261120/data_manifest.json'
MODES = ('random', 'official')


def evaluate(train_dir, update, budget, seeds, max_steps, destination):
    weight = train_dir / ('last.pt' if update == budget else f'update_{update}.pt')
    digest = sha(weight)
    snapshot = torch.load(weight, map_location='cpu', weights_only=True)
    if snapshot['update'] != update or snapshot['model'] != MODEL_NAME:
        raise ValueError('The saved candidate does not match the evaluation protocol.')
    model = make_local_policy()
    model.load_state_dict(snapshot['model_state_dict'], strict=True)
    model.eval().requires_grad_(False).to('cuda')
    print(f'Evaluating {destination.name}, initialization {train_dir.name}, update {update}.', flush=True)
    episodes, _ = run_chunk(model, destination, seeds, max_steps, 42, save_video=False, verbose=False,
                            checkpoint=weight, model_name=MODEL_NAME, execution_steps=8)
    if sha(weight) != digest:
        raise ValueError('A checkpoint changed during evaluation.')
    row = {
        'update': update, 'checkpoint_sha256': digest, 'scenes': len(episodes),
        'successes': sum(item['success'] for item in episodes),
        'mean_final_coverage': mean(item['final_coverage'] for item in episodes),
        'mean_peak_coverage': mean(item['max_coverage'] for item in episodes),
        'noise_mse': snapshot['val_noise_mse'],
    }
    write_json(destination / 'summary.json', row)
    print(f"Success {row['successes']}/{row['scenes']} | final {row['mean_final_coverage']:.2%}", flush=True)
    return row, episodes


def verify_pairs(control, treatment):
    for left, right in zip(control, treatment, strict=True):
        if left['seed'] != right['seed']:
            raise ValueError('The scene order differs.')
        assert_same_scene(left, right)


def render_report(results, protocol):
    lines = [
        '# 小型 Diffusion Policy 视觉迁移对照',
        '',
        f"两组使用同一个小型动作网络和 100 条训练演示，各做 {protocol['updates']:,} 次更新。"
        '官方组只复制 RGB 编码器的初始权重，两组编码器都参与训练。',
        '',
        '| 场景 | 视觉初始化 | 更新次数 | 成功场次 | 平均最终覆盖率 | 平均最高覆盖率 |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for stage in ('development', 'confirmation'):
        for mode in MODES:
            rows = results[stage][mode]
            for row in rows if stage == 'development' else [rows]:
                stage_label = '开发' if stage == 'development' else '新场景'
                mode_label = '随机' if mode == 'random' else '官方'
                lines.append(f"| {stage_label} | {mode_label} | {row['update']} | "
                             f"{row['successes']}/{row['scenes']} | {row['mean_final_coverage']:.2%} | "
                             f"{row['mean_peak_coverage']:.2%} |")
    lines.extend([
        '',
        '两组分别在开发场景上按成功场次、平均最终覆盖率、较早的更新次数依次选权重。'
        '新场景只评测已选好的两份权重。',
        '',
        '本轮使用单次训练初始化种子和单个扩散采样种子。官方视觉编码器已经在 PushT 上训练过，'
        '实验衡量的是复用这份缓存权重的效果。预留的本地示范测试集未用于本轮训练或选模。',
        '',
        '[完整汇总](comparison.json) · [新场景逐场成绩](confirmation_pairs.csv) · [预设协议](protocol.json)',
        '',
    ])
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Run four updates and short rollouts to check the pipeline.')
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError('Use the existing CUDA diffusion runtime.')
    provenance = validate_provenance()
    torch.set_num_threads(1)
    updates = 4 if args.smoke else 3240
    snapshots = [updates // 2, updates]
    development_seeds = [200, 201] if args.smoke else list(range(200, 220))
    confirmation_seeds = [700, 701] if args.smoke else list(range(720, 740))
    max_steps = 9 if args.smoke else 300
    folder = OUTPUTS / 'local_diffusion' / f"{'vision_smoke' if args.smoke else 'vision_transfer'}_{timestamp()}"
    folder.mkdir()
    inputs = {path: sha(path) for path in (MANIFEST, PROJECT / 'policy_config.json')}
    protocol = {
        'smoke': args.smoke, 'updates': updates, 'snapshot_updates': snapshots, 'train_seed': 42,
        'batch_size': 16, 'development_seeds': development_seeds, 'confirmation_seeds': confirmation_seeds,
        'max_steps': max_steps, 'inference_sampler_seed': 42, 'execution_steps': 8,
        'manifest': str(MANIFEST), 'manifest_sha256': inputs[MANIFEST],
        'selection_order': ['successes', 'mean_final_coverage', 'earlier_update'],
    }
    write_json(folder / 'protocol.json', protocol)
    write_json(folder / 'vision_source.json', provenance)
    print('Vision initialization comparison:', folder, flush=True)
    training = {}
    for mode in MODES:
        train(['--manifest', str(MANIFEST), '--output-dir', str(folder / mode),
               '--vision-init', mode, '--updates', str(updates), '--eval-every', str(updates // 4),
               '--snapshot-updates', *map(str, snapshots)])
        training[mode] = read_json(folder / mode / 'protocol.json')
    different = {'initialization', 'initial_state_hashes', 'vision_initialization',
                 'transferred_vision_tensors', 'vision_checkpoint_sha256'}
    left, right = training['random'], training['official']
    if ({k: v for k, v in left.items() if k not in different}
            != {k: v for k, v in right.items() if k not in different}):
        raise ValueError('The training protocols differ beyond vision initialization.')
    if (left['initial_state_hashes']['nonvision'] != right['initial_state_hashes']['nonvision']
            or left['initial_state_hashes']['vision'] == right['initial_state_hashes']['vision']
            or left['transferred_vision_tensors'] != 0 or right['transferred_vision_tensors'] != 65):
        raise ValueError('The initial state does not match the planned comparison.')

    results = {'development': {mode: [] for mode in MODES}, 'confirmation': {}}
    for update in snapshots:
        paired = []
        for mode in MODES:
            row, episodes = evaluate(folder / mode, update, updates, development_seeds, max_steps,
                                     folder / mode / f'development_{update}')
            results['development'][mode].append(row)
            paired.append(episodes)
        verify_pairs(*paired)
    selected = {
        mode: max(rows, key=lambda row: (row['successes'], row['mean_final_coverage'], -row['update']))
        for mode, rows in results['development'].items()
    }
    write_json(folder / 'selected_on_development.json', selected)
    paired = []
    for mode in MODES:
        row, episodes = evaluate(folder / mode, selected[mode]['update'], updates, confirmation_seeds, max_steps,
                                 folder / mode / 'confirmation')
        if row['checkpoint_sha256'] != selected[mode]['checkpoint_sha256']:
            raise ValueError('The selected candidate changed before confirmation.')
        results['confirmation'][mode] = row
        paired.append(episodes)
    verify_pairs(*paired)
    write_csv(folder / 'confirmation_pairs.csv', [
        {'seed': left['seed'], 'random_success': left['success'], 'official_success': right['success'],
         'random_final_coverage': left['final_coverage'], 'official_final_coverage': right['final_coverage']}
        for left, right in zip(*paired, strict=True)
    ])
    if any(sha(path) != digest for path, digest in inputs.items()):
        raise ValueError('An input manifest or the default policy configuration changed.')
    write_json(folder / 'comparison.json', {**results, 'status': 'complete', 'selected': selected,
                                             'initialization_pair_verified': True, 'paired_scenes_verified': True})
    (folder / 'results.md').write_text(render_report(results, protocol), encoding='utf-8')
    print('Results:', folder / 'results.md', flush=True)
    return folder


if __name__ == '__main__':
    main()
