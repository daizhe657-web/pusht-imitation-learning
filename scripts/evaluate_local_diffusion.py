"""Evaluate the locally trained narrow Diffusion Policy with the cached official control loop."""

import argparse
from pathlib import Path

import numpy as np
import torch

from robot_agent.data_io import OUTPUTS
from robot_agent.local_diffusion import MODEL_NAME, make_local_policy
from robot_agent.rollout import timestamp
from scripts.batch_diffusion_policy import run_chunk
from scripts.evaluate_action_scales import assert_same_scene, write_csv, write_json
from scripts.evaluate_light_act import read_json, sha


OFFICIAL_BATCH = OUTPUTS / 'batch_evaluations/batch_20261117_185004_515063'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    if not run.is_relative_to((OUTPUTS / 'local_diffusion').resolve()):
        parser.error('Choose a run under outputs/local_diffusion.')
    protocol = read_json(run / 'protocol.json')
    training = read_json(run / 'training_summary.json')
    checkpoint = run / 'best.pt'
    if training['status'] != 'training_complete' or sha(checkpoint) != training['best_sha256']:
        raise ValueError('Expected a completed run with a verified best checkpoint.')

    official = read_json(OFFICIAL_BATCH / 'batch_summary.json')
    seeds = protocol['evaluation_seeds']
    max_steps = protocol['max_steps']
    sampler_seed = protocol['sampler_seed']
    if (official['seeds'], official['max_steps'], official['sampler_seed'], official['batch_size']) != (seeds, max_steps, sampler_seed, len(seeds)):
        raise ValueError('The historical official run does not match the scene and sampling protocol.')
    reference = {row['seed']: row for row in official['episodes'] if row['policy'] == 'model'}
    if len(reference) != len(seeds) or official['status'] != 'complete':
        raise ValueError('Expected the complete official comparison batch.')

    torch.set_num_threads(1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    policy = make_local_policy()
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if saved['model'] != MODEL_NAME or saved['update'] != training['best_update']:
        raise ValueError('Checkpoint metadata disagrees with the training run.')
    policy.load_state_dict(saved['model_state_dict'], strict=True)
    policy.eval().to(device)
    directory = run / f'evaluation_{timestamp()}'
    directory.mkdir()
    results, runtime = run_chunk(policy, directory, seeds, max_steps, sampler_seed, save_video=False,
                                 checkpoint=checkpoint, model_name=MODEL_NAME)
    episodes = []
    for result in results:
        old = reference[result['seed']]
        assert_same_scene(read_json(OFFICIAL_BATCH / old['episode_summary']), result)
        episodes.append({'seed': result['seed'], 'local_success': result['success'], 'official_success': old['success'],
                         'local_final_coverage': result['final_coverage'], 'official_final_coverage': old['final_coverage'],
                         'local_max_coverage': result['max_coverage'], 'steps': result['steps_executed']})
    if sha(checkpoint) != training['best_sha256']:
        raise ValueError('Checkpoint changed during evaluation.')
    aggregate = {'episodes': len(results), 'successes': sum(row['success'] for row in results),
                 'mean_final_coverage': float(np.mean([row['final_coverage'] for row in results])),
                 'mean_max_coverage': float(np.mean([row['max_coverage'] for row in results])),
                 'mean_coverage_gain': float(np.mean([row['coverage_gain'] for row in results]))}
    official_scores = official['aggregate']['model']
    write_csv(directory / 'paired_results.csv', episodes)
    write_json(directory / 'evaluation_summary.json', {'status': 'complete', 'device': device, 'checkpoint': str(checkpoint),
               'checkpoint_sha256': training['best_sha256'], 'local': aggregate, 'official': official_scores,
               'official_reference': str(OFFICIAL_BATCH), 'same_initial_observations_verified': True, 'runtime': runtime})

    lines = ['# 本地训练的小型 Diffusion Policy', '',
             '使用本地缓存的 LeRobot 3c0a209 源码。保留 ResNet18 和 100 步 DDPM，缩小动作去噪 U-Net，从随机权重开始训练。', '',
             f"模型有 {training['parameters']:,} 个可训练参数。用 {protocol['train_episodes']} 条演示轨迹训练 {training['updates']:,} 次更新，{protocol['validation_episodes']} 条用于选权重。",
             f"验证噪声 MSE 从 {training['initial_val_noise_mse']:.5f} 降到 {training['best_val_noise_mse']:.5f}，最佳检查点在第 {training['best_update']:,} 次更新。", '',
             '两组评测使用相同 30 场初始图像和状态、每场 300 步上限、两帧观测、生成 16 步动作并执行当前起的 8 步。', '',
             '| 策略 | 成功数 | 平均最终覆盖率 |', '|---|---:|---:|',
             f"| 本地从头训练 | {aggregate['successes']}/{aggregate['episodes']} | {aggregate['mean_final_coverage']:.2%} |",
             f"| 官方预训练 | {official_scores['successes']}/{official_scores['episodes']} | {official_scores['mean_final_coverage']:.2%} |", '',
             '官方权重的训练数据、训练预算与模型规模均有差异。这组成绩比较了两套训练成品的表现。', '',
             '[训练记录](../metrics.csv) · [逐场结果](paired_results.csv) · [评测记录](evaluation_summary.json)', '']
    (directory / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Local result:', aggregate, flush=True)
    print('Report:', directory / 'results.md', flush=True)
    return directory


if __name__ == '__main__':
    main()
