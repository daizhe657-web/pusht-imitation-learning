"""Review saved diffusion evaluation files offline; no simulation, training or downloads."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

from robot_agent.data_io import OUTPUTS, PROJECT

os.environ.setdefault('MPLCONFIGDIR', str(OUTPUTS / 'matplotlib_cache'))

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from robot_agent.current_policy import LEGACY_CHECKPOINT, OFFICIAL_CHECKPOINT
from robot_agent.failure_analysis import index_batch_failures
from robot_agent.rollout import export_gif
from scripts.evaluate_action_scales import assert_same_scene, write_csv, write_json
from scripts.prepare_pretrained_diffusion import MODEL_SHA256, sha


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-dir', type=Path, default=OUTPUTS / 'batch_evaluations/batch_20261117_185004_515063')
    args = parser.parse_args()
    folder = args.batch_dir.resolve()
    batch = read_json(folder / 'batch_summary.json')
    assert batch['status'] == 'complete' and batch['policy_backend'] == 'pretrained_diffusion'
    old_folder = OUTPUTS / 'action_sequence_experiments/sequence_20261117_130830_664464'
    old = next(row for row in read_json(old_folder / 'experiment.json')['aggregate'] if row['cell'] == 'sequence_execute2')
    counts = {'model': 0, 'hold_position': 0}
    paired = []
    model_summaries = []
    keys = [(row['policy'], row['seed']) for row in batch['episodes']]
    assert len(keys) == len(set(keys)) == 2 * len(batch['seeds'])
    for episode in batch['episodes']:
        directory = (folder / episode['episode_summary']).parent
        summary = read_json(directory / 'summary.json')
        rows = read_rows(directory / 'trajectory.csv')
        assert len(rows) == summary['steps_executed'] == episode['steps']
        previous = np.asarray(summary['initial_position'])
        plans = read_json(directory / 'plans.json') if episode['policy'] == 'model' else None
        for index, row in enumerate(rows):
            assert int(row['step']) == index + 1
            np.testing.assert_allclose([float(row['before_x']), float(row['before_y'])], previous, rtol=0, atol=1e-12)
            previous = np.array([float(row['after_x']), float(row['after_y'])])
            coverage = float(row['coverage'])
            assert math.isfinite(coverage) and 0 <= coverage <= 1
            assert (row['success'] == 'True') == (coverage > .95)
            if index < len(rows) - 1:
                assert row['terminated'] == row['truncated'] == row['success'] == 'False'
            raw = np.array([float(row['raw_target_x']), float(row['raw_target_y'])])
            target = np.array([float(row['target_x']), float(row['target_y'])])
            np.testing.assert_array_equal(target, np.clip(raw, 0, 512).astype(np.float32))
            if plans is not None:
                origin = index - index % 8
                expected = {'plan_id': index // 8 + 1, 'plan_start_observation_step': origin,
                            'plan_action_index': index % 8, 'generated_action_index': 1 + index % 8,
                            'input_previous_observation_step': max(0, origin - 1),
                            'input_current_observation_step': origin, 'current_observation_step': index,
                            'denoising_calls_for_whole_batch': 100 if index % 8 == 0 else 0}
                for key, value in expected.items():
                    assert int(row[key]) == value, (episode['seed'], index, key)
                assert (row['plan_generated'] == 'True') == (index % 8 == 0)
                assert row['history_queue_verified'] == row['official_action_queue_verified'] == 'True'
                plan = plans[index // 8]
                assert plan['input_observation_steps'] == [max(0, origin - 1), origin]
                assert plan['generated_action_indices'] == list(range(1, 9))
                np.testing.assert_array_equal(raw, plan['raw_absolute_targets'][index % 8])
        assert summary['success'] == episode['success'] == (float(rows[-1]['coverage']) > .95)
        assert summary['final_coverage'] == episode['final_coverage'] == float(rows[-1]['coverage'])
        np.testing.assert_array_equal(previous, summary['final_position'])
        if plans is not None:
            assert len(plans) == math.ceil(len(rows) / 8)
            model_summaries.append(summary)
            historical = read_json(old_folder / 'evaluation/sequence_execute2' / f"seed_{episode['seed']}/summary.json")
            control = read_json(folder / 'hold_position' / f"seed_{episode['seed']}/summary.json")
            assert_same_scene(historical, summary)
            assert_same_scene(control, summary)
            capture = cv2.VideoCapture(str(directory / summary['video']))
            decoded = 0
            try:
                assert capture.isOpened()
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    assert frame.shape == (384, 384, 3)
                    decoded += 1
            finally:
                capture.release()
            assert decoded == len(rows) + 1 == summary['video_frames']
            paired.append({'seed': episode['seed'], 'local_final': historical['final_coverage'],
                           'diffusion_final': summary['final_coverage'], 'diffusion_success': summary['success']})
        counts[episode['policy']] += len(rows)
    for policy, aggregate in batch['aggregate'].items():
        episodes = [row for row in batch['episodes'] if row['policy'] == policy]
        assert aggregate['episodes'] == len(episodes)
        assert aggregate['successes'] == sum(row['success'] for row in episodes)
        assert math.isclose(aggregate['mean_final_coverage'], np.mean([row['final_coverage'] for row in episodes]), abs_tol=1e-12)
    for seed in (218, 214):
        directory = folder / 'model' / f'seed_{seed}'
        summary = read_json(directory / 'summary.json')
        summary['gif_preview'] = export_gif(directory / 'rollout.mp4').name
        write_json(directory / 'summary.json', summary)
        episode = next(row for row in batch['episodes'] if row['policy'] == 'model' and row['seed'] == seed)
        episode['gif_preview'] = str((directory / summary['gif_preview']).relative_to(folder))
    batch['gif_preview_seeds'] = [218, 214]
    write_json(folder / 'batch_summary.json', batch)
    write_csv(folder / 'episodes.csv', batch['episodes'])
    failures = index_batch_failures(folder)
    model_failures = [case for case in failures['failures'] if case['policy'] == 'model']
    assert len(model_failures) == len(batch['seeds']) - batch['aggregate']['model']['successes']
    assert len({case['case_id'] for case in failures['failures']}) == len(failures['failures'])
    assert sha(OFFICIAL_CHECKPOINT) == MODEL_SHA256
    legacy_hash = sha(LEGACY_CHECKPOINT)
    assert legacy_hash == '56efe331c4a6260f14dc7109f7e1d0ba37c10d04c5666551069fa00407238aeb'
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    values = [batch['aggregate']['hold_position']['mean_final_coverage'], old['mean_final_coverage'], batch['aggregate']['model']['mean_final_coverage']]
    bars = axes[0].bar(['Hold position\n0/30', 'Local sequence E2\n0/30', 'Pretrained diffusion\n14/30'], np.array(values) * 100, color=['gray', '#cc9146', '#317caf'])
    axes[0].bar_label(bars, fmt='%.2f%%'); axes[0].set_ylim(0, 105)
    axes[0].set_ylabel('Mean final coverage (%)')
    axes[0].set_title('Same 30 development scenes; different training data/budgets')
    axes[1].plot([row['local_final'] * 100 for row in paired], 'o-', label='Local sequence, execute 2')
    axes[1].plot([row['diffusion_final'] * 100 for row in paired], 'o-', label='Pretrained diffusion')
    axes[1].axhline(95, color='gray', linestyle=':', label='Success threshold (>95%)')
    axes[1].set_xticks(range(0, 30, 3), [str(row['seed']) for row in paired[::3]])
    axes[1].set_xlabel('Scene seed'); axes[1].set_ylabel('Final coverage (%)'); axes[1].legend(fontsize=8)
    fig.savefig(folder / 'comparison.png', dpi=160); plt.close(fig)
    write_csv(folder / 'paired_comparison.csv', paired)
    verification = {'passed': True, 'episodes_checked': len(keys), 'steps_checked': counts,
                    'total_steps_checked': sum(counts.values()), 'model_videos_decoded': len(model_summaries),
                    'initial_states_paired_with_hold_and_local_model': True,
                    'history_times_action_queue_plan_indices_bounds_success_and_stop_checked': True,
                    'official_checkpoint_sha256': MODEL_SHA256, 'legacy_checkpoint_sha256': legacy_hash,
                    'model_failures': len(model_failures), 'failure_counts': failures['counts'],
                    'paired_final_better': sum(row['diffusion_final'] > row['local_final'] + 1e-12 for row in paired),
                    'paired_final_worse': sum(row['diffusion_final'] < row['local_final'] - 1e-12 for row in paired),
                    'parameters_updated': False, 'downloads_performed_in_switch': False,
                    'llm_api_called_in_switch': False, 'reserved_local_test_evaluated': False}
    write_json(folder / 'verification.json', verification)
    report = f"""# 已切换到官方预训练 Diffusion Policy

当前默认策略由根目录 `policy_config.json` 管理。复用 D 盘已有的权重、源码和隔离运行环境；本轮没有下载、安装、重新训练或调用大模型 API。旧模型和所有实验文件保留。通用仿真、单步和批量入口已切换；Agent 的默认失败查询批次也同步到本次评测。

## 这次具体换了什么

原本本地小型 CNN＋MLP 策略改为约 2.627 亿参数的官方策略：ResNet18 提取画面特征，条件一维 U-Net 通过 100 次 DDPM 去噪生成动作序列。输入连续两帧画面与推杆位置，预测长度 16，执行索引 1～8 的八个绝对目标，再重新观察和规划。该权重已包含视觉编码器和归一化统计，不需要另下骨干权重。

新的位置输入保留原始坐标，由 checkpoint 内部 min/max 归一化；动作在内部还原坐标。旧模型的“除以/乘以 512”规则不适用于此入口。

## 30 个相同开发场景的结果

| 策略 | 成功数 | 平均最终覆盖率 |
|---|---:|---:|
| 保持当前位置 | 0/30 | 7.14% |
| 原本地八步预测、执行两步 | 0/30 | 19.49% |
| 官方预训练 Diffusion Policy | 14/30（46.7%） | 85.85% |

环境 seed 为 100～109、200～219；每场最多 300 个控制步，覆盖率严格大于 95% 时成功并立即停止。模型平均初始覆盖率 7.14%，平均增量 78.71 个百分点。逐场最终覆盖率相对旧八步执行两步策略：{verification['paired_final_better']} 场提高、{verification['paired_final_worse']} 场下降。仍有 16 场失败，不能称为可靠完成全部任务。

![相同场景结果比较]({(folder / 'comparison.png').as_posix()})

本次采用固定 30 场并行推理、一个全局随机数流 seed 42，终止槽保持最后观测且不再执行环境动作。改变批量大小、场景列表或顺序会改变每场抽到的扩散噪声，因此与单场运行的 seed 42 不保证轨迹相同。例如批量 seed 100 未成功；默认单场 seed 100 在 185 步达到 95.27%，两者并不矛盾。

本次批量模型阶段用时约 180 秒，峰值分配显存约 {max(row['peak_torch_cuda_allocated_mib'] for row in model_summaries):.1f} MiB。单场每次八步规划约 2.3 秒，尚未满足 10Hz 仿真的实时要求；批量吞吐不能当作单场控制延迟。

## 自己运行

在 Anaconda Prompt 中：

```bat
cd /d D:\\codepy\\robot_agent
D:\\conda-envs\\pytorch\\python.exe -m scripts.rollout_policy --seed 100 --gif
```

入口会自动使用已经存在的 `external/diffusion_runtime` 解释器。输出视频和 GIF 在新建的 `outputs/rollouts` 子目录；缺文件时停止，不自动下载。只演示一步用 `-m scripts.one_step_policy --seed 100`。

精确重复本次批量配置（约 3 分钟模型评测，另有载入和归档时间）：

```bat
D:\\conda-envs\\pytorch\\python.exe -m scripts.batch_evaluate --seeds 100 101 102 103 104 105 106 107 108 109 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219 --batch-size 30 --sampler-seed 42
```

## 看成功与失败

- [成功示例 seed 218：111 步，95.17%](model/seed_218/rollout_preview.gif)
- [失败示例 seed 214：300 步，24.59%](model/seed_214/rollout_preview.gif)
- [逐场结果](episodes.csv)、[原始批次汇总](batch_summary.json)、[逐步核对](verification.json)
- [16 条模型失败的证据索引](analysis/failure_cases.json)

## 结论的边界

提升说明当前采用的整套预训练策略在这些开发场景上更有效。它同时改变了网络、参数规模、训练数据、训练预算及动作生成方法，不能据此证明此前失败只因模型简单。官方训练划分不遵循本地预留测试集；本结果不是本地独立测试成绩，也不是架构单变量对照。本轮没有读取本地预留测试轨迹。

下一步优先复盘剩余 16 场失败，并在事先固定的新场景与多个采样 seed 下检验稳定性；额外下载仍需先征得用户同意。
"""
    (folder / 'analysis_zh.md').write_text(report, encoding='utf-8')
    print(json.dumps(verification, ensure_ascii=True))
    print('Report:', folder / 'analysis_zh.md')


if __name__ == '__main__':
    main()
