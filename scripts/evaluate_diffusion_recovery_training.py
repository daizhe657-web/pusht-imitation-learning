"""Evaluate recovery-data fine-tuning from reset and from shared PushT states."""

import argparse
from contextlib import ExitStack
import csv
import math
from pathlib import Path
from statistics import mean

import torch

from robot_agent.action_scaling import scale_and_clip_action
from robot_agent.action_sequence import ActionPlanBuffer
from robot_agent.local_diffusion import MODEL_NAME, make_local_policy
from robot_agent.policy_inputs import HistoryObservationBuffer, make_policy
from robot_agent.rollout import run_episode, timestamp
from scripts.batch_diffusion_policy import run_chunk
from scripts.evaluate_action_scales import assert_same_scene, write_csv, write_json
from scripts.evaluate_diffusion_handoff import Case, replay_controls, replay_to_fork, run_takeovers
from scripts.evaluate_light_act import read_json, sha
from scripts.evaluate_zero_coverage_handoff import first_zero_after_motion


GROUPS = ('starting_policy', 'original_only', 'with_recovery')
LABELS = {'starting_policy': '起始权重', 'original_only': '只用原示范', 'with_recovery': '混入纠偏示范',
          'uniform': '随机采样', 'stratified': '固定零覆盖率采样'}


def load_policy(checkpoint, expected_sha):
    if sha(checkpoint) != expected_sha:
        raise ValueError(f'Checkpoint checksum differs: {checkpoint}')
    data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if data['model'] != MODEL_NAME:
        raise ValueError('Expected the archived small diffusion model.')
    model = make_local_policy()
    model.load_state_dict(data['model_state_dict'], strict=True)
    return model.eval().requires_grad_(False).to('cuda')


def starting_state_cases(episodes, protocol):
    cases, prefixes = [], {}
    lost_threshold = protocol['loss_of_progress_threshold']
    for episode in episodes:
        source = Path(episode['output_dir'])
        with (source / episode['trajectory']).open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        if protocol.get('fork_rule') == 'zero_after_motion':
            fork_step = first_zero_after_motion(rows, episode['initial_block_pose'])
        else:
            fork_step = protocol['common_prefix_steps']
        if fork_step is None or episode['steps_executed'] <= fork_step:
            continue
        seed = episode['seed']
        case = Case(seed, fork_step, source, episode, rows)
        peak = max(episode['initial_coverage'], *(float(row['coverage']) for row in rows[:fork_step]))
        cases.append(case)
        prefixes[seed] = {'prefix_peak': peak, 'had_lost_progress': peak - case.fork_coverage >= lost_threshold}
    return cases, prefixes


def summarize(rows, label):
    return {
        'scenes': len(rows),
        'successes': sum(row[f'{label}_success'] for row in rows),
        'mean_final': mean(row[f'{label}_final'] for row in rows),
        'mean_peak': mean(row[f'{label}_peak'] for row in rows),
    }


def render_report(protocol, reset, recovery, lost):
    name = 'CNN＋MLP' if protocol.get('architecture') == 'cnn_mlp' else '小型 Diffusion Policy'
    groups = ('starting_policy', *protocol.get('training_groups', GROUPS[1:]))
    sampling = protocol.get('recovery_sampling') == 'uniform_vs_stratified'
    if sampling:
        comparison = (
            '每批共享 14 个原示范样本。随机组从纠偏池随机抽 2 个样本，'
            '分层组固定抽取 1 个零覆盖率样本和 1 个已恢复重叠的样本。'
        )
    else:
        comparison = (
            f"每批 {protocol['batch_size']} 个样本，混合组把其中 {protocol['recovery_slots_per_mixed_batch']} 个"
            '原示范样本替换为成功接管片段，其余原示范样本和训练条件保持一致。'
        )
    lines = [
        f"# {name} {'纠偏采样对照' if sampling else '纠偏数据对照'}", '',
        f"两组从同一份小模型权重开始，各微调 {protocol['updates']:,} 次。"
        + comparison + '两组均评测最后一份权重。', '',
        f"纠偏数据来自 {len(protocol['recovery_clips'])} 段成功轨迹、"
        f"{len(protocol['recovery_scene_ids'])} 个训练场景，共 {protocol['recovery_anchors']} 个有效训练锚点。"
        '评测采用一批不同的仿真初态。', '',
        '| 评测 | 权重 | 成功场次 | 平均最终覆盖率 | 平均最高覆盖率 |',
        '|---|---|---:|---:|---:|',
    ]
    for stage, stats in (('从零起步', reset), ('同状态续推', recovery), ('已回落子集', lost)):
        for label in groups:
            if label not in stats:
                continue
            row = stats[label]
            lines.append(f"| {stage} | {LABELS[label]} | {row['successes']}/{row['scenes']} | "
                         f"{row['mean_final']:.2%} | {row['mean_peak']:.2%} |")
    from_zero = protocol.get('fork_rule') == 'zero_after_motion'
    if from_zero:
        first, last = protocol['fork_step_window']
        pickup = (
            f'同状态续推使用第 {first} 至 {last} 步间首个符合条件的偶数步。'
            '小模型此前已明显移动 T 块，交接时覆盖率为零。'
            f"共筛得 {recovery['starting_policy']['scenes']}/{reset['starting_policy']['scenes']} 个场景。"
        )
    else:
        pickup = f"同状态续推由同一份起始策略先执行到第 {protocol['common_prefix_steps']} 步。"
    if sampling:
        exposure = protocol['sampling_exposure']
        lines.extend(['', f"随机组共抽到 {exposure['uniform']['zero_samples_drawn']:,} 个零覆盖率样本，"
                      f"分层组共抽到 {exposure['stratified']['zero_samples_drawn']:,} 个。"
                      f"随机组有 {exposure['uniform']['batches_without_zero_sample']:,} 批未抽到零覆盖率样本。"])
    lines.extend([
        '',
        pickup + '完整回放动作后复现交接状态，并核对交接前后的两帧画面。起始权重的续推成绩来自原轨迹。'
        '续推阶段的最高覆盖率从交接点开始计算，两组都在原来的 300 步预算内执行。',
        '',
        '已回落子集指交接时比交接前的最高覆盖率低至少 5 个百分点。',
        ('这次试验使用一个训练随机种子。' if name == 'CNN＋MLP'
         else '这次试验只用了一个训练随机种子和一个扩散采样种子。'), '',
        '[从零起步逐场结果](reset_pairs.csv) · [同状态续推逐场结果](recovery_pairs.csv) · [汇总](comparison.json)',
        '',
    ])
    return '\n'.join(lines)


@torch.inference_mode()
def run_cnn_takeovers(path, cases, controls, destination, label, protocol, *, action_delta_scale=1.0,
                      record_block_pose=False, restore_case=replay_to_fork):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = make_policy(saved['config'])
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.eval()
    scale = saved['config']['position_scale']
    results = []
    for case in cases:
        with ExitStack() as stack:
            env, previous, current, _, fork = restore_case(case, stack)
            expected = controls[case.seed]['fork']
            if (any(fork[key] != expected[key] for key in ('step', 'state', 'previous_frame_sha256', 'current_frame_sha256'))
                    or not math.isclose(fork['coverage'], expected['coverage'], rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f'Replayed state differs for scene {case.seed}.')
            history = HistoryObservationBuffer('two_frame')
            history.reset(previous['pixels'], previous['agent_pos'])
            history.append(current['pixels'], current['agent_pos'])
            plan = ActionPlanBuffer(protocol['execution_steps'])
            rows = []
            for step in range(case.fork_step + 1, protocol['evaluation_max_steps'] + 1):
                if not plan:
                    image, state = history.tensors(scale)
                    plan.set_plan(model(image, state)[0].numpy() * scale, step - 1)
                target, trace = plan.pop()
                action, _, _ = scale_and_clip_action(current['agent_pos'], target, action_delta_scale,
                                                      env.action_space.low, env.action_space.high)
                if not env.action_space.contains(action):
                    raise ValueError(f'Invalid target at scene {case.seed}, step {step}.')
                current, _, terminated, truncated, info = env.step(action)
                history.append(current['pixels'], current['agent_pos'])
                coverage, success = float(info['coverage']), bool(info['is_success'])
                if (success != (coverage > 0.95)
                        or (terminated or truncated) != (success or step == protocol['evaluation_max_steps'])):
                    raise ValueError(f'Inconsistent termination at scene {case.seed}, step {step}.')
                consumed = trace['plan_start_observation_step']
                rows.append({'step': step, 'target_x': float(action[0]), 'target_y': float(action[1]),
                             'coverage': coverage, 'success': success, 'plan_action_index': trace['plan_action_index'],
                             'plan_previous_observation_step': consumed - 1,
                             'plan_current_observation_step': consumed})
                if record_block_pose:
                    x, y, angle = map(float, info['block_pose'])
                    rows[-1].update(block_x=x, block_y=y, block_angle=angle)
                if terminated or truncated:
                    break
        folder = destination / f'seed_{case.seed}'
        folder.mkdir(parents=True)
        write_csv(folder / 'trajectory.csv', rows)
        result = {'seed': case.seed, 'fork': fork, 'source_fork_verified': True,
                  f'{label}_success': rows[-1]['success'], f'{label}_final': rows[-1]['coverage'],
                  f'{label}_peak_after_fork': max(fork['coverage'], *(row['coverage'] for row in rows)),
                  f'{label}_steps': len(rows)}
        write_json(folder / 'summary.json', result)
        results.append(result)
    return results


def evaluate(run, protocol):
    torch.set_num_threads(1)
    output = run / f'evaluation_{timestamp()}'
    output.mkdir()
    seeds = protocol['evaluation_scene_ids']
    sampler = protocol['evaluation_sampler_seed']
    cnn = protocol.get('architecture') == 'cnn_mlp'
    groups = ('starting_policy', *protocol.get('training_groups', GROUPS[1:]))
    checkpoint = {'starting_policy': (Path(protocol['start_checkpoint']), protocol['start_checkpoint_sha256'])}
    for label in groups[1:]:
        training = read_json(run / label / 'training_summary.json')
        if training['updates'] != protocol['updates']:
            raise ValueError('An evaluation candidate did not complete training.')
        checkpoint[label] = (run / label / 'last.pt', training['checkpoint_sha256'])
    reset = {}
    merged = {seed: {'seed': seed} for seed in seeds}
    for label, (path, expected_sha) in checkpoint.items():
        print(f'Evaluating {label} from reset on {len(seeds)} scenes.', flush=True)
        if cnn:
            if sha(path) != expected_sha:
                raise ValueError(f'Checkpoint checksum differs: {path}')
            reset[label] = [
                run_episode(checkpoint_path=path, seed=seed, max_steps=protocol['evaluation_max_steps'],
                            output_dir=output / label / 'reset' / 'model' / f'seed_{seed}', save_video=False,
                            verbose=False, execution_steps=protocol['execution_steps'])
                for seed in seeds
            ]
        else:
            policy = load_policy(path, expected_sha)
            reset[label], _ = run_chunk(policy, output / label / 'reset', seeds, protocol['evaluation_max_steps'], sampler,
                                        save_video=False, verbose=False, checkpoint=path, model_name=MODEL_NAME)
            del policy
        for control, row in zip(reset['starting_policy'], reset[label], strict=True):
            if control['seed'] != row['seed']:
                raise ValueError('Scene order differs.')
            assert_same_scene(control, row)
            merged[row['seed']].update({f'{label}_success': row['success'], f'{label}_final': row['final_coverage'],
                                         f'{label}_peak': row['max_coverage']})
    resets = list(merged.values())
    write_csv(output / 'reset_pairs.csv', resets)
    reset_stats = {label: summarize(resets, label) for label in groups}
    write_json(output / 'reset_summary.json', reset_stats)
    print('Reset evaluation finished:', reset_stats, flush=True)

    cases, prefixes = starting_state_cases(reset['starting_policy'], protocol)
    if not cases:
        raise ValueError('No scenes remained active at the scheduled handoff.')
    controls = replay_controls(cases, output)
    recovery_pairs = {}
    for case in cases:
        suffix = case.rows[case.fork_step:]
        recovery_pairs[case.seed] = {
            'seed': case.seed, 'fork_step': case.fork_step, 'fork_coverage': case.fork_coverage, **prefixes[case.seed],
            'starting_policy_success': controls[case.seed]['success'],
            'starting_policy_final': controls[case.seed]['final_coverage'],
            'starting_policy_peak': max(case.fork_coverage, *(float(row['coverage']) for row in suffix)),
        }
    for label in groups[1:]:
        path, expected_sha = checkpoint[label]
        print(f'Evaluating {label} from {len(cases)} shared states.', flush=True)
        if cnn:
            if sha(path) != expected_sha:
                raise ValueError(f'Checkpoint checksum differs: {path}')
            rows = run_cnn_takeovers(path, cases, controls, output / label / 'recovery', label, protocol)
        else:
            policy = load_policy(path, expected_sha)
            rows = run_takeovers(policy, cases, controls, output / label / 'recovery', sampler,
                                 label=label, save_observations=False)
            del policy
        for row in rows:
            recovery_pairs[row['seed']].update({f'{label}_success': row[f'{label}_success'],
                                                f'{label}_final': row[f'{label}_final'],
                                                f'{label}_peak': row[f'{label}_peak_after_fork']})
    pairs = list(recovery_pairs.values())
    write_csv(output / 'recovery_pairs.csv', pairs)
    recovery_stats = {label: summarize(pairs, label) for label in groups}
    if protocol.get('fork_rule') == 'zero_after_motion':
        for label in groups:
            recovery_stats[label]['regained_overlap'] = sum(row[f'{label}_peak'] > 0 for row in pairs)
            recovery_stats[label]['reached_half_coverage'] = sum(row[f'{label}_peak'] >= 0.5 for row in pairs)
    lost = [row for row in pairs if row['had_lost_progress']]
    lost_stats = {label: summarize(lost, label) for label in groups} if lost else {}
    for path, expected_sha in checkpoint.values():
        if sha(path) != expected_sha:
            raise ValueError('A checkpoint changed during evaluation.')
    write_json(output / 'comparison.json', {
        'status': 'complete', 'from_reset': reset_stats, 'same_state': recovery_stats, 'lost_progress_subset': lost_stats,
        'paired_initial_states_verified': len(resets), 'paired_recovery_states_verified': len(pairs),
    })
    (output / 'results.md').write_text(render_report(protocol, reset_stats, recovery_stats, lost_stats), encoding='utf-8')
    print('Results:', output / 'results.md', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    evaluate(args.run.resolve(), read_json(args.run / 'protocol.json'))


if __name__ == '__main__':
    main()
