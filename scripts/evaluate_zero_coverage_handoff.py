"""Test cached official-policy recovery from zero-overlap states visited by CNN+MLP."""

import csv
import math
from statistics import mean

import torch

from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.pretrained_diffusion import MODEL_DIR, load_official_policy
from robot_agent.rollout import run_episode, timestamp
from scripts.check_pretrained_diffusion import validate_provenance
from scripts.evaluate_action_scales import write_csv, write_json
from scripts.evaluate_diffusion_handoff import Case, MAX_STEPS, SAMPLER_SEEDS, replay_controls, run_takeovers
from scripts.evaluate_light_act import read_json, sha
from scripts.prepare_pretrained_diffusion import MODEL_SHA256


STUDENT = OUTPUTS / 'cnn_recovery_training/comparison_20261120_154010_841853/original_only'
SCENES = list(range(900, 920))
FIRST_STEP, LAST_STEP = 48, 120
STUDENT_EXECUTION_STEPS = 2
MIN_MOTION = 5


def first_zero_after_motion(rows, initial_pose):
    x0, y0, angle0 = initial_pose
    moved = False
    for row in rows:
        step = int(row['step'])
        if step > LAST_STEP:
            break
        distance = math.hypot(float(row['block_x']) - x0, float(row['block_y']) - y0)
        angle = abs(math.degrees(math.remainder(float(row['block_angle']) - angle0, 2 * math.pi)))
        moved = moved or distance >= MIN_MOTION or angle >= MIN_MOTION
        if (moved and step >= FIRST_STEP and step % STUDENT_EXECUTION_STEPS == 0
                and float(row['coverage']) == 0.0 and row['terminated'] == row['truncated'] == 'False'):
            return step
    return None


def collect_candidates(folder, checkpoint):
    cases, inventory = [], []
    for seed in SCENES:
        path = folder / 'cnn_mlp' / f'seed_{seed}'
        summary = run_episode(checkpoint_path=checkpoint, seed=seed, max_steps=MAX_STEPS, output_dir=path,
                              save_video=False, verbose=False, execution_steps=STUDENT_EXECUTION_STEPS)
        with (path / 'trajectory.csv').open(newline='', encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
        fork = first_zero_after_motion(rows, summary['initial_block_pose'])
        item = {'seed': seed, 'fork_step': fork, 'student_success': summary['success'],
                'student_final': summary['final_coverage'], 'student_peak': summary['max_coverage'],
                'prior_peak': None, 'trajectory_sha256': sha(path / 'trajectory.csv')}
        if fork is not None:
            item['prior_peak'] = max(summary['initial_coverage'], *(float(row['coverage']) for row in rows[:fork]))
            cases.append(Case(seed, fork, path, summary, rows))
        inventory.append(item)
    write_csv(folder / 'candidate_inventory.csv', inventory)
    return cases, inventory


def write_report(folder, cases, inventory, trials):
    results = {row['seed']: row for row in inventory}
    wins = sum(row['teacher_success'] for row in trials)
    both = 0
    unique = 0
    lines = [
        '# CNN＋MLP 零覆盖率状态的接管测试', '',
        f'固定 {len(inventory)} 个采集初态。小模型先自行执行，每场取第 {FIRST_STEP} 至 {LAST_STEP} 步间'
        '第一个符合条件的偶数步。此时覆盖率为零，且 T 块此前已平移至少 5 个坐标单位或转动至少 5 度。'
        '筛选只使用交接前的信息。', '',
        '继续执行小模型作为对照。官方 Diffusion Policy 从完全相同的状态和最近两帧画面接管，'
        '两个采样种子各运行一次。两组都在原有的 300 步预算内执行，覆盖率严格超过 95% 时成功。', '',
        '| 场景 | 交接步 | 交接前最高覆盖率 | 小模型最终 | 官方最终（42） | 官方最终（43） |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for case in cases:
        pair = [row for row in trials if row['seed'] == case.seed]
        successful = [row['teacher_success'] for row in pair]
        both += all(successful)
        unique += any(successful)
        scores = [f"{row['teacher_final']:.3%}" + (' ✓' if row['teacher_success'] else '') for row in pair]
        lines.append(f"| {case.seed} | {case.fork_step} | {results[case.seed]['prior_peak']:.2%} | "
                     f"{pair[0]['control_final']:.2%} | {' | '.join(scores)} |")
    control = [results[case.seed] for case in cases]
    summary = {
        'selected_scenes': len(cases), 'teacher_trials': len(trials), 'teacher_successes': wins,
        'scenes_successful_in_either_sampler': unique, 'scenes_successful_in_both_samplers': both,
        'student_successes': sum(row['student_success'] for row in control),
        'student_mean_final': mean(row['student_final'] for row in control),
        'teacher_mean_final': mean(row['teacher_final'] for row in trials),
        'teacher_trials_regaining_overlap': sum(row['teacher_peak_after_fork'] > 0 for row in trials),
        'scenes_with_prior_overlap': sum(row['prior_peak'] > 0 for row in control),
        'recorded_successful_recovery_actions': sum(row['teacher_steps'] for row in trials if row['teacher_success']),
    }
    lines.extend([
        '',
        f"筛得 {len(cases)}/{len(inventory)} 个场景。官方接管完成 {wins}/{len(trials)} 次，"
        f"其中 {both} 个场景在两种采样下都成功。"
        f"小模型继续执行完成 {summary['student_successes']}/{len(cases)} 场。", '',
        f"官方接管平均最终覆盖率为 {summary['teacher_mean_final']:.2%}，"
        f"小模型继续执行为 {summary['student_mean_final']:.2%}。"
        f"成功接管轨迹含 {summary['recorded_successful_recovery_actions']:,} 个动作。", '',
        '所有入选场景及接管片段均属于采集数据。本轮衡量这些零覆盖率状态是否能被已有官方策略挽回，'
        '尚未用于拟合学生策略。落盘的动作和两帧观测可供后续训练验证。', '',
        '[预设协议](protocol.json) · [采集清单](candidate_inventory.csv) · '
        '[接管结果](paired_results.csv) · [逐场回放核对](controls.json)', '',
    ])
    write_json(folder / 'comparison.json', summary)
    (folder / 'results.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    validate_provenance()
    torch.set_num_threads(1)
    student = STUDENT / 'last.pt'
    teacher = MODEL_DIR / 'model.safetensors'
    expected_student = read_json(STUDENT / 'training_summary.json')['checkpoint_sha256']
    config = PROJECT / 'policy_config.json'
    hashes = {student: expected_student, teacher: MODEL_SHA256, config: sha(config)}
    if not torch.cuda.is_available() or any(sha(path) != expected for path, expected in hashes.items()):
        raise ValueError('Expected the local CUDA runtime and the pinned checkpoints.')
    folder = OUTPUTS / 'zero_coverage_handoff' / f'comparison_{timestamp()}'
    folder.mkdir(parents=True)
    write_json(folder / 'protocol.json', {
        'collection_scene_ids': SCENES, 'student_execution_steps': STUDENT_EXECUTION_STEPS,
        'max_episode_steps': MAX_STEPS, 'fork_step_window': [FIRST_STEP, LAST_STEP],
        'fork_step_rule': 'first even step after recorded block motion with exactly zero coverage',
        'block_motion_threshold_world_units_or_degrees': MIN_MOTION, 'teacher_sampler_seeds': SAMPLER_SEEDS,
        'input_sha256': {str(path): digest for path, digest in hashes.items()},
    })
    print('Zero-coverage handoff:', folder, flush=True)
    cases, inventory = collect_candidates(folder, student)
    if not cases:
        raise ValueError('The collection contained no matching handoff states.')
    controls = replay_controls(cases, folder)
    print(f'Verified {len(cases)}/{len(SCENES)} candidate scenes with zero coverage.', flush=True)
    model, _ = load_official_policy(device='cuda')
    trials = []
    for seed in SAMPLER_SEEDS:
        result = run_takeovers(model, cases, controls, folder, seed)
        trials.extend(result)
        print(f'Sampler {seed}: completed {sum(row["teacher_success"] for row in result)}/{len(result)}.', flush=True)
    if any(sha(path) != expected for path, expected in hashes.items()):
        raise ValueError('An experiment input changed.')
    write_csv(folder / 'paired_results.csv', trials)
    write_report(folder, cases, inventory, trials)
    print('Results:', folder / 'results.md', flush=True)
    return folder


if __name__ == '__main__':
    main()
