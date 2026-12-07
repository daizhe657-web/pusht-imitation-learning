"""共享的闭环评测：模型和保持当前位置基线使用同一环境、步数与指标。"""

import csv
import hashlib
import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import cv2
import gymnasium as gym
import gym_pusht
import numpy as np
import torch

from .data_io import OUTPUTS, PROJECT
from .policy_inputs import HistoryObservationBuffer, checkpoint_observation_mode, make_policy
from .action_scaling import scale_and_clip_action
from .action_sequence import ActionPlanBuffer
from .temporal_ensemble import TemporalActionEnsemble


# Historical checkpoint constant, retained for frozen experiments and comparisons.
# Current runtime selection is read from policy_config.json when no path is supplied.
DEFAULT_CHECKPOINT = PROJECT / "outputs/history_experiments/history_20261117_104804_349840/two_frame/best.pt"


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")


def write_image(path, rgb):
    ok, image = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"Cannot save frame: {path}")
    image.tofile(str(path))


def export_gif(video_path):
    """MP4 的可选 GIF 预览，方便聊天中显示；只在 --gif 时调用。"""
    from PIL import Image

    capture = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot read video: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    if not frames or fps <= 0:
        raise RuntimeError("Cannot export an empty video.")
    palette = frames[0].quantize(colors=128)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    output = video_path.with_name("rollout_preview.gif")
    indexed[0].save(output, save_all=True, append_images=indexed[1:],
                    duration=round(1000 / fps), loop=0, optimize=True, disposal=2)
    return output


def run_episode(*, checkpoint_path=None, seed=100, max_steps=100,
                policy="model", output_dir=None, save_video=True, save_gif=False,
                verbose=True, action_delta_scale=1.0, execution_steps=None,
                temporal_ensemble=False, ensemble_window=None, ensemble_decay=0.01,
                device=None, sampler_seed=None):
    """返回已保存的 summary。该函数只评测，不更新模型权重。"""
    if policy not in ("model", "hold_position"):
        raise ValueError("policy must be model or hold_position.")
    if max_steps < 1:
        raise ValueError("max_steps must be positive.")
    if save_gif and not save_video:
        raise ValueError("GIF preview requires video recording.")
    if not math.isfinite(action_delta_scale) or action_delta_scale < 0:
        raise ValueError("Action delta scale must be finite and nonnegative.")
    if policy == "hold_position" and action_delta_scale != 1.0:
        raise ValueError("Action scaling is only defined for the model policy.")
    if temporal_ensemble and (policy != "model" or execution_steps not in (None, 1)):
        raise ValueError("Temporal ensembling requires a model query at every control step.")
    if not temporal_ensemble and ensemble_window is not None:
        raise ValueError("Set temporal_ensemble to use an ensemble window.")
    from .current_policy import select_policy
    selection = select_policy(checkpoint_path) if policy == 'model' else None
    if selection is not None and selection['backend'] == 'pretrained_diffusion':
        if action_delta_scale != 1.0 or temporal_ensemble:
            raise ValueError('The official diffusion policy uses its native normalization and action scale.')
        if execution_steps is not None and (type(execution_steps) is not int or not 1 <= execution_steps <= 8):
            raise ValueError('Official diffusion execution steps must be an integer from 1 to 8.')
        from .pretrained_diffusion import load_official_policy
        from scripts.check_pretrained_diffusion import run_scene, validate_provenance
        validate_provenance()
        model, inspection = load_official_policy(device=device or selection['device'])
        folder = Path(output_dir) if output_dir else OUTPUTS / 'rollouts' / f'rollout_{timestamp()}_seed_{seed}'
        result = run_scene(model, folder, seed, selection['sampler_seed'] if sampler_seed is None else sampler_seed,
                           max_steps, save_gif=save_gif, save_video=save_video, verbose=verbose,
                           execution_steps=execution_steps)
        (folder / 'model_inspection.json').write_text(json.dumps(inspection, indent=2), encoding='utf-8')
        if verbose:
            print('Current policy: official pretrained Diffusion Policy | output:', folder, flush=True)
        return result
    checkpoint_path = selection['checkpoint'] if selection is not None else (checkpoint_path or DEFAULT_CHECKPOINT)
    checkpoint_path = Path(checkpoint_path)
    checkpoint = None
    model = None
    scale = None
    model_name = "HoldPositionPolicy"
    observation_mode = "single_frame"
    history_buffer = None
    action_plan = None
    ensemble_buffer = None
    if policy == "model":
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model_name = checkpoint["config"]["model"]
        observation_mode = checkpoint_observation_mode(checkpoint["config"])
        model = make_policy(checkpoint["config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        scale = float(checkpoint["config"]["position_scale"])
        if observation_mode != "single_frame":
            history_buffer = HistoryObservationBuffer(observation_mode)
        if model_name in ("ActionSequenceBehaviorCloningPolicy", "LightACTPolicy"):
            execution_steps = 1 if execution_steps is None else execution_steps
            if (isinstance(execution_steps, bool) or not isinstance(execution_steps, int)
                    or not 1 <= execution_steps <= checkpoint["config"]["supervised_action_steps"]):
                raise ValueError("Execution steps must not exceed the number of supervised future actions.")
            if temporal_ensemble:
                window = checkpoint["config"]["supervised_action_steps"] if ensemble_window is None else ensemble_window
                ensemble_buffer = TemporalActionEnsemble(window=window, decay=ensemble_decay)
                if window > checkpoint["config"]["supervised_action_steps"]:
                    raise ValueError("The ensemble window must not use unsupervised outputs.")
            else:
                action_plan = ActionPlanBuffer(execution_steps)
    if temporal_ensemble and ensemble_buffer is None:
        raise ValueError("Temporal ensembling requires an action-sequence policy.")
    if action_plan is None and execution_steps not in (None, 1):
        raise ValueError("Multi-step execution requires an action-sequence policy.")

    folder = Path(output_dir) if output_dir else (
        OUTPUTS / "rollouts" / f"rollout_{timestamp()}_seed_{seed}")
    folder.mkdir(parents=True, exist_ok=False)
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos",
                   render_mode="rgb_array", observation_width=96, observation_height=96,
                   visualization_width=384, visualization_height=384)
    environment_max_steps = env.spec.max_episode_steps
    writer = None
    rows = []
    stop_reason = "step_limit"
    try:
        observation, reset_info = env.reset(seed=seed)
        if history_buffer is not None:
            history_buffer.reset(observation["pixels"], observation["agent_pos"])
        initial_position = observation["agent_pos"].copy()
        initial_block_pose = reset_info["block_pose"].copy()
        initial_state = np.concatenate([initial_position, initial_block_pose]).tolist()
        initial_image_hash = hashlib.sha256(observation["pixels"].tobytes()).hexdigest()
        # gym-pusht 0.1.8 的 reset 没有返回 coverage；使用 step 内同一计算方法。
        initial_coverage = float(env.unwrapped._get_coverage())
        initial_success = initial_coverage > float(env.unwrapped.success_threshold)
        first_frame = env.render()
        height, width = first_frame.shape[:2]
        fps = float(env.unwrapped.control_hz)
        if save_video:
            writer = cv2.VideoWriter(str(folder / "rollout.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError("Cannot create the MP4 video writer.")
            writer.write(cv2.cvtColor(first_frame, cv2.COLOR_RGB2BGR))
        write_image(folder / "initial.png", first_frame)
        if verbose:
            print("Output:", folder, flush=True)
            print("Policy:", policy, "| model:", model_name, flush=True)

        with (folder / "trajectory.csv").open("w", newline="", encoding="utf-8") as file:
            fields = ["step", "before_x", "before_y", "target_x", "target_y",
                      "after_x", "after_y", "block_x", "block_y", "block_angle",
                      "reward", "coverage", "success", "terminated", "truncated",
                      "raw_target_x", "raw_target_y", "scaled_target_x", "scaled_target_y",
                      "action_delta_scale", "action_clipped"]
            if history_buffer is not None:
                fields += ["input_previous_observation_step", "input_current_observation_step"]
                if history_buffer.history_steps > 2:
                    fields += ["input_history_observation_steps"]
            if action_plan is not None:
                fields += ["plan_id", "plan_start_observation_step", "plan_action_index",
                           "current_observation_step", "policy_called"]
            if ensemble_buffer is not None:
                fields += ["current_observation_step", "policy_called", "ensemble_count",
                           "ensemble_source_observation_steps", "ensemble_action_indices",
                           "ensemble_weights", "ensemble_targets", "prediction_targets"]
            csv_writer = csv.DictWriter(file, fieldnames=fields)
            csv_writer.writeheader()
            for step in range(1, max_steps + 1):
                before_position = observation["agent_pos"].copy()
                plan_metadata = None
                ensemble_metadata = None
                if policy == "hold_position":
                    # 基线取当前状态，绝不读取示范答案或模型输出。
                    raw_action = before_position.copy()
                else:
                    if action_plan is not None and action_plan:
                        raw_action, plan_metadata = action_plan.pop()
                    elif history_buffer is None:
                        image = torch.from_numpy(observation["pixels"]).permute(2, 0, 1).float().unsqueeze(0) / 255
                        state = torch.from_numpy(observation["agent_pos"]).float().unsqueeze(0) / scale
                    else:
                        image, state = history_buffer.tensors(scale)
                    if plan_metadata is None:
                        with torch.no_grad():
                            prediction = model(image, state)
                        if ensemble_buffer is not None:
                            targets = prediction.squeeze(0).numpy() * scale
                            raw_action, ensemble_metadata = ensemble_buffer.update(targets, step - 1)
                            ensemble_metadata["prediction_targets"] = targets.tolist()
                        elif action_plan is None:
                            raw_action = prediction.squeeze(0).numpy() * scale
                        else:
                            action_plan.set_plan(prediction.squeeze(0).numpy() * scale, step - 1)
                            raw_action, plan_metadata = action_plan.pop()
                action, scaled_target, action_clipped = scale_and_clip_action(
                    before_position, raw_action, action_delta_scale,
                    env.action_space.low, env.action_space.high,
                )
                if not np.isfinite(action).all() or not env.action_space.contains(action):
                    raise ValueError("The policy produced an invalid action.")

                next_observation, reward, terminated, truncated, info = env.step(action)
                position = next_observation["agent_pos"]
                block_pose = info["block_pose"]
                success = bool(info["is_success"])
                row = {"step": step, "before_x": float(before_position[0]),
                       "before_y": float(before_position[1]), "target_x": float(action[0]),
                       "target_y": float(action[1]), "after_x": float(position[0]),
                       "after_y": float(position[1]), "block_x": float(block_pose[0]),
                       "block_y": float(block_pose[1]), "block_angle": float(block_pose[2]),
                       "reward": float(reward), "coverage": float(info["coverage"]),
                       "success": success, "terminated": bool(terminated), "truncated": bool(truncated),
                       "raw_target_x": float(raw_action[0]), "raw_target_y": float(raw_action[1]),
                       "scaled_target_x": float(scaled_target[0]), "scaled_target_y": float(scaled_target[1]),
                       "action_delta_scale": action_delta_scale, "action_clipped": action_clipped}
                if history_buffer is not None:
                    history_indices = history_buffer.observation_steps()
                    if plan_metadata is not None:
                        planned_at = plan_metadata["plan_start_observation_step"]
                        history_indices = [max(0, planned_at - 1), planned_at]
                    previous_step, current_step = history_indices[-2:]
                    row.update(input_previous_observation_step=previous_step,
                               input_current_observation_step=current_step)
                    if history_buffer.history_steps > 2:
                        row["input_history_observation_steps"] = json.dumps(history_indices)
                if plan_metadata is not None:
                    row.update(plan_metadata)
                    row.update(current_observation_step=step - 1,
                               policy_called=plan_metadata["plan_action_index"] == 0)
                if ensemble_metadata is not None:
                    row.update({key: json.dumps(value) if isinstance(value, list) else value
                                for key, value in ensemble_metadata.items()})
                    row.update(current_observation_step=step - 1, policy_called=True)
                rows.append(row)
                csv_writer.writerow(row)
                file.flush()
                if writer is not None:
                    writer.write(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))
                if verbose and (step == 1 or step % 10 == 0 or terminated or truncated):
                    print(f"Step {step:03d} | position {position.tolist()} | "
                          f"reward {reward:.4f} | success {success}", flush=True)

                observation = next_observation
                if history_buffer is not None:
                    history_buffer.append(observation["pixels"], observation["agent_pos"])
                if terminated or truncated:
                    stop_reason = "success" if success else (
                        "environment_truncated" if truncated else "environment_terminated")
                    break
        write_image(folder / "final.png", env.render())
    finally:
        if writer is not None:
            writer.release()
        env.close()

    preview = export_gif(folder / "rollout.mp4").name if save_gif else None
    final_coverage = rows[-1]["coverage"]
    summary = {"schema_version": 3, "output_dir": str(folder.resolve()), "policy": policy,
               "action_delta_scale": action_delta_scale,
               "action_clipped_steps": sum(row["action_clipped"] for row in rows),
               "checkpoint": str(checkpoint_path.resolve()) if checkpoint else None,
               "model": model_name, "observation_mode": observation_mode,
               "history_steps": history_buffer.history_steps if history_buffer is not None else 1,
               "execution_steps": action_plan.execution_steps if action_plan is not None else 1,
               "action_horizon": checkpoint["config"].get("action_horizon", 1) if checkpoint else 1,
               "policy_calls": action_plan.plan_id if action_plan is not None else (len(rows) if model is not None else 0),
               "checkpoint_epoch": checkpoint["epoch"] if checkpoint else None,
               "checkpoint_optimizer_step": checkpoint.get("optimizer_step") if checkpoint else None,
               "seed": seed, "requested_steps": max_steps, "steps_executed": len(rows),
               "environment_max_steps": environment_max_steps, "stop_reason": stop_reason,
               "success": rows[-1]["success"], "initial_success": initial_success,
               "initial_state": initial_state, "initial_image_sha256": initial_image_hash,
               "initial_position": initial_position.tolist(),
               "initial_block_pose": initial_block_pose.tolist(),
               "final_block_pose": [rows[-1]["block_x"], rows[-1]["block_y"], rows[-1]["block_angle"]],
               "final_position": [rows[-1]["after_x"], rows[-1]["after_y"]],
               "final_reward": rows[-1]["reward"], "max_reward": max(r["reward"] for r in rows),
               "initial_coverage": initial_coverage, "final_coverage": final_coverage,
               "coverage_gain": final_coverage - initial_coverage,
               "max_coverage": max([initial_coverage] + [r["coverage"] for r in rows]),
               "video_fps": fps, "video_frames": len(rows) + 1 if save_video else 0,
               "video": "rollout.mp4" if save_video else None, "gif_preview": preview,
               "trajectory": "trajectory.csv",
               "note": "One initial seed is a rollout example, not an overall success-rate estimate."}
    if ensemble_buffer is not None:
        summary.update(temporal_ensemble=True, ensemble_window=ensemble_buffer.window,
                       ensemble_decay=ensemble_buffer.decay,
                       ensemble_weight_order="oldest_to_newest_exp_minus_decay_rank",
                       ensemble_target_semantics="absolute_targets_for_same_execution_step",
                       ensemble_then_clip=True)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if verbose:
        print("Stop reason:", stop_reason)
        print("Steps:", len(rows), "| success:", summary["success"])
        print("Initial/final coverage:", initial_coverage, final_coverage)
        print("Summary:", folder / "summary.json")
        if save_video:
            print("Video:", folder / "rollout.mp4")
        if save_gif:
            print("GIF:", folder / preview)
    return summary
