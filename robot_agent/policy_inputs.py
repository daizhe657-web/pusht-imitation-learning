"""训练与仿真共享的策略配置、数据选择和两帧输入构造。"""

from collections import deque
import math

import numpy as np
import torch

from .dataset import PushTDataset
from .history_dataset import PushTHistoryDataset
from .history_model import HistoryResidualBehaviorCloningPolicy
from .history_indices import history_frame_indices
from .model import BehaviorCloningPolicy, ResidualBehaviorCloningPolicy
from .action_sequence import ActionSequenceBehaviorCloningPolicy, ActionSequenceDataset
from .act_model import LightACTPolicy


OBSERVATION_MODES = ("single_frame", "repeat_current", "two_frame", "two_frame_padded5", "five_frame")


def observation_config(mode):
    if mode not in OBSERVATION_MODES:
        raise ValueError(f"Unsupported observation mode: {mode}")
    if mode == "single_frame":
        return {"model": "ResidualBehaviorCloningPolicy", "observation_mode": mode,
                "history_steps": 1}
    result = {"model": "HistoryResidualBehaviorCloningPolicy", "observation_mode": mode,
              "history_steps": 5 if mode in ("two_frame_padded5", "five_frame") else 2,
              "history_order": "oldest_to_current", "history_padding": "repeat_episode_first_frame"}
    if mode in ("two_frame_padded5", "five_frame"):
        result["effective_history_steps"] = 2 if mode == "two_frame_padded5" else 5
        result["slot_fill_rule"] = "repeat_previous_then_current" if mode == "two_frame_padded5" else "consecutive_history"
    return result


def checkpoint_observation_mode(config):
    name = config["model"]
    mode = config.get("observation_mode", "single_frame")
    if name in ("HistoryResidualBehaviorCloningPolicy", "ActionSequenceBehaviorCloningPolicy", "LightACTPolicy"):
        expected = observation_config(mode)
        expected["model"] = name
        if mode == "single_frame" or any(config.get(key) != value for key, value in expected.items()):
            raise ValueError("History checkpoint must specify its mode, slots, order and padding.")
        if name in ("ActionSequenceBehaviorCloningPolicy", "LightACTPolicy"):
            horizon = config.get("action_horizon")
            supervised = config.get("supervised_action_steps")
            if (mode != "two_frame" or isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1
                    or isinstance(supervised, bool) or not isinstance(supervised, int) or not 1 <= supervised <= horizon
                    or config.get("action_representation") != "absolute_targets_from_current_anchor"
                    or config.get("action_label_start") != "current_frame"
                    or config.get("sequence_tail") != "masked"):
                raise ValueError("Invalid or ambiguous action-sequence checkpoint configuration.")
        if name == 'LightACTPolicy' and config.get('inference_latent') != 'zero':
            raise ValueError('ACT inference must use the recorded zero-prior latent.')
    elif name in ("BehaviorCloningPolicy", "ResidualBehaviorCloningPolicy"):
        if mode != "single_frame":
            raise ValueError("Legacy policies require single_frame observations.")
    else:
        raise ValueError(f"Unsupported policy: {name}")
    return mode


def make_policy(config):
    checkpoint_observation_mode(config)
    if config['model'] == 'LightACTPolicy':
        return LightACTPolicy(**{key: config[key] for key in ('history_steps', 'action_horizon', 'hidden_dim', 'latent_dim',
                                                            'nheads', 'encoder_layers', 'decoder_layers', 'posterior_layers', 'dropout')})
    classes = {"BehaviorCloningPolicy": BehaviorCloningPolicy,
               "ResidualBehaviorCloningPolicy": ResidualBehaviorCloningPolicy,
               "HistoryResidualBehaviorCloningPolicy": HistoryResidualBehaviorCloningPolicy,
               "ActionSequenceBehaviorCloningPolicy": ActionSequenceBehaviorCloningPolicy}
    if config["model"] == "ActionSequenceBehaviorCloningPolicy":
        return ActionSequenceBehaviorCloningPolicy(history_steps=config["history_steps"],
                                                   action_horizon=config["action_horizon"])
    if config["model"] == "HistoryResidualBehaviorCloningPolicy":
        return classes[config["model"]](history_steps=config["history_steps"])
    return classes[config["model"]]()


def make_policy_dataset(split, config, manifest_path):
    mode = checkpoint_observation_mode(config)
    kwargs = {"root": config.get("data_root"), "manifest_path": manifest_path}
    if config["model"] in ("ActionSequenceBehaviorCloningPolicy", "LightACTPolicy"):
        return ActionSequenceDataset(split, **kwargs, action_horizon=config["action_horizon"],
                                     supervised_action_steps=config["supervised_action_steps"])
    if mode == "single_frame":
        return PushTDataset(split, **kwargs)
    return PushTHistoryDataset(split, **kwargs, history_steps=config["history_steps"], observation_mode=mode)


def action_sequence_config(supervised_action_steps=8, action_horizon=8):
    result = {**observation_config("two_frame"), "model": "ActionSequenceBehaviorCloningPolicy",
              "action_horizon": action_horizon, "supervised_action_steps": supervised_action_steps,
              "action_representation": "absolute_targets_from_current_anchor",
              "action_label_start": "current_frame", "sequence_tail": "masked"}
    checkpoint_observation_mode(result)
    return result


class HistoryObservationBuffer:
    """只保留已发生的观测，每次新 episode 必须 reset；输入顺序与 Dataset 相同。"""

    def __init__(self, mode="two_frame"):
        if mode not in OBSERVATION_MODES or mode == "single_frame":
            raise ValueError("History buffer requires a supported history mode.")
        self.mode = mode
        self.history_steps = observation_config(mode)["history_steps"]
        self.observations = deque(maxlen=self.history_steps)
        self.current_step = -1

    def reset(self, pixels, position):
        self.observations.clear()
        self.current_step = -1
        self.append(pixels, position)

    def append(self, pixels, position):
        pixels, position = np.asarray(pixels), np.asarray(position)
        if pixels.shape != (96, 96, 3) or pixels.dtype != np.uint8:
            raise ValueError("Expected raw RGB uint8 image [96,96,3].")
        if position.shape != (2,) or not np.isfinite(position).all():
            raise ValueError("Expected a finite two-dimensional pusher position.")
        self.observations.append((pixels.copy(), position.copy()))
        self.current_step += 1

    def observation_steps(self):
        if not self.observations:
            raise ValueError("Reset the history buffer before inference.")
        return history_frame_indices(self.current_step, self.history_steps, self.mode)

    def tensors(self, scale):
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Position scale must be finite and positive.")
        indices = self.observation_steps()
        observations = list(self.observations)
        first_step = self.current_step - len(observations) + 1
        history = [observations[index - first_step] for index in indices]
        images = np.stack([item[0] for item in history])
        states = np.stack([item[1] for item in history])
        image = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float().unsqueeze(0) / 255.0
        state = torch.from_numpy(states).float().unsqueeze(0) / scale
        return image, state
