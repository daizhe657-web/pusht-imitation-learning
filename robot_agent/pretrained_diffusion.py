"""Adapter for the official LeRobot PushT reference; no local policy weights are changed."""

from collections import deque
from dataclasses import fields
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .data_io import PROJECT


MODEL_DIR = PROJECT / 'external/pretrained/lerobot_diffusion_pusht_84a7c231'
SOURCE_DIR = PROJECT / 'external/lerobot_3c0a209'


def set_reference_caches():
    paths = {'HF_HOME': 'hf_cache', 'TORCH_HOME': 'torch_cache', 'CUDA_CACHE_PATH': 'cuda_cache'}
    for variable, name in paths.items():
        path = PROJECT / 'external' / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'


def core_configuration(raw, accepted):
    """Remove only documented runtime metadata, reject every unknown model field."""
    data = dict(raw)
    if data.pop('type', None) != 'diffusion':
        raise ValueError('The reference must be a diffusion policy.')
    runtime = {key: data.pop(key) for key in ('device', 'use_amp') if key in data}
    unknown = set(data) - set(accepted)
    if unknown:
        raise ValueError(f'Unrecognized model configuration fields: {sorted(unknown)}')
    return data, runtime


def load_official_policy(model_dir=MODEL_DIR, source_dir=SOURCE_DIR, device='cuda'):
    set_reference_caches()
    source_dir = Path(source_dir).resolve()
    if not (source_dir / 'lerobot/common/policies/diffusion/modeling_diffusion.py').is_file():
        raise FileNotFoundError('Run scripts.prepare_pretrained_diffusion first.')
    sys.path.insert(0, str(source_dir))
    try:
        from lerobot.common.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    except ImportError as error:
        raise RuntimeError('Use external/diffusion_runtime/Scripts/python.exe with requirements-pretrained-diffusion.txt.') from error
    module_source = Path(sys.modules[DiffusionPolicy.__module__].__file__).resolve()
    if not module_source.is_relative_to(source_dir):
        raise ValueError('An unrelated LeRobot installation was imported.')
    raw = json.loads((Path(model_dir) / 'config.json').read_text(encoding='utf-8'))
    data, runtime = core_configuration(raw, [field.name for field in fields(DiffusionConfig)])
    for key in ('input_features', 'output_features'):
        data[key] = {name: PolicyFeature(FeatureType(value['type']), tuple(value['shape'])) for name, value in data[key].items()}
    data['normalization_mapping'] = {key: NormalizationMode(value) for key, value in data['normalization_mapping'].items()}
    for key in ('crop_shape', 'down_dims', 'optimizer_betas'):
        if key in data and data[key] is not None:
            data[key] = tuple(data[key])
    config = DiffusionConfig(**data)
    if (config.n_obs_steps, config.horizon, config.n_action_steps, config.num_train_timesteps,
        config.noise_scheduler_type, config.prediction_type) != (2, 16, 8, 100, 'DDPM', 'epsilon'):
        raise ValueError('Unexpected official reference protocol.')
    if config.pretrained_backbone_weights is not None:
        raise ValueError('The checkpoint must provide its own vision weights.')
    policy = DiffusionPolicy.from_pretrained(Path(model_dir), config=config, map_location='cpu',
                                             strict=True, local_files_only=True)
    # Normalization state is supplied by the checkpoint, not estimated from our
    # training/validation/test data and not borrowed from our MSE policy.
    stats = {}
    for name, value in policy.state_dict().items():
        if name.startswith(('normalize_inputs.', 'normalize_targets.', 'unnormalize_outputs.')):
            if not torch.isfinite(value).all():
                raise ValueError('Checkpoint normalization buffers are missing or nonfinite.')
            stats[name] = value.cpu().tolist()
    policy.requires_grad_(False)
    policy.eval()
    policy.to(device)
    policy.reset()
    return policy, {'strict_checkpoint_load': True, 'normalization_stats': stats,
                    'runtime_metadata_from_config': runtime, 'source_module': str(module_source),
                    'parameters': sum(parameter.numel() for parameter in policy.parameters()),
                    'device': str(device), 'dtype': str(next(policy.parameters()).dtype),
                    'normalization': 'official checkpoint: RGB /255 then mean/std; raw position min/max; action unnormalization internal',
                    'observation_horizon': 2, 'prediction_horizon': 16, 'execution_horizon': 8,
                    'denoising_steps_per_plan': policy.diffusion.num_inference_steps,
                    'generated_action_indices_executed': list(range(1, 9))}


def observation_batch(observation, device):
    image = np.asarray(observation['pixels'])
    state = np.asarray(observation['agent_pos'])
    if image.shape != (96, 96, 3) or image.dtype != np.uint8 or state.shape != (2,) or not np.isfinite(state).all():
        raise ValueError('Expected RGB uint8 [96,96,3] and a finite raw pusher position [2].')
    return {'observation.image': torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.,
            'observation.state': torch.from_numpy(np.array(state, dtype=np.float32, copy=True)).unsqueeze(0).to(device)}


class OfficialDiffusionAdapter:
    """Use official plans, optionally discarding their tail to replan earlier."""

    def __init__(self, policy, execution_steps=None):
        self.policy = policy
        native_steps = policy.config.n_action_steps
        self.execution_steps = native_steps if execution_steps is None else execution_steps
        if (type(self.execution_steps) is not int
                or not 1 <= self.execution_steps <= native_steps):
            raise ValueError(f'Execution steps must be an integer from 1 to {native_steps}.')
        self.device = next(policy.parameters()).device
        self.reset()

    def reset(self):
        self.policy.reset()
        self.history = deque(maxlen=self.policy.config.n_obs_steps)
        self.next_step = 0
        self.plan_id = 0
        self.plan_start = None
        self.plan_targets = None
        self.plans = []
        self.batch_mode = None
        self.first_observation_step = 0

    def _batch_observations(self, observations):
        if not observations:
            raise ValueError('A nonempty fixed batch of observations is required.')
        items = [observation_batch(observation, self.device) for observation in observations]
        return {key: torch.cat([item[key] for item in items], dim=0) for key in items[0]}

    def select_actions(self, observations, step, *, previous_observations=None):
        batch = self._batch_observations(observations)
        if previous_observations is not None:
            if (step != 0 or self.history or self.next_step != 0
                    or self.history.maxlen != 2 or len(previous_observations) != len(observations)):
                raise ValueError('Supply one previous observation per scene only at a fresh two-frame handoff.')
            previous = self._batch_observations(previous_observations)
            with torch.inference_mode():
                normalized = self.policy.normalize_inputs(previous)
                # Fill both slots first so the official policy appends the current
                # frame on its first call instead of padding with that frame.
                self.policy._queues['observation.state'].extend([normalized['observation.state']] * 2)
                self.policy._queues['observation.images'].extend([normalized['observation.image'].unsqueeze(1)] * 2)
            self.history.extend([previous] * 2)
            self.first_observation_step = -1
        return self._select(batch, step, batched=True)

    def select_action(self, observation, step):
        return self._select(observation_batch(observation, self.device), step, batched=False)

    def _select(self, batch, step, batched):
        if step != self.next_step:
            raise ValueError('Observation steps must be consecutive, beginning at zero.')
        if self.batch_mode is not None and self.batch_mode != batched:
            raise ValueError('Reset before changing between single and batched execution.')
        self.batch_mode = batched
        if self.history and self.history[-1]['observation.state'].shape != batch['observation.state'].shape:
            raise ValueError('The batch population must remain fixed until reset.')
        if not self.history:
            self.history.extend([batch] * self.policy.config.n_obs_steps)
        else:
            self.history.append(batch)
        fresh = len(self.policy._queues['action']) == 0
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            action = self.policy.select_action(batch)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        latency = time.perf_counter() - start
        # Independently confirm that the official queue contains the normalized
        # raw current/previous observations, including at cached-action steps.
        normalized = [self.policy.normalize_inputs(item) for item in self.history]
        expected_states = torch.stack([item['observation.state'] for item in normalized], dim=1)
        expected_images = torch.stack([item['observation.image'] for item in normalized], dim=1).unsqueeze(2)
        actual_states = torch.stack(list(self.policy._queues['observation.state']), dim=1)
        actual_images = torch.stack(list(self.policy._queues['observation.images']), dim=1)
        torch.testing.assert_close(actual_states, expected_states, rtol=0, atol=0)
        torch.testing.assert_close(actual_images, expected_images, rtol=0, atol=0)
        if fresh:
            self.plan_id += 1
            self.plan_start = step
            previous_step = max(self.first_observation_step, step - 1)
            self.plan_targets = torch.stack([action, *list(self.policy._queues['action'])], dim=1).detach().cpu().numpy()
            if self.plan_targets.shape != (batch['observation.state'].shape[0], self.policy.config.n_action_steps, 2):
                raise ValueError('The official action chunk has an unexpected shape.')
            self.plans.append({'plan_id': self.plan_id, 'observation_step': step,
                               'input_observation_steps': [previous_step, step],
                               'generated_action_indices': list(range(self.policy.config.n_obs_steps - 1,
                                                                      self.policy.config.n_obs_steps - 1 + self.policy.config.n_action_steps)),
                               'raw_absolute_targets': self.plan_targets.tolist() if batched else self.plan_targets[0].tolist(), 'latency_seconds': latency})
        index = step - self.plan_start
        raw = action.detach().cpu().numpy()
        if raw.shape != (batch['observation.state'].shape[0], 2) or not np.isfinite(raw).all():
            raise ValueError('The official policy produced an invalid action.')
        np.testing.assert_array_equal(raw, self.plan_targets[:, index])
        if index + 1 == self.execution_steps:
            self.policy._queues['action'].clear()
        self.next_step += 1
        return raw if batched else raw[0], {'plan_id': self.plan_id, 'plan_start_observation_step': self.plan_start,
                     'plan_action_index': index, 'generated_action_index': self.policy.config.n_obs_steps-1+index,
                     'input_previous_observation_step': max(self.first_observation_step, self.plan_start-1),
                     'input_current_observation_step': self.plan_start, 'current_observation_step': step,
                     'plan_generated': fresh, 'select_action_latency_seconds': latency,
                     'history_queue_verified': True, 'official_action_queue_verified': True}
