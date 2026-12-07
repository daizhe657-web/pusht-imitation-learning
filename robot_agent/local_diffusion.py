"""Cached PushT data and a narrow LeRobot Diffusion Policy built from scratch."""

from bisect import bisect_right
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

from .history_dataset import PushTHistoryDataset
from .pretrained_diffusion import MODEL_DIR, SOURCE_DIR, set_reference_caches


MODEL_NAME = 'LocalNarrowDiffusionPolicy'
DOWN_DIMS = (32, 64, 128)
HORIZON = 16
ACTION_STEPS = 8
DROP_TAIL = 7


class PushTDiffusionDataset(Dataset):
    """LeRobot action indices t-1 through t+14, padded at the same episode's boundaries."""

    def __init__(self, split, manifest_path, root=None):
        self.history = PushTHistoryDataset(split, root=root, manifest_path=manifest_path, history_steps=2,
                                           observation_mode='two_frame')
        self.anchor_ends = np.cumsum([max(row['length'] - DROP_TAIL, 0) for row in self.history.episodes]).tolist()

    def __len__(self):
        return self.anchor_ends[-1] if self.anchor_ends else 0

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect_right(self.anchor_ends, index)
        anchor = index - (self.anchor_ends[episode_index - 1] if episode_index else 0)
        episode_start = self.history.ends[episode_index - 1] if episode_index else 0
        episode = self.history.episodes[episode_index]
        sample = self.history[episode_start + anchor]
        _, _, actions = self.history._arrays[episode['episode_index']]
        indices = np.arange(anchor - 1, anchor + HORIZON - 1)
        padded = (indices < 0) | (indices >= episode['length'])
        clean = actions[indices.clip(0, episode['length'] - 1)]
        return {'observation.image': sample['image'], 'observation.state': sample['state'] * self.history.scale,
                'action': torch.as_tensor(clean, dtype=torch.float32),
                'action_is_pad': torch.from_numpy(padded)}


def train_statistics(dataset):
    """Reuse the official RGB normalization and fit XY ranges on training trajectories only."""
    stats = {'observation.image': {'mean': torch.tensor([.485, .456, .406])[:, None, None],
                                   'std': torch.tensor([.229, .224, .225])[:, None, None]}}
    for key, filename in (('observation.state', 'states.npy'), ('action', 'actions.npy')):
        minimums, maximums = [], []
        for episode in dataset.episodes:
            arr = np.load(dataset.root / episode['folder'] / filename, mmap_mode='r')
            if arr.shape != (episode['length'], 2) or not np.isfinite(arr).all():
                raise ValueError(f'Invalid training coordinates in {episode["folder"]}/{filename}.')
            minimums.append(arr.min(axis=0))
            maximums.append(arr.max(axis=0))
        minimum = np.min(minimums, axis=0)
        maximum = np.max(maximums, axis=0)
        if np.any(maximum <= minimum):
            raise ValueError(f'Degenerate training range for {key}.')
        stats[key] = {'min': torch.tensor(minimum, dtype=torch.float32), 'max': torch.tensor(maximum, dtype=torch.float32)}
    return stats


def make_local_policy(stats=None):
    """Instantiate cached LeRobot code. Modalities use its official Normalize implementation."""
    set_reference_caches()
    if str(SOURCE_DIR) not in sys.path:
        sys.path.insert(0, str(SOURCE_DIR))
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy, DiffusionConfig
    from lerobot.configs.types import FeatureType, PolicyFeature

    source = Path(sys.modules[DiffusionPolicy.__module__].__file__).resolve()
    if not source.is_relative_to(SOURCE_DIR.resolve()):
        raise ValueError(f'Diffusion Policy was not imported from the cached source: {source}')
    config = DiffusionConfig(
        n_obs_steps=2, horizon=HORIZON, n_action_steps=ACTION_STEPS, drop_n_last_frames=DROP_TAIL,
        down_dims=DOWN_DIMS, diffusion_step_embed_dim=64, pretrained_backbone_weights=None,
        input_features={'observation.image': PolicyFeature(FeatureType.VISUAL, (3, 96, 96)),
                        'observation.state': PolicyFeature(FeatureType.STATE, (2,))},
        output_features={'action': PolicyFeature(FeatureType.ACTION, (2,))},
    )
    if config.action_delta_indices != list(range(-1, 15)):
        raise ValueError('Cached LeRobot action indexing differs from this dataset.')
    return DiffusionPolicy(config, dataset_stats=stats)


def initialize_official_vision(policy):
    """Copy only the compatible RGB encoder from the cached PushT checkpoint."""
    from safetensors import safe_open

    encoder = policy.diffusion.rgb_encoder
    expected = encoder.state_dict()
    prefix = 'diffusion.rgb_encoder.'
    with safe_open(str(MODEL_DIR / 'model.safetensors'), framework='pt', device='cpu') as archive:
        keys = {key.removeprefix(prefix) for key in archive.keys() if key.startswith(prefix)}
        if keys != set(expected):
            raise ValueError('The cached RGB encoder has a different state dictionary.')
        weights = {key: archive.get_tensor(prefix + key) for key in expected}
        for key, value in weights.items():
            if value.shape != expected[key].shape or value.dtype != expected[key].dtype:
                raise ValueError(f'Incompatible cached RGB encoder tensor: {key}')
        encoder.load_state_dict(weights, strict=True)
    return len(weights)
