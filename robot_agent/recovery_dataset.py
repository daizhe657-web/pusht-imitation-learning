"""Load recorded PushT takeovers as action-supervision windows."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .local_diffusion import DROP_TAIL, HORIZON


class RecoveryDataset(Dataset):
    def __init__(self, source, *, include_verified_prefixes=False):
        source = Path(source)
        self.episodes = []
        self.anchors = []
        with (source / 'paired_results.csv').open(newline='', encoding='utf-8') as stream:
            eligible = [row for row in csv.DictReader(stream) if row['teacher_success'] == 'True'
                        or (include_verified_prefixes and row['teacher_success'] == 'False'
                            and row.get('verified_prefix') == 'True')]
        for row in eligible:
            seed, sampler, fork = map(int, (row['seed'], row['sampler_seed'], row['fork_step']))
            directory = source / f'sampler_{sampler}' / f'seed_{seed}'
            trajectory_path = directory / 'trajectory.csv'
            observations_path = directory / 'observations.npz'
            with trajectory_path.open(newline='', encoding='utf-8') as stream:
                steps = list(csv.DictReader(stream))
            actions = np.array([[item['target_x'], item['target_y']] for item in steps], dtype=np.float32)
            coverage = np.array([float(item['coverage']) for item in steps], dtype=np.float64)
            fork_coverage = float(row['fork_coverage'])
            size = len(steps)
            with np.load(observations_path, allow_pickle=False) as archive:
                pixels = archive['pixels']
                positions = archive['pusher_xy']
                observation_steps = archive['observation_steps']
            if (size != int(row['teacher_steps']) or size <= DROP_TAIL
                    or pixels.shape != (size + 2, 96, 96, 3) or pixels.dtype != np.uint8
                    or positions.shape != (size + 2, 2) or not np.isfinite(positions).all()
                    or actions.shape != (size, 2) or not np.isfinite(actions).all()
                    or np.any((actions < 0) | (actions > 512))
                    or not np.array_equal(observation_steps, np.arange(fork - 1, fork + size + 1))
                    or [int(item['step']) for item in steps] != list(range(fork + 1, fork + size + 1))
                    or not np.array_equal(positions[1:-1],
                                          [[float(item['before_x']), float(item['before_y'])] for item in steps])
                    or not 0 <= fork_coverage <= 0.95
                    or not np.isfinite(coverage).all() or np.any((coverage < 0) | (coverage > 1))
                    or np.any(coverage[:-1] > 0.95)
                    or (coverage[-1] > 0.95) != (row['teacher_success'] == 'True')):
                raise ValueError(f'Unaligned or inconsistent recovery episode: {directory}')
            episode_index = len(self.episodes)
            self.episodes.append({
                'seed': seed, 'sampler_seed': sampler, 'fork': fork, 'pixels': pixels,
                'positions': positions, 'actions': actions, 'coverage_before_action': np.r_[fork_coverage, coverage[:-1]],
                'source_paths': (trajectory_path, observations_path),
            })
            self.anchors.extend((episode_index, t) for t in range(size - DROP_TAIL))
        if not self.anchors:
            raise ValueError('No usable recovery clips.')

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, index):
        episode_index, t = self.anchors[index]
        episode = self.episodes[episode_index]
        actions = episode['actions']
        indices = np.arange(t - 1, t + HORIZON - 1)
        return {
            'observation.image': torch.from_numpy(episode['pixels'][t:t + 2]).permute(0, 3, 1, 2).float() / 255,
            'observation.state': torch.as_tensor(episode['positions'][t:t + 2], dtype=torch.float32),
            'action': torch.from_numpy(actions[indices.clip(0, len(actions) - 1)]),
            'action_is_pad': torch.from_numpy((indices < 0) | (indices >= len(actions))),
        }
