"""ACT-style temporal ensemble of absolute targets for the SAME execution time."""

from collections import deque
import math

import numpy as np

from .action_sequence import positive_integer


class TemporalActionEnsemble:
    """Oldest-to-newest weights exp(-decay * rank), matching ACT Algorithm 2.

    Each input plan starts at its observation step. At step t, use only plan[t-s]
    from a plan made at s. These are absolute coordinates, without re-anchoring.
    Zero-valued coordinates are valid predictions, not missing entries.
    """

    def __init__(self, window=8, decay=0.01):
        positive_integer(window, "window")
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not math.isfinite(decay) or decay < 0:
            raise ValueError("Ensemble decay must be finite and nonnegative.")
        self.window = window
        self.decay = float(decay)
        self.reset()

    def reset(self):
        self.plans = deque(maxlen=self.window)
        self.last_step = -1

    def update(self, targets, observation_step):
        if isinstance(observation_step, bool) or not isinstance(observation_step, int) or observation_step != self.last_step + 1:
            raise ValueError("Ensemble plans must start at consecutive observation steps, beginning at zero.")
        targets = np.asarray(targets, dtype=np.float64)
        if targets.ndim != 2 or targets.shape[1] != 2 or len(targets) < self.window or not np.isfinite(targets).all():
            raise ValueError("Expected a finite absolute-target plan [H,2], H >= window.")
        self.plans.append((observation_step, targets[:self.window].copy()))
        self.last_step = observation_step
        sources = [start for start, _ in self.plans]
        indices = [observation_step - start for start in sources]
        candidates = np.stack([plan[index] for (_, plan), index in zip(self.plans, indices)])
        weights = np.exp(-self.decay * np.arange(len(candidates), dtype=np.float64))
        weights /= weights.sum()
        action = np.sum(candidates * weights[:, None], axis=0)
        return action, {
            "ensemble_count": len(candidates),
            "ensemble_source_observation_steps": sources,
            "ensemble_action_indices": indices,
            "ensemble_weights": weights.tolist(),
            "ensemble_targets": candidates.tolist(),
        }
