"""Soft Actor-Critic for continuous PushT actions in normalized coordinates."""

from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


STATE_DIM = 11
ACTION_DIM = 2


def encode_state(observation, info, block):
    """Use the simulator pose and velocities, with a continuous angle encoding."""
    angle = observation[4]
    state = np.array([
        *(observation[:4] / 256 - 1), math.sin(angle), math.cos(angle),
        *(info['vel_agent'] / 512), *(np.asarray(block.velocity) / 512),
        block.angular_velocity / (2 * math.pi),
    ], dtype=np.float32)
    if not np.isfinite(state).all():
        raise ValueError('The simulator returned a nonfinite state.')
    return state


def world_action(action):
    """Map [-1, 1] to PushT's absolute target coordinates [0, 512]."""
    return np.clip((action + 1) * 256, 0, 512).astype(np.float32)


class ReplayBuffer:
    def __init__(self, capacity, seed):
        self.state = np.empty((capacity, STATE_DIM), dtype=np.float32)
        self.action = np.empty((capacity, ACTION_DIM), dtype=np.float32)
        self.reward = np.empty((capacity, 1), dtype=np.float32)
        self.next_state = np.empty_like(self.state)
        self.terminated = np.empty_like(self.reward)
        self.index = self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, state, action, reward, next_state, terminated):
        i = self.index
        self.state[i], self.action[i], self.reward[i] = state, action, reward
        self.next_state[i], self.terminated[i] = next_state, terminated
        self.index = (i + 1) % len(self.state)
        self.size = min(self.size + 1, len(self.state))

    def sample(self, batch_size, device):
        indices = self.rng.integers(self.size, size=batch_size)
        return tuple(torch.as_tensor(array[indices], device=device) for array in (
            self.state, self.action, self.reward, self.next_state, self.terminated,
        ))


class Actor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(STATE_DIM, width), nn.ReLU(),
                                     nn.Linear(width, width), nn.ReLU(),
                                     nn.Linear(width, 2 * ACTION_DIM))

    def forward(self, state, *, deterministic=False):
        mean, log_std = self.network(state).chunk(2, dim=-1)
        if deterministic:
            return mean.tanh()
        log_std = log_std.clamp(-5, 2)
        noise = torch.randn_like(mean)
        value = mean + noise * log_std.exp()
        normal_logp = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        tanh_log_jacobian = 2 * (math.log(2) - value - F.softplus(-2 * value))
        return value.tanh(), (normal_logp - tanh_log_jacobian).sum(dim=-1, keepdim=True)


class TwinCritic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.networks = nn.ModuleList([
            nn.Sequential(nn.Linear(STATE_DIM + ACTION_DIM, width), nn.ReLU(),
                          nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
            for _ in range(2)
        ])

    def forward(self, state, action):
        features = torch.cat((state, action), dim=-1)
        return self.networks[0](features), self.networks[1](features)


class SoftActorCritic:
    def __init__(self, width, lr, gamma, tau, device):
        self.device = torch.device(device)
        self.actor = Actor(width).to(self.device)
        self.critic = TwinCritic(width).to(self.device)
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(0.2), device=self.device))
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
        self.gamma, self.tau = gamma, tau
        self.target_entropy = -ACTION_DIM

    def update(self, batch):
        state, action, reward, next_state, terminated = batch
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            next_action, next_logp = self.actor(next_state)
            next_q1, next_q2 = self.target_critic(next_state, next_action)
            # Time-limit truncations still bootstrap from the final observation.
            target = reward + self.gamma * (1 - terminated) * (torch.minimum(next_q1, next_q2) - alpha * next_logp)
        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        sampled, logp = self.actor(state)
        q1, q2 = self.critic(state, sampled)
        actor_loss = (alpha * logp - torch.minimum(q1, q2)).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            for target_weight, weight in zip(self.target_critic.parameters(), self.critic.parameters(), strict=True):
                target_weight.lerp_(weight, self.tau)
        return critic_loss.detach(), actor_loss.detach()

    @torch.inference_mode()
    def action(self, state):
        action, _ = self.actor(torch.as_tensor(state, device=self.device).unsqueeze(0))
        return action[0].cpu().numpy()
