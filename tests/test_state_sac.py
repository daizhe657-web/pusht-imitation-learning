import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from robot_agent.state_sac import ACTION_DIM, STATE_DIM, Actor, ReplayBuffer, SoftActorCritic, encode_state, world_action


class StateSacTests(unittest.TestCase):
    def test_angle_wrap_and_absolute_action_range(self):
        position = np.array([0., 512., 256., 256., 0.])
        info = {'vel_agent': np.zeros(2)}
        block = SimpleNamespace(velocity=(0., 0.), angular_velocity=0.)
        state = encode_state(position, info, block)
        self.assertEqual(state.shape, (STATE_DIM,))
        position[4] += 2 * math.pi
        np.testing.assert_allclose(encode_state(position, info, block), state, atol=1e-7)
        np.testing.assert_array_equal(world_action(np.array([-1., 1.])), [0., 512.])

    def test_squashed_actor_log_density_matches_jacobian(self):
        torch.manual_seed(7)
        actor = Actor(width=8)
        obs = torch.zeros(4, STATE_DIM)
        action, actual = actor(obs)
        mu, log_std = actor.network(obs).chunk(2, dim=-1)
        distribution = torch.distributions.Normal(mu, log_std.clamp(-5, 2).exp())
        reference = (distribution.log_prob(torch.atanh(action)) - torch.log1p(-action.square())).sum(dim=1, keepdim=True)
        torch.testing.assert_close(actual, reference)
        self.assertEqual(actual.shape, (4, 1))

    def test_replay_and_sac_update_move_learned_and_target_weights(self):
        torch.manual_seed(8)
        memory = ReplayBuffer(32, seed=8)
        state = np.ones(STATE_DIM, dtype=np.float32)
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        for i in range(32):
            memory.add(state * (i / 32), action, i / 32, state, i % 2 == 0)
        batch = memory.sample(32, 'cpu')
        self.assertEqual(batch[-1].shape, (32, 1))
        self.assertTrue(torch.all((batch[-1] == 0) | (batch[-1] == 1)))
        sac = SoftActorCritic(width=16, lr=3e-4, gamma=.99, tau=.005, device='cpu')
        old_actor = next(sac.actor.parameters()).detach().clone()
        old_target = next(sac.target_critic.parameters()).detach().clone()
        losses = sac.update(batch)
        self.assertTrue(all(torch.isfinite(loss) for loss in losses))
        self.assertFalse(torch.equal(old_actor, next(sac.actor.parameters())))
        self.assertFalse(torch.equal(old_target, next(sac.target_critic.parameters())))
        self.assertTrue(all(not parameter.requires_grad for parameter in sac.target_critic.parameters()))


if __name__ == '__main__':
    unittest.main()
