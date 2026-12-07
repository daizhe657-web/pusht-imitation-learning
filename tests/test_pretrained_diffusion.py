from collections import deque
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from robot_agent.pretrained_diffusion import OfficialDiffusionAdapter, core_configuration, observation_batch


class FakeOfficialPolicy(nn.Module):
    """Known eight-target output with explicitly normalized two-frame queues."""
    def __init__(self, incorrect_history=False):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(0.), requires_grad=False)
        self.config = SimpleNamespace(n_obs_steps=2,n_action_steps=8)
        self.incorrect_history = incorrect_history
        self.reset()

    def reset(self):
        self._queues = {key:deque(maxlen=length) for key,length in [('action',8),('observation.state',2),('observation.images',2)]}

    def normalize_inputs(self,batch):
        return {'observation.state':batch['observation.state']/256-1,
                'observation.image':(batch['observation.image']-.5)/.25}

    def select_action(self,batch):
        normalized = self.normalize_inputs(batch)
        for key,value in [('observation.state',normalized['observation.state']),('observation.images',normalized['observation.image'].unsqueeze(1))]:
            value = value + (1 if self.incorrect_history else 0)
            if not self._queues[key]:
                self._queues[key].extend([value]*2)
            else:
                self._queues[key].append(value)
        if not self._queues['action']:
            self._queues['action'].extend([torch.tensor([[10.+i,20.+i]]).repeat(batch['observation.state'].shape[0],1) for i in range(8)])
        return self._queues['action'].popleft()


class PretrainedDiffusionTests(unittest.TestCase):
    @staticmethod
    def observation(step=0):
        image=np.zeros((96,96,3),dtype=np.uint8)
        image[:,:,0]=255
        return {'pixels':image,'agent_pos':np.array([356.+step,383.])}

    def test_raw_coordinate_and_rgb_input_conventions(self):
        batch=observation_batch(self.observation(),'cpu')
        self.assertEqual(tuple(batch['observation.image'].shape),(1,3,96,96))
        self.assertTrue(torch.equal(batch['observation.image'][0,:,0,0],torch.tensor([1.,0.,0.])))
        self.assertTrue(torch.equal(batch['observation.state'],torch.tensor([[356.,383.]])))
        for observation in [dict(self.observation(),pixels=np.zeros((96,96,3),dtype=np.float32)),
                            dict(self.observation(),agent_pos=np.array([float('nan'),0]))]:
            with self.assertRaises(ValueError):
                observation_batch(observation,'cpu')

    def test_config_runtime_bridge_rejects_unknown_model_fields(self):
        data,runtime=core_configuration({'type':'diffusion','device':'cuda','use_amp':False,'horizon':16},{'horizon'})
        self.assertEqual(data,{'horizon':16})
        self.assertEqual(runtime,{'device':'cuda','use_amp':False})
        with self.assertRaises(ValueError):
            core_configuration({'type':'diffusion','unknown_architecture':3},{'horizon'})
        with self.assertRaises(ValueError):
            core_configuration({'type':'act','horizon':16},{'horizon'})

    def test_absolute_action_cache_timing_and_reset(self):
        adapter=OfficialDiffusionAdapter(FakeOfficialPolicy())
        for step in range(10):
            action,trace=adapter.select_action(self.observation(step),step)
            np.testing.assert_array_equal(action,[10.+step%8,20.+step%8])
            self.assertEqual(trace['plan_generated'],step%8==0)
            self.assertEqual(trace['plan_start_observation_step'],step-step%8)
            self.assertEqual(trace['generated_action_index'],1+step%8)
        self.assertEqual(len(adapter.plans),2)
        adapter.reset()
        action,trace=adapter.select_action(self.observation(),0)
        self.assertEqual(trace['plan_id'],1)
        self.assertEqual(trace['input_previous_observation_step'],0)
        with self.assertRaises(ValueError):
            adapter.select_action(self.observation(),3)

    def test_history_audit_detects_wrong_official_queue(self):
        adapter=OfficialDiffusionAdapter(FakeOfficialPolicy(incorrect_history=True))
        with self.assertRaises(AssertionError):
            adapter.select_action(self.observation(),0)

    def test_earlier_replanning_discards_only_unexecuted_actions(self):
        adapter = OfficialDiffusionAdapter(FakeOfficialPolicy(), execution_steps=4)
        for step in range(9):
            action, trace = adapter.select_action(self.observation(step), step)
            np.testing.assert_array_equal(action, [10. + step % 4, 20. + step % 4])
            self.assertEqual(trace['plan_generated'], step % 4 == 0)
            self.assertEqual(trace['generated_action_index'], 1 + step % 4)
        self.assertEqual([plan['input_observation_steps'] for plan in adapter.plans],
                         [[0, 0], [3, 4], [7, 8]])
        self.assertEqual(len(adapter.plans[0]['raw_absolute_targets']), 8)
        self.assertEqual(adapter.policy.config.n_action_steps, 8)
        for invalid in (False, 0, 8.0, 9):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                OfficialDiffusionAdapter(FakeOfficialPolicy(), execution_steps=invalid)

    def test_batched_observations_keep_population_and_absolute_actions(self):
        adapter=OfficialDiffusionAdapter(FakeOfficialPolicy())
        for step in range(9):
            action,trace=adapter.select_actions([self.observation(step),self.observation(step+10)],step)
            self.assertEqual(action.shape,(2,2))
            np.testing.assert_array_equal(action,np.array([[10.+step%8,20.+step%8]]*2))
            self.assertEqual(trace['plan_generated'],step%8==0)
        self.assertEqual(np.array(adapter.plans[0]['raw_absolute_targets']).shape,(2,8,2))
        with self.assertRaises(ValueError):
            adapter.select_actions([self.observation()],9)

    def test_handoff_primes_real_previous_frame_without_generating_an_extra_plan(self):
        adapter = OfficialDiffusionAdapter(FakeOfficialPolicy())
        previous = [self.observation(2), self.observation(12)]
        current = [self.observation(3), self.observation(13)]
        actions, trace = adapter.select_actions(current, 0, previous_observations=previous)
        self.assertEqual(trace['input_previous_observation_step'], -1)
        self.assertEqual(adapter.plan_id, 1)
        self.assertEqual(adapter.plans[0]['input_observation_steps'], [-1, 0])
        np.testing.assert_array_equal(actions, [[10., 20.], [10., 20.]])
        states = list(adapter.policy._queues['observation.state'])
        torch.testing.assert_close(states[0][:, 0], torch.tensor([358., 368.]) / 256 - 1)
        torch.testing.assert_close(states[1][:, 0], torch.tensor([359., 369.]) / 256 - 1)
        with self.assertRaises(ValueError):
            adapter.select_actions(current, 1, previous_observations=previous)
        adapter.reset()
        _, trace = adapter.select_actions(current, 0)
        self.assertEqual(trace['input_previous_observation_step'], 0)


if __name__=='__main__':
    unittest.main()
