import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from robot_agent.current_policy import OFFICIAL_CHECKPOINT, LEGACY_CHECKPOINT, select_policy, use_isolated_runtime
from robot_agent.data_io import OUTPUTS
from scripts.batch_diffusion_policy import run_chunk
from tests.test_pretrained_diffusion import FakeOfficialPolicy


class TerminalTestEnvironment:
    def __init__(self):
        self.spec=SimpleNamespace(max_episode_steps=300)
        self.unwrapped=self
        self.action_space=gym.spaces.Box(0.,512.,shape=(2,),dtype=np.float32)
        self.steps=0
    def reset(self,seed):
        self.seed=seed;self.steps=0
        return self.observation(),{'block_pose':[250.,250.,0.]}
    def observation(self):
        return {'pixels':np.zeros((96,96,3),dtype=np.uint8),'agent_pos':np.array([100.+self.steps,200.])}
    def _get_coverage(self):return .96 if self.seed==100 and self.steps>=1 else 0.
    def render(self):return np.zeros((384,384,3),dtype=np.uint8)
    def step(self,action):
        if self.seed==100 and self.steps>=1: raise AssertionError('Stepped a terminated scene.')
        self.steps+=1
        success=self.seed==100
        return self.observation(),float(success),success,False,{'coverage':self._get_coverage(),'is_success':success,'block_pose':[250.,250.,0.]}
    def close(self):pass


class CurrentPolicyTests(unittest.TestCase):
    def setUp(self):
        path=OUTPUTS/'test_tmp';path.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(dir=path)
        self.root=Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(OUTPUTS.resolve()))
        self.addCleanup(self.temporary.cleanup)
    def test_selection_and_explicit_legacy_override(self):
        config=self.root/'policy.json'
        config.write_text(json.dumps({'backend':'pretrained_diffusion','checkpoint':str(OFFICIAL_CHECKPOINT),'device':'cuda','sampler_seed':42}),encoding='utf-8')
        self.assertEqual(select_policy(config_path=config)['backend'],'pretrained_diffusion')
        self.assertEqual(select_policy(LEGACY_CHECKPOINT,config_path=config)['backend'],'local')
        self.assertEqual(select_policy(config_path=self.root/'missing.json')['checkpoint'],LEGACY_CHECKPOINT.resolve())
    def test_unsupported_official_checkpoint_is_not_downloaded(self):
        with self.assertRaises(ValueError):select_policy(self.root/'missing.safetensors')
    def test_generic_batch_entry_routes_to_current_diffusion_backend(self):
        from scripts.batch_evaluate import main
        selected={'backend':'pretrained_diffusion','checkpoint':OFFICIAL_CHECKPOINT,'device':'cuda','sampler_seed':42}
        with patch('scripts.batch_evaluate.select_policy',return_value=selected), \
             patch('scripts.batch_evaluate.use_isolated_runtime'), \
             patch('scripts.batch_diffusion_policy.main',return_value='offline batch') as target, \
             patch('sys.argv',['batch_evaluate','--seeds','100','101','--max-steps','3','--no-video',
                               '--execution-steps','4']):
            self.assertEqual(main(),'offline batch')
        command=target.call_args.args[0]
        self.assertEqual(command[:3],['--seeds','100','101'])
        self.assertIn('--no-video',command)
        self.assertIn('--sampler-seed',command)
        self.assertEqual(command[command.index('--execution-steps') + 1], '4')
    def test_runtime_only_runs_existing_python(self):
        selection={'backend':'pretrained_diffusion'}
        with patch('robot_agent.current_policy.subprocess.run',return_value=SimpleNamespace(returncode=0)) as launch:
            with self.assertRaises(SystemExit):use_isolated_runtime('scripts.rollout_policy',selection,['--seed','100'])
            command=launch.call_args.args[0]
            self.assertIn('diffusion_runtime',command[0]);self.assertEqual(command[1:3],['-m','scripts.rollout_policy'])
        with patch('robot_agent.current_policy.RUNTIME_PYTHON',self.root/'absent.exe'):
            with self.assertRaises(FileNotFoundError):use_isolated_runtime('scripts.rollout_policy',selection,[])
    def test_batched_runner_freezes_terminated_slots(self):
        model=FakeOfficialPolicy()
        unet=nn.Identity()
        model.diffusion=SimpleNamespace(unet=unet)
        original=model.select_action
        def select(batch):
            fresh=not model._queues['action']
            value=original(batch)
            if fresh:
                for _ in range(100):unet(torch.zeros(1))
            return value
        model.select_action=select
        created=[]
        def make(*args,**kwargs):
            environment=TerminalTestEnvironment();created.append(environment);return environment
        with patch('scripts.batch_diffusion_policy.gym.make',side_effect=make):
            results,stats=run_chunk(model,self.root,[100,101],3,42,save_video=False,verbose=False)
        self.assertEqual([r['steps_executed'] for r in results],[1,3])
        self.assertEqual([e.steps for e in created],[1,3])
        self.assertEqual([r['success'] for r in results],[True,False])
        self.assertTrue(stats['terminated_scenes_never_stepped_again'])
        self.assertEqual(stats['batch_denoiser_calls'],100)


if __name__=='__main__':unittest.main()
