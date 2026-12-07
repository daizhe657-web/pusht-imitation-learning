"""检查诊断量的含义，防止把正常的 ReLU 稀疏或第一步零梯度误判为失效。"""

import unittest

import torch
from torch import nn

from robot_agent.training_diagnostics import encoder_statistics, gradient_norm, image_dependency


class TrainingDiagnosticsTests(unittest.TestCase):
    def test_zero_feature_counts_samples_not_individual_zero_neurons(self):
        model = nn.Module()
        model.encoder = nn.ReLU()
        result = encoder_statistics(model, [{"image": torch.tensor([[-1.0, -2.0], [2.0, -1.0]])}], "cpu")
        self.assertEqual(result["zero_feature_samples"], 1)
        self.assertEqual(result["zero_feature_fraction"], 0.5)

    def test_first_zero_head_gradient_can_recover_on_second_step(self):
        model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))
        with torch.no_grad():
            model[0].weight.fill_(1); model[0].bias.zero_()
            model[1].weight.zero_(); model[1].bias.zero_()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        x = torch.ones(2, 2)
        loss = (model(x) - 1).square().mean(); loss.backward()
        self.assertEqual(gradient_norm(model[0].parameters()), 0)
        optimizer.step(); optimizer.zero_grad()
        (model(x) - 1).square().mean().backward()
        self.assertGreater(gradient_norm(model[0].parameters()), 0)

    def test_image_dependency_keeps_states_fixed(self):
        class UsesImage(nn.Module):
            def forward(self, image, state):
                return state + image[:, :1]
        images = torch.tensor([[0.0], [1.0]])
        states = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
        result = image_dependency(UsesImage(), images, states, position_scale=1)
        self.assertEqual(result["mean_abs_coordinate_difference"], 1)

    def test_position_only_policy_has_no_image_dependency(self):
        class UsesState(nn.Module):
            def forward(self, image, state):
                return state + 0.1
        result = image_dependency(UsesState(), torch.tensor([[0.0], [1.0]]), torch.ones(2, 2))
        self.assertEqual(result["max_abs_coordinate_difference"], 0)


if __name__ == "__main__":
    unittest.main()
