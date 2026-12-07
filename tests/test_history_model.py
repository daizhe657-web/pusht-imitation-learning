import io
import unittest

import torch

from robot_agent.history_model import HistoryResidualBehaviorCloningPolicy
from robot_agent.model import ResidualBehaviorCloningPolicy


class HistoryModelTests(unittest.TestCase):
    def test_zero_head_uses_current_position_not_previous_position(self):
        model = HistoryResidualBehaviorCloningPolicy()
        image = torch.zeros(2, 2, 3, 96, 96)
        state = torch.tensor([[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]])
        with torch.no_grad():
            prediction = model(image, state)
        self.assertEqual(tuple(prediction.shape), (2, 2))
        self.assertTrue(torch.equal(prediction, state[:, -1]))

    def test_two_rgb_frames_keep_time_and_color_order_at_first_convolution(self):
        model = HistoryResidualBehaviorCloningPolicy()
        image = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3, 1, 1).expand(1, 2, 3, 96, 96)
        captured = []
        handle = model.encoder[0].register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].clone()))
        try:
            with torch.no_grad():
                model(image, torch.zeros(1, 2, 2))
        finally:
            handle.remove()
        self.assertEqual(tuple(captured[0].shape), (1, 6, 96, 96))
        self.assertEqual(captured[0][0, :, 0, 0].tolist(), [0, 1, 2, 3, 4, 5])

    def test_previous_observation_can_affect_output_with_configured_nonzero_weights(self):
        model = HistoryResidualBehaviorCloningPolicy()
        # 人工设置正权重验证信息通路；不进行训练，也不要求零初始化立即依赖图片。
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.fill_(0.001 if name.endswith("weight") else 0)
            current = torch.zeros(1, 2, 3, 96, 96)
            previous_image_changed = current.clone()
            previous_image_changed[:, 0] = 1
            state = torch.full((1, 2, 2), 0.5)
            baseline = model(current, state)
            self.assertTrue(torch.all(model(previous_image_changed, state) > baseline))
            previous_position_changed = state.clone()
            previous_position_changed[:, 0] += 0.1
            self.assertTrue(torch.all(model(current, previous_position_changed) > baseline))

    def test_one_frame_matches_old_policy_after_loading_same_nonzero_weights(self):
        old = ResidualBehaviorCloningPolicy()
        with torch.no_grad():
            old.action_head[-1].weight.fill_(0.001)
            old.action_head[-1].bias.fill_(0.01)
        history = HistoryResidualBehaviorCloningPolicy(history_steps=1)
        history.load_state_dict(old.state_dict(), strict=True)
        image, state = torch.rand(1, 3, 96, 96), torch.rand(1, 2)
        with torch.no_grad():
            torch.testing.assert_close(history(image[:, None], state[:, None]), old(image, state))

    def test_state_dict_reload_preserves_predictions(self):
        model = HistoryResidualBehaviorCloningPolicy()
        with torch.no_grad():
            model.action_head[-1].bias.copy_(torch.tensor([0.02, -0.03]))
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = HistoryResidualBehaviorCloningPolicy()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        image, state = torch.rand(1, 2, 3, 96, 96), torch.rand(1, 2, 2)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(image, state), restored(image, state)))

    def test_rejects_wrong_axes_history_length_and_batch_size(self):
        model = HistoryResidualBehaviorCloningPolicy()
        for image, state in ((torch.zeros(1, 6, 96, 96), torch.zeros(1, 2, 2)),
                             (torch.zeros(1, 2, 3, 96, 96), torch.zeros(1, 2)),
                             (torch.zeros(1, 2, 3, 96, 96), torch.zeros(2, 2, 2))):
            with self.assertRaises(ValueError):
                model(image, state)
        for length in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                HistoryResidualBehaviorCloningPolicy(history_steps=length)


if __name__ == "__main__":
    unittest.main()
