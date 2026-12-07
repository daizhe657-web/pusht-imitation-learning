"""训练监测：视觉特征、梯度及固定状态时的图片依赖。"""

import torch
from .action_sequence import first_action


def gradient_norm(parameters):
    terms = [parameter.grad.detach().float().square().sum() for parameter in parameters if parameter.grad is not None]
    return float(torch.stack(terms).sum().sqrt().item()) if terms else 0.0


@torch.no_grad()
def encoder_statistics(model, loader, device):
    model.eval()
    samples = zeros = 0
    maximum = 0.0
    for batch in loader:
        features = model.encoder(batch["image"].to(device))
        samples += len(features)
        zeros += int((features.abs().amax(dim=1) == 0).sum().item())
        maximum = max(maximum, float(features.abs().max().item()))
    if not samples:
        raise ValueError("Encoder diagnostics require a nonempty dataset.")
    return {"samples": samples, "zero_feature_samples": zeros,
            "zero_feature_fraction": zeros / samples, "feature_abs_max": maximum}


@torch.no_grad()
def image_dependency(model, images, states, position_scale=512.0):
    """固定同一批 state，仅把图片逆序；不是任务成功或视觉理解的证明。"""
    model.eval()
    original = first_action(model(images, states))
    shuffled = first_action(model(images.flip(0), states))
    differences = (original - shuffled).abs() * position_scale
    return {"samples": len(images), "mean_abs_coordinate_difference": float(differences.mean().item()),
            "max_abs_coordinate_difference": float(differences.max().item())}
