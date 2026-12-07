"""步骤 7：python -m scripts.check_model，检查模型前向计算，不更新参数。"""

import argparse
import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from robot_agent.data_io import OUTPUTS
from robot_agent.dataset import PushTDataset
from robot_agent.model import BehaviorCloningPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu instead.")

    torch.manual_seed(42)
    dataset = PushTDataset("train")
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(42))
    batch = next(iter(loader))
    image = batch["image"].to(device)
    state = batch["state"].to(device)
    target = batch["action"].to(device)
    model = BehaviorCloningPolicy().to(device).eval()

    # 仅检查前向计算：无梯度、无优化器、无参数更新。
    with torch.no_grad():
        features = model.encoder(image)
        combined = torch.cat([features, state], dim=1)
        prediction = model(image, state)
        loss = nn.MSELoss()(prediction, target)
        single_prediction = model(image[:1], state[:1])
    assert prediction.shape == target.shape == (4, 2)
    assert single_prediction.shape == (1, 2)
    assert torch.isfinite(prediction).all() and torch.isfinite(loss)
    parameter_count = sum(p.numel() for p in model.parameters())

    for name, value in [("image", image), ("state", state), ("image_features", features),
                        ("combined_features", combined), ("prediction", prediction),
                        ("target", target)]:
        print(f"{name}: {list(value.shape)}")
    print("Device:", device)
    print("Parameters:", parameter_count)
    print("First prediction (normalized):", prediction[0].cpu().tolist())
    print("First target (normalized):", target[0].cpu().tolist())
    print("Untrained batch MSE:", loss.item())
    print("Forward check passed for batch sizes 4 and 1. No parameters were updated.")
    result = {"device": device, "parameters": parameter_count,
              "prediction_shape": list(prediction.shape), "untrained_batch_mse": loss.item(),
              "first_prediction": prediction[0].cpu().tolist(),
              "first_target": target[0].cpu().tolist(), "parameters_updated": False}
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "model_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
