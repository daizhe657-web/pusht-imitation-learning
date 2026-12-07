"""用真实的两帧训练样本检查网络前向计算与当前帧残差基准，不训练。"""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from robot_agent.data_io import OUTPUTS, ROOT
from robot_agent.history_dataset import PushTHistoryDataset
from robot_agent.history_model import HistoryResidualBehaviorCloningPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "splits/nested_20_100_seed42/large_manifest.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu.")
    torch.manual_seed(42)
    dataset = PushTHistoryDataset("train", manifest_path=args.manifest, history_steps=2)
    if len(dataset) < 4:
        parser.error("At least four training samples are needed for this check.")
    batch = next(iter(DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0,
                                generator=torch.Generator().manual_seed(42))))
    image, state, target = (batch[name].to(device) for name in ("image", "state", "action"))
    model = HistoryResidualBehaviorCloningPolicy(history_steps=2).to(device).eval()
    original = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    with torch.no_grad():
        packed_image = image.flatten(start_dim=1, end_dim=2)
        features = model.encoder(image)
        combined = torch.cat([features, state.flatten(start_dim=1)], dim=1)
        prediction = model(image, state)
        single_prediction = model(image[:1], state[:1])
        loss = torch.nn.functional.mse_loss(prediction, target)
    if prediction.shape != target.shape or tuple(prediction.shape) != (4, 2):
        raise RuntimeError("Prediction and CURRENT action labels must both be [4,2].")
    if tuple(single_prediction.shape) != (1, 2):
        raise RuntimeError("Single-sample prediction failed.")
    if not torch.isfinite(prediction).all() or not torch.isfinite(loss):
        raise RuntimeError("Forward check produced nonfinite values.")
    if not torch.equal(prediction, state[:, -1, :]):
        raise RuntimeError("A zero residual head must return the CURRENT position.")
    if not all(torch.equal(value.detach().cpu(), original[name]) for name, value in model.state_dict().items()):
        raise RuntimeError("The forward-only check unexpectedly changed model parameters.")
    shapes = {}
    for name, value in (("image", image), ("packed_image", packed_image), ("state", state),
                        ("image_features", features), ("combined_features", combined),
                        ("prediction", prediction), ("target", target)):
        shapes[name] = list(value.shape)
        print(f"{name}: {shapes[name]}")
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print("Device:", device)
    print("Parameters:", parameters)
    print("First sample history frames:", batch["history_frame_indices"][0].tolist())
    print("Current position (normalized):", state[0, -1].cpu().tolist())
    print("Initial prediction (normalized):", prediction[0].cpu().tolist())
    print("Initial batch MSE:", loss.item())
    print("Initial policy holds the CURRENT position; this is not evidence of learned behavior.")
    print("History model forward check passed for batch sizes 4 and 1. No parameters were updated.")
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    output = OUTPUTS / "history_model_checks" / f"check_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    report = {"model": type(model).__name__, "history_steps": model.history_steps,
              "manifest": str(args.manifest.resolve()), "device": device,
              "parameters": parameters, "shapes": shapes, "initial_batch_mse": loss.item(),
              "residual_reference": "state[:, -1, :] (current frame)",
              "current_position": state[0, -1].cpu().tolist(),
              "initial_prediction": prediction[0].cpu().tolist(),
              "parameters_updated": False, "training_performed": False,
              "note": "Randomly initialized forward-only check; not a trained candidate or a task success test."}
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Output:", output)


if __name__ == "__main__":
    main()
