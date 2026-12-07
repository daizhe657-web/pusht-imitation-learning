"""用固定 32 帧对比学习率；检查模型能否记住小样本及视觉分支是否存活。"""

import argparse
import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from robot_agent.data_io import OUTPUTS
from robot_agent.dataset import PushTDataset
from robot_agent.model import ResidualBehaviorCloningPolicy
from robot_agent.training_diagnostics import gradient_norm, image_dependency


DEFAULT_MANIFEST = OUTPUTS / "runs/bc_20261115_181206_344825/data_manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.001, 0.0001])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 2 or args.steps < 2 or any(not math.isfinite(lr) or lr <= 0 for lr in args.lrs):
        parser.error("Require at least 2 samples/steps and positive finite learning rates.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = PushTDataset("train", manifest_path=args.manifest)
    episode = data.episodes[0]
    if args.samples > episode["length"]:
        parser.error("samples must not exceed the first training episode length.")
    indices = np.linspace(0, episode["length"] - 1, args.samples).astype(int)
    samples = [data[int(index)] for index in indices]
    images = torch.stack([sample["image"] for sample in samples]).to(device)
    states = torch.stack([sample["state"] for sample in samples]).to(device)
    targets = torch.stack([sample["action"] for sample in samples]).to(device)
    folder = OUTPUTS / "training_diagnostics" / datetime.now(timezone(timedelta(hours=8))).strftime("micro_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    source_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    (folder / "data_manifest.json").write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")
    report = {"status": "running", "purpose": "fixed-small-sample fitting, not generalization", "device": device,
              "model": "ResidualBehaviorCloningPolicy", "seed": args.seed, "samples": args.samples,
              "episode_index": episode["episode_index"], "frame_indices": indices.tolist(),
              "optimizer_steps": args.steps, "learning_rates": args.lrs, "results": []}
    print("Diagnostic:", folder, "| device:", device, flush=True)
    for lr in args.lrs:
        torch.manual_seed(args.seed)
        model = ResidualBehaviorCloningPolicy().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        rows = []
        initial_loss = best_loss = None
        best_step = 0
        best_state = None
        encoder_grad = head_grad = 0.0
        for step in range(args.steps + 1):
            if step:
                model.train()
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(model(images, states), targets)
                if not torch.isfinite(loss):
                    raise RuntimeError("Micro-fit loss is not finite.")
                loss.backward()
                if step in (1, 2, 5, 10, 20) or step % 50 == 0 or step == args.steps:
                    encoder_grad = gradient_norm(model.encoder.parameters())
                    head_grad = gradient_norm(model.action_head.parameters())
                optimizer.step()
            if step not in (0, 1, 2, 5, 10, 20) and step % 50 != 0 and step != args.steps:
                continue
            model.eval()
            with torch.no_grad():
                loss_value = float(nn.functional.mse_loss(model(images, states), targets).item())
                features = model.encoder(images)
                zero_fraction = float((features.abs().amax(dim=1) == 0).float().mean().item())
            if initial_loss is None:
                initial_loss = loss_value
            if best_loss is None or loss_value < best_loss:
                best_loss, best_step = loss_value, step
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            dependency = image_dependency(model, images, states, data.scale)
            row = {"step": step, "mse": loss_value, "coordinate_rmse": math.sqrt(loss_value) * data.scale,
                   "zero_feature_fraction": zero_fraction, "encoder_grad_norm": encoder_grad,
                   "head_grad_norm": head_grad, "image_dependency": dependency["mean_abs_coordinate_difference"]}
            rows.append(row)
            print(f"lr={lr:g} step={step:03d} | MSE={loss_value:.7f} | zero features={zero_fraction:.1%} | image effect={row['image_dependency']:.4f}", flush=True)
        model.load_state_dict(best_state)
        with torch.no_grad():
            best_zero_fraction = float((model.encoder(images).abs().amax(dim=1) == 0).float().mean().item())
        best_dependency = image_dependency(model, images, states, data.scale)
        relative = best_loss / initial_loss
        passed = relative <= 0.1 and best_zero_fraction < 1.0 and best_dependency["mean_abs_coordinate_difference"] > 0.1
        item = {"lr": lr, "initial_mse": initial_loss, "best_mse": best_loss, "best_step": best_step,
                "loss_ratio": relative, "best_zero_feature_fraction": best_zero_fraction,
                "best_image_dependency": best_dependency, "passed": passed,
                "criterion": "loss <= 10% of initial; not all-zero visual features; shuffled-image effect > 0.1 coordinate unit"}
        report["results"].append(item)
        tag = f"lr_{lr:g}"
        with (folder / f"{tag}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        torch.save({"model_state_dict": best_state, "epoch": best_step, "val_mse": None,
                    "config": {"model": "ResidualBehaviorCloningPolicy", "position_scale": data.scale,
                               "purpose": "micro-fit diagnostic only", "lr": lr}}, folder / f"{tag}.pt")
        print("Micro-fit result:", item, flush=True)
    report["status"] = "complete"
    report["note"] = "First-step encoder gradients are expected to be zero with a zero-initialized final layer. Micro-fit success does not imply rollout success."
    (folder / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", folder)


if __name__ == "__main__":
    main()
