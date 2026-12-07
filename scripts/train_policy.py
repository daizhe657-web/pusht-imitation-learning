"""步骤 8：训练小型行为克隆策略；使用已有 PyTorch 环境运行。

python -m scripts.train_policy --epochs 20 --batch-size 16
"""

import argparse
import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from robot_agent.data_io import OUTPUTS
from robot_agent.dataset import PushTDataset
from robot_agent.model import ResidualBehaviorCloningPolicy
from robot_agent.training_diagnostics import encoder_statistics, gradient_norm, image_dependency
from robot_agent.action_sequence import first_action, masked_action_mse


def evaluate_losses(model, loader, device):
    """在固定参数下计算完整数据集的平均 MSE；验证时不计算梯度。"""
    model.eval()
    squared_error = 0.0
    coordinates = 0
    sequence_error = 0.0
    sequence_samples = 0
    with torch.no_grad():
        for batch in loader:
            prediction = model(batch["image"].to(device), batch["state"].to(device))
            target = batch["action"].to(device)
            squared_error += nn.functional.mse_loss(first_action(prediction), target, reduction="sum").item()
            coordinates += target.numel()
            if prediction.ndim == 3:
                sequence_error += masked_action_mse(prediction, batch["action_sequence"].to(device),
                                                     batch["action_mask"].to(device)).item() * len(target)
                sequence_samples += len(target)
    loss = squared_error / coordinates
    if not math.isfinite(loss):
        raise RuntimeError("Evaluation produced a non-finite loss.")
    if sequence_samples and not math.isfinite(sequence_error / sequence_samples):
        raise RuntimeError("Sequence evaluation produced a non-finite loss.")
    return {"first_action_mse": loss, "sequence_mse": sequence_error / sequence_samples if sequence_samples else None}


def evaluate(model, loader, device):
    return evaluate_losses(model, loader, device)["first_action_mse"]


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    diagnostics = {}
    valid_coordinates = 0
    sequence_training = False
    for batch_index, batch in enumerate(loader):
        image = batch["image"].to(device)
        state = batch["state"].to(device)
        target = batch["action"].to(device)

        # 每一批数据都执行这五步，这才会让模型参数发生改变。
        optimizer.zero_grad()                 # 1. 清空上一批的梯度
        prediction = model(image, state)      # 2. 前向计算
        if prediction.ndim == 3:
            sequence_training = True
            loss = masked_action_mse(prediction, batch["action_sequence"].to(device), batch["action_mask"].to(device))
            valid_coordinates += int(batch["action_mask"].sum().item()) * 2
        else:
            loss = nn.functional.mse_loss(prediction, target)  # 3. 计算损失
        if not torch.isfinite(loss):
            raise RuntimeError("Training produced a non-finite loss.")
        loss.backward()                      # 4. 反向传播，计算梯度
        if batch_index == len(loader) - 1:
            diagnostics = {"encoder_grad_norm": gradient_norm(model.encoder.parameters()),
                           "head_grad_norm": gradient_norm(model.action_head.parameters())}
        optimizer.step()                     # 5. 用 Adam 更新参数
    if sequence_training:
        diagnostics["valid_action_coordinates"] = valid_coordinates
    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--manifest", type=Path, help="使用指定的归档划分，不改写当前数据缓存")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs, batch-size and lr must be positive.")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu.")
    torch.manual_seed(args.seed)

    train = PushTDataset("train", manifest_path=args.manifest)
    val = PushTDataset("val", manifest_path=args.manifest)
    train_ids = {r["episode_index"] for r in train.episodes}
    val_ids = {r["episode_index"] for r in val.episodes}
    if not train_ids or not val_ids or not train_ids.isdisjoint(val_ids):
        raise ValueError("Training and validation require non-empty, disjoint episode sets.")
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(args.seed))
    train_eval_loader = DataLoader(train, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    probe_indices = np.linspace(0, len(train) - 1, min(32, len(train))).astype(int)
    probe = [train[int(index)] for index in probe_indices]
    probe_images = torch.stack([sample["image"] for sample in probe]).to(device)
    probe_states = torch.stack([sample["state"] for sample in probe]).to(device)
    model = ResidualBehaviorCloningPolicy().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    initial_parameters = {name: tensor.detach().cpu().clone()
                          for name, tensor in model.state_dict().items()}

    # 每次训练保留独立目录，旧实验不覆盖；用用户所在的 UTC+8 时间命名。
    run_id = datetime.now(timezone(timedelta(hours=8))).strftime("bc_%Y%m%d_%H%M%S_%f")
    run = OUTPUTS / "runs" / run_id
    run.mkdir(parents=True, exist_ok=False)
    manifest_source = args.manifest.resolve() if args.manifest else (train.root / "manifest.json").resolve()
    manifest = json.loads(manifest_source.read_text(encoding="utf-8"))
    config = {**vars(args), "manifest": str(manifest_source), "device": device, "model": "ResidualBehaviorCloningPolicy",
              "torch_version": str(torch.__version__), "optimizer": "Adam",
              "loss": "MSE on action coordinates divided by 512",
              "train_samples": len(train), "val_samples": len(val),
              "train_episodes": sorted(train_ids), "val_episodes": sorted(val_ids),
              "position_scale": train.scale, "data_root": str(train.root),
              "steps_per_epoch": len(train_loader), "optimizer_steps": args.epochs * len(train_loader),
              "image_probe_indices": probe_indices.tolist()}
    (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Run:", run, flush=True)
    print(f"Device: {device} | train: {len(train)} | validation: {len(val)}", flush=True)
    print("Small-data pipeline experiment; MSE is not task success rate.", flush=True)

    best_mse = float("inf")
    best_epoch = 0
    history = []
    with (run / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "train_mse", "val_mse", "optimizer_steps",
                                                 "train_zero_feature_fraction", "val_zero_feature_fraction",
                                                 "image_dependency", "encoder_grad_norm", "head_grad_norm"])
        writer.writeheader()
        for epoch in range(args.epochs + 1):
            # epoch 0 记录随机初始化模型的基线，便于判断训练前后的变化。
            gradients = {"encoder_grad_norm": None, "head_grad_norm": None}
            if epoch > 0:
                gradients = train_one_epoch(model, train_loader, optimizer, device)
            train_mse = evaluate(model, train_eval_loader, device)
            val_mse = evaluate(model, val_loader, device)
            train_visual = encoder_statistics(model, train_eval_loader, device)
            val_visual = encoder_statistics(model, val_loader, device)
            dependence = image_dependency(model, probe_images, probe_states, train.scale)
            row = {"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse,
                   "optimizer_steps": epoch * len(train_loader),
                   "train_zero_feature_fraction": train_visual["zero_feature_fraction"],
                   "val_zero_feature_fraction": val_visual["zero_feature_fraction"],
                   "image_dependency": dependence["mean_abs_coordinate_difference"], **gradients}
            diagnostics = {"train_encoder": train_visual, "val_encoder": val_visual,
                           "image_dependency": dependence, "last_batch_gradients": gradients}
            history.append(row)
            writer.writerow(row)
            file.flush()
            if val_mse < best_mse:
                best_mse = val_mse
                best_epoch = epoch
                torch.save({"model_state_dict": model.state_dict(), "config": config,
                            "epoch": epoch, "val_mse": val_mse, "diagnostics": diagnostics}, run / "best.pt")
            print(f"Epoch {epoch:02d}/{args.epochs} | train MSE {train_mse:.6f} "
                  f"| val MSE {val_mse:.6f} | zero visual {train_visual['zero_feature_fraction']:.1%} "
                  f"| image effect {dependence['mean_abs_coordinate_difference']:.3f}", flush=True)

    torch.save({"model_state_dict": model.state_dict(), "config": config,
                "epoch": args.epochs, "val_mse": history[-1]["val_mse"], "diagnostics": diagnostics}, run / "last.pt")
    updated = any(not torch.equal(initial_parameters[name], tensor.detach().cpu())
                  for name, tensor in model.state_dict().items())
    if not updated:
        raise RuntimeError("No model parameters changed during training.")

    # 重新读取最佳权重并评估，确认保存的模型确实可用。
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=True)
    reloaded = ResidualBehaviorCloningPolicy().to(device)
    reloaded.load_state_dict(checkpoint["model_state_dict"])
    reloaded_mse = evaluate(reloaded, val_loader, device)
    if not math.isclose(reloaded_mse, best_mse, rel_tol=1e-5, abs_tol=1e-8):
        raise RuntimeError("Reloaded checkpoint does not reproduce the best validation loss.")
    summary = {"run_id": run_id, "parameters_updated": updated,
               "initial_train_mse": history[0]["train_mse"],
               "initial_val_mse": history[0]["val_mse"],
               "final_train_mse": history[-1]["train_mse"],
               "final_val_mse": history[-1]["val_mse"],
               "best_epoch": best_epoch, "best_val_mse": best_mse,
               "optimizer_steps": args.epochs * len(train_loader),
               "best_diagnostics": checkpoint["diagnostics"], "last_diagnostics": diagnostics,
               "train_mse_relative_reduction": 1 - min(row["train_mse"] for row in history) / history[0]["train_mse"],
               "checkpoint_reload_val_mse": reloaded_mse,
               "note": "Only a small-data training check; no simulation success rate measured."}
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Best epoch:", best_epoch, "| validation MSE:", best_mse)
    if checkpoint["diagnostics"]["train_encoder"]["zero_feature_fraction"] == 1.0:
        print("WARNING: The selected checkpoint has all-zero image features on the training set; parameter updates alone do not mean visual learning worked.")
    print("Parameters updated and best checkpoint reload verified.")
    print("Saved:", run)


if __name__ == "__main__":
    main()
