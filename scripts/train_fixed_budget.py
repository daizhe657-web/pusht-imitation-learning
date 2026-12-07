"""固定参数更新次数和验证间隔，公平比较不同训练数据规模。"""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from robot_agent.data_io import OUTPUTS
from robot_agent.policy_inputs import OBSERVATION_MODES, action_sequence_config, make_policy, make_policy_dataset, observation_config
from robot_agent.training_budget import BatchWindow, fixed_update_loader
from robot_agent.training_diagnostics import encoder_statistics, image_dependency
from scripts.train_policy import evaluate, evaluate_losses, train_one_epoch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--probe-manifest", type=Path, help="两组使用相同的训练图片作视觉探针")
    parser.add_argument("--updates", type=int, default=3240)
    parser.add_argument("--eval-every", type=int, default=324)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observation-mode", choices=OBSERVATION_MODES, default="single_frame")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path, help="可选的新输出目录，已存在时拒绝覆盖")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--action-horizon", type=int, default=8, help="序列策略输出长度，仅与 --supervised-action-steps 一起使用")
    parser.add_argument("--supervised-action-steps", type=int, help="启用序列头，实际监督前几步")
    parser.add_argument("--cpu-threads", type=int, help="可固定 CPU 张量线程数，GPU 实验建议 1")
    args = parser.parse_args(argv)
    if min(args.updates, args.eval_every, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Budgets and learning rate must be positive.")
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            parser.error("cpu-threads must be positive.")
        torch.set_num_threads(args.cpu_threads)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu.")
    torch.manual_seed(args.seed)
    if args.supervised_action_steps is not None:
        if args.observation_mode != "two_frame":
            parser.error("This sequence experiment requires --observation-mode two_frame.")
        model_config = action_sequence_config(args.supervised_action_steps, args.action_horizon)
    else:
        model_config = observation_config(args.observation_mode)
    input_config = {**model_config, "data_root": args.data_root}
    train = make_policy_dataset("train", input_config, args.manifest)
    val = make_policy_dataset("val", input_config, args.manifest)
    probe = make_policy_dataset("train", input_config, args.probe_manifest or args.manifest)
    train_ids = {record["episode_index"] for record in train.episodes}
    if not {record["episode_index"] for record in probe.episodes}.issubset(train_ids):
        raise ValueError("Image probes must only contain training episodes.")
    probe_indices = np.linspace(0, len(probe) - 1, min(32, len(probe))).astype(int)
    probe_samples = [probe[int(index)] for index in probe_indices]
    probe_images = torch.stack([sample["image"] for sample in probe_samples]).to(device)
    probe_states = torch.stack([sample["state"] for sample in probe_samples]).to(device)
    train_eval = DataLoader(train, batch_size=64, shuffle=False, num_workers=0)
    val_eval = DataLoader(val, batch_size=64, shuffle=False, num_workers=0)
    loader = fixed_update_loader(train, args.batch_size, args.updates, args.seed)
    model = make_policy(input_config).to(device)
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8")); digest.update(value.detach().cpu().numpy().tobytes())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    initial_parameters = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    run = args.output_dir or (OUTPUTS / "runs" / datetime.now(timezone(timedelta(hours=8))).strftime("bc_%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    config = {"training_mode": "fixed_updates", **model_config,
              "epochs": None, "optimizer_steps": args.updates, "eval_every_updates": args.eval_every,
              "batch_size": args.batch_size, "training_examples_seen": args.batch_size * args.updates,
              "sampler": "uniform_with_replacement_full_batches", "lr": args.lr, "seed": args.seed,
              "device": device, "torch_version": str(torch.__version__), "optimizer": "Adam",
              "loss": "masked action MSE, equal anchor weighting" if args.supervised_action_steps is not None else "MSE on action coordinates divided by 512", "position_scale": train.scale,
              "data_root": str(train.root), "manifest": str(args.manifest.resolve()),
              "train_episodes": sorted(train_ids), "val_episodes": manifest["val_episodes"],
              "test_episodes_reserved": manifest.get("test_episodes", []),
              "train_samples": len(train), "val_samples": len(val),
              "initial_parameters_sha256": digest.hexdigest(),
              "probe_manifest": str((args.probe_manifest or args.manifest).resolve()),
              "image_probe_indices": probe_indices.tolist()}
    config["cpu_threads"] = torch.get_num_threads()
    config["checkpoint_selection_metric"] = "first_action_validation_mse"
    config["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Run:", run, flush=True)
    print("Observation mode:", args.observation_mode, flush=True)
    print(f"Train {len(train_ids)} episodes / {len(train)} frames | validation {len(val.episodes)} episodes / {len(val)} frames | updates {args.updates}", flush=True)
    history = []
    best = float("inf")
    best_step = 0
    iterator = iter(loader)
    gradients = {"encoder_grad_norm": None, "head_grad_norm": None}
    step = 0
    valid_coordinates_seen = 0
    fields = ["epoch", "optimizer_steps", "train_mse", "val_mse", "train_zero_feature_fraction",
              "val_zero_feature_fraction", "image_dependency", "encoder_grad_norm", "head_grad_norm",
              "train_sequence_mse", "val_sequence_mse", "valid_action_coordinates_seen"]
    with (run / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader()
        while True:
            train_losses = evaluate_losses(model, train_eval, device)
            val_losses = evaluate_losses(model, val_eval, device)
            train_mse = train_losses["first_action_mse"]
            val_mse = val_losses["first_action_mse"]
            train_visual = encoder_statistics(model, train_eval, device)
            val_visual = encoder_statistics(model, val_eval, device)
            effect = image_dependency(model, probe_images, probe_states, train.scale)
            diagnostics = {"train_encoder": train_visual, "val_encoder": val_visual,
                           "image_dependency": effect, "last_batch_gradients": gradients,
                           "train_losses": train_losses, "val_losses": val_losses}
            epoch = step * args.batch_size / len(train)
            row = {"epoch": epoch, "optimizer_steps": step, "train_mse": train_mse, "val_mse": val_mse,
                   "train_zero_feature_fraction": train_visual["zero_feature_fraction"],
                   "val_zero_feature_fraction": val_visual["zero_feature_fraction"],
                   "image_dependency": effect["mean_abs_coordinate_difference"], **gradients,
                   "train_sequence_mse": train_losses["sequence_mse"], "val_sequence_mse": val_losses["sequence_mse"],
                   "valid_action_coordinates_seen": valid_coordinates_seen}
            writer.writerow(row); file.flush(); history.append(row)
            checkpoint = {"model_state_dict": model.state_dict(), "config": config, "epoch": epoch,
                          "optimizer_step": step, "val_mse": val_mse, "diagnostics": diagnostics}
            if val_mse < best:
                best, best_step = val_mse, step
                torch.save(checkpoint, run / "best.pt")
            print(f"Update {step:05d}/{args.updates} | train MSE {train_mse:.6f} | val MSE {val_mse:.6f} | zero visual {train_visual['zero_feature_fraction']:.1%}", flush=True)
            if step == args.updates:
                torch.save(checkpoint, run / "last.pt")
                break
            count = min(args.eval_every, args.updates - step)
            gradients = train_one_epoch(model, BatchWindow(iterator, count), optimizer, device)
            valid_coordinates_seen += gradients.pop("valid_action_coordinates", count * args.batch_size * 2)
            step += count
    saved = torch.load(run / "best.pt", map_location=device, weights_only=True)
    parameters_changed = any(not torch.equal(value.detach().cpu(), initial_parameters[name])
                             for name, value in model.state_dict().items())
    if not parameters_changed:
        raise RuntimeError("Training completed without changing any model parameters.")
    reloaded = make_policy(saved["config"]).to(device); reloaded.load_state_dict(saved["model_state_dict"])
    reloaded_loss = evaluate(reloaded, val_eval, device)
    if not math.isclose(reloaded_loss, best, rel_tol=1e-5, abs_tol=1e-8):
        raise RuntimeError("Selected checkpoint did not reproduce its validation MSE.")
    summary = {"run_id": run.name, "training_mode": "fixed_updates", "optimizer_steps": step,
               "training_examples_seen": step * args.batch_size, "initial_train_mse": history[0]["train_mse"],
               "initial_val_mse": history[0]["val_mse"], "final_train_mse": history[-1]["train_mse"],
               "final_val_mse": history[-1]["val_mse"], "best_val_mse": best, "best_optimizer_step": best_step,
               "best_epoch": saved["epoch"], "best_diagnostics": saved["diagnostics"], "last_diagnostics": diagnostics,
               "checkpoint_reload_val_mse": reloaded_loss, "parameters_updated": parameters_changed,
               "test_evaluated": False, "observation_mode": args.observation_mode,
               "valid_action_coordinates_seen": valid_coordinates_seen,
               "note": "Fixed update and full-batch-size budget; test episodes were not loaded for training or selection."}
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Best update:", best_step, "| validation MSE:", best, flush=True)
    print("Saved:", run, flush=True)
    return run.resolve()


if __name__ == "__main__":
    main()
