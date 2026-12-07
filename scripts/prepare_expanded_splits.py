"""从完整缓存清单生成冻结的 20/100 轨迹对照划分，保留独立测试集。"""

import argparse
import json
from pathlib import Path

from robot_agent.data_io import OUTPUTS
from robot_agent.data_splits import nested_episode_split, split_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, default=OUTPUTS / "runs/bc_20261116_184236_319135/data_manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    old = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
    split = nested_episode_split([record["episode_index"] for record in inventory["episodes"]], old["train_episodes"])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "split_plan.json").write_text(json.dumps({"seed": 42, "source_inventory": str(args.inventory.resolve()), **split}, indent=2), encoding="utf-8")
    for name in ("small", "large"):
        manifest = split_manifest(inventory, split[f"{name}_train"], split["val"], split["test"])
        path = args.output / f"{name}_manifest.json"
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        frames = sum(record["length"] for record in manifest["episodes"] if record["episode_index"] in manifest["train_episodes"])
        print(name, "train episodes:", len(manifest["train_episodes"]), "frames:", frames, "validation:", len(split["val"]), "test reserved:", len(split["test"]))
        print("Manifest:", path.resolve())


if __name__ == "__main__":
    main()
