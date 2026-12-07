"""固定并嵌套的轨迹级划分：小训练集包含于大训练集，共用验证/测试集。"""

import random


def nested_episode_split(episode_ids, preserved_train, *, large_count=100, val_count=20, test_count=20, seed=42):
    ids = set(episode_ids)
    preserved = sorted(set(preserved_train))
    if len(ids) != len(episode_ids) or len(preserved) != len(preserved_train):
        raise ValueError("Duplicate episode IDs are not allowed.")
    if not set(preserved).issubset(ids) or 3 in preserved or 3 not in ids:
        raise ValueError("Preserved training episodes must exist and exclude original validation episode 3.")
    if min(val_count, test_count) < 1 or large_count < len(preserved):
        raise ValueError("Invalid split sizes.")
    if large_count + val_count + test_count > len(ids):
        raise ValueError("Not enough episodes for the requested disjoint splits.")
    available = sorted(ids - set(preserved) - {3})
    random.Random(seed).shuffle(available)
    validation = [3] + available[:val_count - 1]
    test = available[val_count - 1:val_count - 1 + test_count]
    pool = available[val_count - 1 + test_count:]
    large = preserved + pool[:large_count - len(preserved)]
    return {"small_train": preserved, "large_train": sorted(large), "val": sorted(validation),
            "test": sorted(test), "unused_train_pool": sorted(pool[large_count - len(preserved):])}


def validate_episode_manifest(manifest):
    records = manifest["episodes"]
    ids = [record["episode_index"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate episode records.")
    groups = {}
    for split in ("train", "val", "test"):
        values = manifest.get(f"{split}_episodes", [])
        if len(values) != len(set(values)) or not set(values).issubset(ids):
            raise ValueError(f"Invalid or unknown {split} episode IDs.")
        groups[split] = set(values)
    if not groups["train"] or not groups["val"]:
        raise ValueError("Training and validation episodes must be nonempty.")
    if any(groups[left] & groups[right] for left, right in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Episode leakage across train/validation/test splits.")
    if any(record["length"] < 1 for record in records):
        raise ValueError("Episodes must contain frames.")


def split_manifest(inventory, train_ids, validation_ids, test_ids):
    result = {**inventory, "train_episodes": sorted(train_ids), "val_episodes": sorted(validation_ids),
              "test_episodes": sorted(test_ids), "test_status": "reserved_not_evaluated"}
    validate_episode_manifest(result)
    return result
