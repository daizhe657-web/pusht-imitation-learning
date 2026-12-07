"""以完整、等量的 minibatch 对照数据规模，避免小数据尾批造成样本预算差异。"""

import torch
from torch.utils.data import DataLoader, RandomSampler


def fixed_update_loader(dataset, batch_size, updates, seed):
    if len(dataset) < 1 or batch_size < 1 or updates < 1:
        raise ValueError("A nonempty dataset and positive batch/update counts are required.")
    sampler = RandomSampler(dataset, replacement=True, num_samples=batch_size * updates,
                            generator=torch.Generator().manual_seed(seed))
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0,
                      generator=torch.Generator().manual_seed(seed + 1))


class BatchWindow:
    def __init__(self, iterator, count):
        self.iterator, self.count = iterator, count

    def __len__(self):
        return self.count

    def __iter__(self):
        for _ in range(self.count):
            try:
                batch = next(self.iterator)
            except StopIteration:
                raise RuntimeError("Training iterator ended before the promised update budget.") from None
            yield batch
