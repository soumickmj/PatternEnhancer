from typing import Any

import lightning as L
import torch
from torch.utils.data import DataLoader, Sampler

from . import build_dataset


class ShuffleByVolume(Sampler):
    """Random order in which neighbours come from the few volumes a worker has in its cache.

    A full shuffle would read a whole volume from disk for every slice or patch.
    """

    def __init__(self, files, window):
        """`files[i]` is the volume of item i; items of `window` volumes at a time are mixed."""
        self.files, self.window = torch.as_tensor(files), window

    def __len__(self):
        return len(self.files)

    def __iter__(self):
        volumes = self.files.unique()
        for group in volumes[torch.randperm(len(volumes))].split(self.window):
            items = torch.isin(self.files, group).nonzero().flatten()
            yield from items[torch.randperm(len(items))].tolist()


class ReconData(L.LightningDataModule):
    """`train` and `val` are each a dataset config {"type": ..., **args}."""

    def __init__(self, train: dict[str, Any] | None = None, val: dict[str, Any] | None = None,
                 batch_size: int = 1, num_workers: int = 0):
        super().__init__()
        self.configs = {"train": train, "val": val}
        self.loader_args = {"batch_size": batch_size, "num_workers": num_workers,
                            "persistent_workers": num_workers > 0, "pin_memory": torch.cuda.is_available()}

    def _loader(self, split, shuffle=False):
        if not self.configs[split]:
            return []
        dataset = build_dataset(self.configs[split])
        if shuffle and hasattr(dataset, "cache_size"):
            order = {"sampler": ShuffleByVolume(dataset.volume_of_items(), dataset.cache_size)}
        else:
            order = {"shuffle": shuffle}
        return DataLoader(dataset, **order, **self.loader_args)

    def train_dataloader(self):
        return self._loader("train", shuffle=True)

    def val_dataloader(self):
        return self._loader("val")
