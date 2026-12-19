"""Check UnpairedDataset batch shapes, value range and grid save."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from src.dataset import UnpairedDataset
from src.utils import save_grid, set_seed


def main() -> None:
    """Build train dataset, fetch one batch of 4, assert and save grid."""
    set_seed(42)
    ds = UnpairedDataset("data", "train", img_size=256)
    batch = next(iter(DataLoader(ds, batch_size=4, shuffle=True)))
    for key in ("A", "B"):
        t = batch[key]
        print(key, tuple(t.shape), t.dtype, float(t.min()), float(t.max()))
        assert tuple(t.shape) == (4, 3, 256, 256), tuple(t.shape)
        assert t.min() >= -1.0001 and t.max() <= 1.0001, (t.min(), t.max())
    save_grid([batch["A"], batch["B"]], "outputs/data_check.png")
    print("saved outputs/data_check.png")
    print("A_paths:", batch["A_path"][:2])
    print("B_paths:", batch["B_path"][:2])


if __name__ == "__main__":
    main()
