"""Check train_step on real data: 3 steps, finite losses, expected shapes."""
from __future__ import annotations

import math
from itertools import chain
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from src.dataset import UnpairedDataset
from src.models import build_models
from src.train import train_step
from src.utils import ImagePool, get_device, set_seed

LOSS_KEYS = ("loss_G", "loss_gan", "loss_cyc", "loss_id", "loss_D_A", "loss_D_B")
TENSOR_KEYS = ("real_A", "real_B", "fake_A", "fake_B", "rec_A", "rec_B")


def main() -> None:
    """Build models/optimisers on real train data and run 3 training steps."""
    set_seed(42)
    device = get_device()
    cfg = SimpleNamespace(device=device, lambda_cyc=10, lambda_id=5)
    nets = dict(zip(("G_AB", "G_BA", "D_A", "D_B"), build_models(device)))
    for m in nets.values():
        m.train()
    opts = {
        "opt_G": torch.optim.Adam(
            chain(nets["G_AB"].parameters(), nets["G_BA"].parameters()),
            lr=2e-4, betas=(0.5, 0.999)),
        "opt_D": torch.optim.Adam(
            chain(nets["D_A"].parameters(), nets["D_B"].parameters()),
            lr=2e-4, betas=(0.5, 0.999)),
    }
    pools = {"A": ImagePool(50), "B": ImagePool(50)}
    loader = DataLoader(UnpairedDataset("data", "train", 256), batch_size=1, shuffle=True)
    it = iter(loader)
    for step in range(3):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        out = train_step(batch, nets, opts, pools["A"], pools["B"], cfg)
        losses = {k: out[k] for k in LOSS_KEYS}
        for k, v in losses.items():
            assert isinstance(v, float) and math.isfinite(v), (k, v)
        for k in TENSOR_KEYS:
            assert tuple(out[k].shape) == (1, 3, 256, 256), (k, out[k].shape)
        print(f"step {step + 1}: " + " ".join(f"{k}={v:.4f}" for k, v in losses.items()))
    print("test_step passed")


if __name__ == "__main__":
    main()
