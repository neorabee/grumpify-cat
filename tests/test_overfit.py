"""Overfit sanity test: 4 images per domain, 128px, 6 blocks, 300 steps."""
from __future__ import annotations

import time
from itertools import chain
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from src.dataset import UnpairedDataset
from src.models import build_models
from src.train import train_step
from src.utils import ImagePool, get_device, save_grid, set_seed


def main() -> None:
    """Train 300 steps on 4+4 repeated images; check cycle loss drops >=30%."""
    set_seed(42)
    device = get_device()
    print("device:", device)
    cfg = SimpleNamespace(device=device, lambda_cyc=10, lambda_id=5)
    ds = UnpairedDataset("data", "train", img_size=128)
    ds.A = ds.A[:4]
    ds.B = ds.B[:4]
    print(f"subset: {len(ds.A)} A images, {len(ds.B)} B images")
    loader = DataLoader(ds, batch_size=1, shuffle=True)
    nets = dict(zip(("G_AB", "G_BA", "D_A", "D_B"), build_models(device, n_blocks=6)))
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
    pool_A, pool_B = ImagePool(50), ImagePool(50)
    cyc_hist: list[float] = []
    it = iter(loader)
    t0 = time.time()
    last = None
    for step in range(300):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        out = train_step(batch, nets, opts, pool_A, pool_B, cfg)
        cyc_hist.append(out["loss_cyc"])
        last = out
        if not torch.isfinite(torch.tensor(out["loss_cyc"])):
            raise FloatingPointError(f"non-finite cycle loss at step {step + 1}")
        if (step + 1) % 50 == 0:
            print(f"step {step + 1}: loss_cyc={out['loss_cyc']:.4f} "
                  f"loss_G={out['loss_G']:.4f} elapsed={time.time() - t0:.1f}s", flush=True)
    first = sum(cyc_hist[:20]) / 20.0
    last20 = sum(cyc_hist[-20:]) / 20.0
    print(f"loss_cyc first-20 avg={first:.4f} last-20 avg={last20:.4f} "
          f"reduction={(1 - last20 / first) * 100:.1f}%")
    save_grid([last["real_A"], last["fake_B"], last["rec_A"]], "outputs/overfit.png")
    print("saved outputs/overfit.png")
    assert last20 < 0.7 * first, "last-20 cycle loss must be at least 30% lower than first-20"
    print("overfit check passed")


if __name__ == "__main__":
    main()
