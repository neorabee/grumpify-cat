"""CycleGAN training step and (in Step 4.1) full training script."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.losses import cycle_loss, gan_loss, identity_loss
from src.utils import ImagePool


def train_step(
    batch: dict[str, Any],
    nets: dict[str, nn.Module],
    opts: dict[str, torch.optim.Optimizer],
    pool_A: ImagePool,
    pool_B: ImagePool,
    cfg: Any,
) -> dict[str, Any]:
    """Run one G then D update; tensors are Bx3xHxW in [-1,1]; returns losses+images."""
    dev = cfg.device
    g_ab, g_ba, d_a, d_b = nets["G_AB"], nets["G_BA"], nets["D_A"], nets["D_B"]
    opt_g, opt_d = opts["opt_G"], opts["opt_D"]
    real_A, real_B = batch["A"].to(dev), batch["B"].to(dev)
    for name, t in (("A", real_A), ("B", real_B)):
        if t.ndim != 4 or t.shape[1] != 3:
            raise ValueError(f"batch {name} must be Bx3xHxW, got {tuple(t.shape)}")

    opt_g.zero_grad()
    id_B = g_ab(real_B)
    id_A = g_ba(real_A)
    loss_id = identity_loss(id_B, real_B) + identity_loss(id_A, real_A)
    fake_B = g_ab(real_A)
    fake_A = g_ba(real_B)
    if fake_B.shape != real_B.shape or fake_A.shape != real_A.shape:
        raise ValueError("Generator output shape must match input shape")
    loss_gan = gan_loss(d_b(fake_B), True) + gan_loss(d_a(fake_A), True)
    rec_A = g_ba(fake_B)
    rec_B = g_ab(fake_A)
    loss_cyc = cycle_loss(rec_A, real_A) + cycle_loss(rec_B, real_B)
    loss_G = loss_gan + cfg.lambda_cyc * loss_cyc + cfg.lambda_id * loss_id
    saved = {
        "real_A": real_A.detach(), "real_B": real_B.detach(),
        "fake_A": fake_A.detach(), "fake_B": fake_B.detach(),
        "rec_A": rec_A.detach(), "rec_B": rec_B.detach(),
    }
    loss_G.backward()
    opt_g.step()

    opt_d.zero_grad()
    fB = pool_B.query(saved["fake_B"])
    fA = pool_A.query(saved["fake_A"])
    loss_D_B = 0.5 * (gan_loss(d_b(saved["real_B"]), True) + gan_loss(d_b(fB), False))
    loss_D_A = 0.5 * (gan_loss(d_a(saved["real_A"]), True) + gan_loss(d_a(fA), False))
    (loss_D_A + loss_D_B).backward()
    opt_d.step()

    return {
        "loss_G": float(loss_G.item()), "loss_gan": float(loss_gan.item()),
        "loss_cyc": float(loss_cyc.item()), "loss_id": float(loss_id.item()),
        "loss_D_A": float(loss_D_A.item()), "loss_D_B": float(loss_D_B.item()),
        **saved,
    }
