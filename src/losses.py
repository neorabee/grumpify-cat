"""CycleGAN loss functions: LSGAN adversarial, cycle-consistency, identity."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gan_loss(pred: torch.Tensor, is_real: bool) -> torch.Tensor:
    """LSGAN MSE loss of patch logits pred (any shape) against 1 (real) or 0 (fake)."""
    target = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
    return F.mse_loss(pred, target)


def cycle_loss(recon: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """L1 loss between reconstruction and original, tensors (B,3,H,W) in [-1,1]."""
    return F.l1_loss(recon, real)


def identity_loss(same: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """L1 loss between identity mapping result and its input (B,3,H,W) in [-1,1]."""
    return F.l1_loss(same, real)
