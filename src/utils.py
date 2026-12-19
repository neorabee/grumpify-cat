"""Shared utilities for the CycleGAN project."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid


def get_device() -> torch.device:
    """Return CUDA, MPS, or CPU device according to project rule 5."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def denorm(t: torch.Tensor) -> torch.Tensor:
    """Map a tensor in [-1, 1] to [0, 1] and clamp; shape is unchanged."""
    return (t * 0.5 + 0.5).clamp(0, 1)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Convert a single 3xHxW tensor in [-1, 1] to an RGB PIL image."""
    if t.ndim != 3 or t.shape[0] != 3:
        raise ValueError(f"Expected tensor shape (3, H, W), got {tuple(t.shape)}")
    arr = (denorm(t.detach().cpu()) * 255.0).round().to(torch.uint8)
    arr = arr.permute(1, 2, 0).numpy()
    return Image.fromarray(arr, mode="RGB")


def save_grid(tensors_list: Iterable[torch.Tensor], path: str | Path) -> None:
    """Save a list of Bx3xHxW tensors in [-1, 1] as rows of one grid image."""
    tensors = list(tensors_list)
    if not tensors:
        raise ValueError("tensors_list must not be empty")
    b = tensors[0].shape[0]
    for t in tensors:
        if t.ndim != 4 or t.shape[1] != 3:
            raise ValueError(f"Expected Bx3xHxW tensors, got {tuple(t.shape)}")
        if t.shape[0] != b:
            raise ValueError("All tensors in a grid must have the same batch size")
    rows = torch.cat([denorm(t.detach().cpu()) for t in tensors], dim=0)
    grid = make_grid(rows, nrow=b, padding=2, pad_value=1.0)
    arr = (grid.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).numpy()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ImagePool:
    """History buffer of detached images (Bx3xHxW in [-1,1]) for D updates."""

    def __init__(self, size: int = 50) -> None:
        if size < 0:
            raise ValueError(f"pool size must be >= 0, got {size}")
        self.size = size
        self.images: list[torch.Tensor] = []

    def query(self, images: torch.Tensor) -> torch.Tensor:
        """Return images (Bx3xHxW) mixed with stored history per buffer rules."""
        if self.size == 0:
            return images
        out = []
        for image in images:
            image = image.detach().clone().unsqueeze(0)
            if len(self.images) < self.size:
                self.images.append(image)
                out.append(image)
            elif random.random() < 0.5:
                out.append(image)
            else:
                idx = random.randint(0, self.size - 1)
                stored = self.images[idx].clone()
                self.images[idx] = image
                out.append(stored)
        return torch.cat(out, dim=0)
