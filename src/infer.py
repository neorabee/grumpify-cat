"""Inference helpers: load trained generators and translate PIL images."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.models import ResnetGenerator
from src.utils import tensor_to_pil

DIRECTIONS = ("blue_to_grumpy", "grumpy_to_blue")


def load_config(ckpt_path: str | Path) -> dict:
    """Load config.json stored next to the checkpoint."""
    cfg_path = Path(ckpt_path).parent / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found next to checkpoint: {cfg_path}")
    return json.loads(cfg_path.read_text())


def load_generators(
    ckpt_path: str | Path, device: torch.device, n_blocks: int = 9
) -> tuple[ResnetGenerator, ResnetGenerator]:
    """Return (G_AB, G_BA) in eval() mode with weights mapped to device."""
    cfg = load_config(ckpt_path)
    blocks = int(cfg.get("n_blocks", n_blocks))
    ngf = int(cfg.get("ngf", 64))
    img_size = int(cfg.get("img_size", 256))
    if img_size <= 0 or blocks <= 0 or ngf <= 0:
        raise ValueError(f"Invalid model config: n_blocks={blocks}, ngf={ngf}, img_size={img_size}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    g_ab = ResnetGenerator(n_blocks=blocks, ngf=ngf).to(device)
    g_ba = ResnetGenerator(n_blocks=blocks, ngf=ngf).to(device)
    g_ab.load_state_dict(ckpt["G_AB"])
    g_ba.load_state_dict(ckpt["G_BA"])
    g_ab.eval()
    g_ba.eval()
    return g_ab, g_ba


def translate(
    pil_image: Image.Image,
    direction: str,
    G_AB: ResnetGenerator,
    G_BA: ResnetGenerator,
    device: torch.device,
    img_size: int = 256,
) -> Image.Image:
    """Translate an RGB PIL image to a (img_size, img_size) PIL image in [0,255]."""
    if direction not in DIRECTIONS:
        raise ValueError(f"Invalid direction {direction!r}; expected one of {DIRECTIONS}")
    if img_size <= 0:
        raise ValueError(f"img_size must be positive, got {img_size}")
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    x = transform(pil_image.convert("RGB")).unsqueeze(0).to(device)
    generator = G_AB if direction == "blue_to_grumpy" else G_BA
    with torch.no_grad():
        y = generator(x)
    if y.shape != x.shape:
        raise ValueError(f"Generator output shape {tuple(y.shape)} != input {tuple(x.shape)}")
    return tensor_to_pil(y[0].cpu())
