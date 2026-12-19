"""Unpaired image dataset for CycleGAN (A = Russian Blue, B = Grumpy Cat)."""
from __future__ import annotations

import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def list_images(folder: Path) -> list[Path]:
    """Return sorted jpg/jpeg/png files in folder; raise if empty."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    if not files:
        raise ValueError(f"No images found in {folder}")
    return files


class UnpairedDataset(Dataset):
    """Return {'A','B','A_path','B_path'} tensors in [-1,1] of shape 3xHxW."""

    def __init__(self, root: str | Path, split: str, img_size: int = 256) -> None:
        super().__init__()
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        if img_size <= 0:
            raise ValueError(f"img_size must be positive, got {img_size}")
        self.root = Path(root)
        self.split = split
        self.img_size = img_size
        self.A = list_images(self.root / f"{split}A")
        self.B = list_images(self.root / f"{split}B")
        if split == "train":
            self.transform = transforms.Compose([
                transforms.Resize(int(img_size * 1.12)),
                transforms.RandomCrop(img_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ])

    def __len__(self) -> int:
        """Max domain length for train, min for test."""
        return max(len(self.A), len(self.B)) if self.split == "train" else min(len(self.A), len(self.B))

    def _load(self, path: Path):
        with Image.open(path) as im:
            return self.transform(im.convert("RGB"))

    def __getitem__(self, i: int) -> dict:
        """Return image A and unpaired/paired image B tensors in [-1,1]."""
        a_path = self.A[i % len(self.A)]
        if self.split == "train":
            j = random.randint(0, len(self.B) - 1)
        else:
            j = i % len(self.B)
        b_path = self.B[j]
        return {
            "A": self._load(a_path),
            "B": self._load(b_path),
            "A_path": str(a_path),
            "B_path": str(b_path),
        }
