"""Evaluate test-set translations and cycle-reconstruction metrics."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.infer import load_config, load_generators, translate
from src.utils import get_device

IMG_EXTS = {".jpg", ".jpeg", ".png"}
GRID_N = 8


def list_images(folder: Path) -> list[Path]:
    """Return sorted jpg/jpeg/png files in folder; raise if empty."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not files:
        raise ValueError(f"No images in {folder}")
    return files


def make_grid(rows: list[tuple[Image.Image, Image.Image, Image.Image]], path: Path) -> None:
    """Save rows of (original | translated | reconstructed) PIL images as one grid."""
    if not rows:
        raise ValueError("No rows to build grid")
    w, h = rows[0][0].size
    canvas = Image.new("RGB", (3 * w, len(rows) * h), (255, 255, 255))
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            if img.size != (w, h):
                raise ValueError(f"Grid image size mismatch: {img.size} vs {(w, h)}")
            canvas.paste(img.convert("RGB"), (c * w, r * h))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def run_direction(
    images: list[Path],
    direction: str,
    reverse_direction: str,
    G_AB,
    G_BA,
    device,
    img_size: int,
    trans_dir: Path,
    rec_dir: Path,
    grid_path: Path,
) -> dict[str, float]:
    """Translate/cycle all images in one direction and return mean L1 + SSIM."""
    l1s: list[float] = []
    ssims: list[float] = []
    grid_rows: list[tuple[Image.Image, Image.Image, Image.Image]] = []
    for idx, path in enumerate(images):
        orig = Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        trans = translate(orig, direction, G_AB, G_BA, device, img_size=img_size)
        rec = translate(trans, reverse_direction, G_AB, G_BA, device, img_size=img_size)
        name = path.stem + ".png"
        trans.save(trans_dir / name)
        rec.save(rec_dir / name)
        arr_o = np.asarray(orig, dtype=np.uint8)
        arr_r = np.asarray(rec, dtype=np.uint8)
        l1s.append(float(np.mean(np.abs(arr_o.astype(np.float32) - arr_r.astype(np.float32)))))
        ssims.append(float(structural_similarity(arr_o, arr_r, channel_axis=2, data_range=255)))
        if idx < GRID_N:
            grid_rows.append((orig, trans, rec))
    make_grid(grid_rows, grid_path)
    return {"n": len(images), "cycle_l1": float(np.mean(l1s)), "cycle_ssim": float(np.mean(ssims))}


def evaluate(ckpt: Path, data_root: Path, out_dir: Path) -> dict:
    """Evaluate a checkpoint on data/testA and data/testB and write metrics.json."""
    device = get_device()
    cfg = load_config(ckpt)
    img_size = int(cfg.get("img_size", 256))
    G_AB, G_BA = load_generators(ckpt, device)
    test_a = list_images(data_root / "testA")
    test_b = list_images(data_root / "testB")
    dirs = {name: out_dir / name for name in ("A2B", "B2A", "recA", "recB")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    res_a = run_direction(test_a, "blue_to_grumpy", "grumpy_to_blue", G_AB, G_BA,
                          device, img_size, dirs["A2B"], dirs["recA"], out_dir / "grid_A2B.png")
    res_b = run_direction(test_b, "grumpy_to_blue", "blue_to_grumpy", G_AB, G_BA,
                          device, img_size, dirs["B2A"], dirs["recB"], out_dir / "grid_B2A.png")
    metrics = {
        "checkpoint": str(ckpt),
        "img_size": img_size,
        "A2B": res_a,
        "B2A": res_b,
        "mean_cycle_l1": float((res_a["cycle_l1"] + res_b["cycle_l1"]) / 2.0),
        "mean_cycle_ssim": float((res_a["cycle_ssim"] + res_b["cycle_ssim"]) / 2.0),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    """Parse args and evaluate a checkpoint."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/baseline/latest.pt"))
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/eval"))
    args = parser.parse_args()
    if not args.ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    evaluate(args.ckpt, args.data_root, args.out_dir)


if __name__ == "__main__":
    main()
