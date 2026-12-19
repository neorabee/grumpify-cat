"""Copy dataset images into data/trainA, testA, trainB, testB splits."""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png"}
DOMAINS = ("A", "B")


def list_images(folder: Path) -> list[Path]:
    """Return sorted image files directly inside folder."""
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def is_readable(path: Path) -> bool:
    """Return True if path decodes as an RGB image."""
    try:
        with Image.open(path) as im:
            im.convert("RGB")
        return True
    except (OSError, ValueError):
        return False


def readable_images(folder: Path) -> list[Path]:
    """Return readable images in folder and print how many were skipped."""
    files = list_images(folder)
    ok = [p for p in files if is_readable(p)]
    print(f"{folder}: {len(files)} images, {len(files) - len(ok)} skipped (unreadable)")
    return ok


def copy_clean(items: list[Path], dest: Path) -> None:
    """Clear files in dest (created by this script) and copy items into it."""
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.iterdir():
        if old.is_file():
            old.unlink()
    for p in items:
        shutil.copy2(p, dest / p.name)


def build_split(raw_dir: Path, out_dir: Path) -> None:
    """Respect an existing raw split or create a seeded 10% test split."""
    rng = random.Random(42)
    pretest = all(list_images(raw_dir / f"test{d}") for d in DOMAINS)
    for d in DOMAINS:
        train_src = readable_images(raw_dir / f"train{d}")
        if not train_src:
            raise ValueError(f"No readable training images in {raw_dir / f'train{d}'}")
        if pretest:
            test_src = readable_images(raw_dir / f"test{d}")
        else:
            rng.shuffle(train_src)
            n_test = (
                min(len(train_src) - 1, max(10, int(round(0.1 * len(train_src)))))
                if len(train_src) > 1
                else 0
            )
            test_src, train_src = train_src[:n_test], train_src[n_test:]
        copy_clean(train_src, out_dir / f"train{d}")
        copy_clean(test_src, out_dir / f"test{d}")
        print(f"Domain {d}: {len(train_src)} train, {len(test_src)} test")


def main() -> None:
    """Parse paths and build the train/test folders."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=Path, default=Path("cat/grumpifycat"))
    parser.add_argument("--out_dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    if not args.raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset folder not found: {args.raw_dir}")
    build_split(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
