"""Inspect the raw dataset: tree, image counts and sample sizes."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def print_tree(root: Path, max_depth: int = 2) -> None:
    """Print the directory tree up to max_depth levels below root."""
    print(f"Tree of {root} (depth {max_depth}):")
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if len(rel.parts) <= max_depth:
            print(f"  {'  ' * (len(rel.parts) - 1)}{rel}{'/' if path.is_dir() else ''}")


def print_counts_and_samples(root: Path) -> None:
    """Print image counts and 5 sample image sizes per first-level subfolder."""
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(p for p in sub.rglob("*") if p.suffix.lower() in IMG_EXTS)
        print(f"\nSubfolder {sub.name}: {len(images)} image files")
        for p in images[:5]:
            with Image.open(p) as im:
                print(f"  {p.name}: {im.size} {im.mode}")


def main() -> None:
    """Parse args and inspect the raw dataset directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=Path, default=Path("cat/grumpifycat"))
    args = parser.parse_args()
    if not args.raw_dir.is_dir():
        raise FileNotFoundError(f"RAW_DIR does not exist: {args.raw_dir}")
    print_tree(args.raw_dir)
    print_counts_and_samples(args.raw_dir)


if __name__ == "__main__":
    main()
