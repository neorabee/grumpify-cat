"""Send 10 held-out test images in both directions through the live /translate endpoint."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

BASE_URL = os.environ.get("API_URL", "http://localhost:8000")
OUT_DIR = Path("outputs/api_check")
EVAL_DIR = Path("outputs/eval")
IMG_EXTS = {".jpg", ".jpeg", ".png"}
DIRECTIONS = ("blue_to_grumpy", "grumpy_to_blue")
IMAGES_PER_DOMAIN = 5


def list_images(folder: Path) -> list[Path]:
    """Return sorted jpg/jpeg/png files in folder."""
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if len(files) < IMAGES_PER_DOMAIN:
        raise ValueError(f"Need {IMAGES_PER_DOMAIN} images in {folder}, found {len(files)}")
    return files


def call_translate(path: Path, direction: str) -> tuple[int, dict]:
    """POST one image + direction to /translate and return status code and JSON body."""
    with open(path, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/translate",
            files={"image": (path.name, f, "image/jpeg")},
            data={"direction": direction},
            timeout=120,
        )
    try:
        payload = resp.json()
    except ValueError:
        payload = {"raw": resp.text}
    return resp.status_code, payload


def compare_with_eval(stem: str, direction: str, arr: np.ndarray) -> dict | None:
    """Compare API output with Step 5.2 eval image when the matching output exists."""
    eval_subdir = "A2B" if direction == "blue_to_grumpy" else "B2A"
    ref_path = EVAL_DIR / eval_subdir / f"{stem}.png"
    if not ref_path.is_file():
        return None
    ref = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.int16)
    if ref.shape != arr.shape:
        raise ValueError(f"Shape mismatch vs {ref_path}: {ref.shape} vs {arr.shape}")
    diff = np.abs(ref - arr)
    return {"eval_file": str(ref_path), "max_abs_diff": int(diff.max()),
            "mean_abs_diff": round(float(diff.mean()), 4)}


def main() -> None:
    """Run 20 live calls, save PNGs + results.json + contact sheet, and assert health."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    picks = [(p, "A") for p in list_images(Path("data/testA"))[:IMAGES_PER_DOMAIN]]
    picks += [(p, "B") for p in list_images(Path("data/testB"))[:IMAGES_PER_DOMAIN]]
    results: list[dict] = []
    sheet_items: list[tuple[Image.Image, str]] = []
    for path, _domain in picks:
        for direction in DIRECTIONS:
            status, payload = call_translate(path, direction)
            if status != 200:
                raise RuntimeError(f"{path.name} {direction}: HTTP {status}: {payload}")
            img = Image.open(io.BytesIO(base64.b64decode(payload["generated_image"])))
            img.load()
            img = img.convert("RGB")
            arr = np.asarray(img, dtype=np.int16)
            std = float(arr.std())
            if img.size != (256, 256) or std <= 5.0:
                raise ValueError(f"Bad output for {path.name} {direction}: size={img.size}, std={std:.2f}")
            out_name = f"{direction}_{path.stem}.png"
            img.save(OUT_DIR / out_name)
            md = payload["metadata"]
            cmp = compare_with_eval(path.stem, direction, arr)
            results.append({
                "input": str(path), "direction": direction, "output": out_name,
                "status": status, "pixel_std": round(std, 2),
                "inference_ms": md["inference_ms"], "input_size": md["input_size"],
                "output_size": md["output_size"], "eval_compare": cmp,
            })
            label = f"{direction} | {path.stem[:22]}"
            sheet_items.append((img, label))
            print(f"{status} {direction:15s} {path.name[:36]:36s} std={std:5.1f} "
                  f"ms={md['inference_ms']:7.2f} cmp={cmp}")

    cols = 5
    rows = (len(sheet_items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 256, rows * 256), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (img, label) in enumerate(sheet_items):
        x, y = (i % cols) * 256, (i // cols) * 256
        sheet.paste(img.resize((256, 256)), (x, y))
        draw.rectangle([x, y, x + 170, y + 14], fill=(0, 0, 0))
        draw.text((x + 3, y + 2), f"{i}: {label}", fill=(255, 255, 255))
    sheet.save(OUT_DIR / "contact_sheet.png")
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    compared = [r for r in results if r["eval_compare"] is not None]
    print(f"calls={len(results)} all200=True compared_with_eval={len(compared)} "
          f"max_diff={max(r['eval_compare']['max_abs_diff'] for r in compared)}")
    print(f"wrote {OUT_DIR}/results.json and {OUT_DIR}/contact_sheet.png")


if __name__ == "__main__":
    main()
