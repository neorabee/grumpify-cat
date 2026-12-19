"""Live API checks against http://localhost:8000 (health + /translate)."""
from __future__ import annotations

import base64
import os
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

BASE_URL = os.environ.get("API_URL", "http://localhost:8000")
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def first_image(folder: Path) -> Path:
    """Return the first sorted image in folder."""
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not files:
        raise FileNotFoundError(f"No images in {folder}")
    return files[0]


def post_image(path: Path, direction: str) -> requests.Response:
    """POST an image file and direction to /translate."""
    with open(path, "rb") as f:
        return requests.post(
            f"{BASE_URL}/translate",
            files={"image": (path.name, f, "image/jpeg")},
            data={"direction": direction},
            timeout=60,
        )


def main() -> None:
    """Run health, valid-translation, invalid-direction, bad-upload and 413 checks."""
    health = requests.get(f"{BASE_URL}/health", timeout=10)
    assert health.status_code == 200, health.text
    body = health.json()
    print("health:", body)
    assert body["status"] == "ok" and "device" in body

    test_a = first_image(Path("data/testA"))
    test_b = first_image(Path("data/testB"))
    for path, direction in ((test_a, "blue_to_grumpy"), (test_b, "grumpy_to_blue")):
        resp = post_image(path, direction)
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert isinstance(payload["generated_image"], str) and len(payload["generated_image"]) > 100
        assert not payload["generated_image"].startswith("data:")
        raw = base64.b64decode(payload["generated_image"])
        img = Image.open(BytesIO(raw))
        img.load()
        md = payload["metadata"]
        print(direction, img.format, img.size, "input", md["input_size"],
              "output", md["output_size"], "ms", md["inference_ms"])
        assert img.format == "PNG"
        assert img.size == (md["output_size"][0], md["output_size"][1])
        assert md["direction"] == direction
        assert md["model"] == "cyclegan-resnet" and md["checkpoint"] == "latest.pt"
        assert isinstance(md["inference_ms"], (int, float)) and md["inference_ms"] >= 0
        assert md["device"] in ("cuda", "mps", "cpu")

    # (b) invalid direction -> 400
    resp = post_image(test_a, "foo")
    assert resp.status_code == 400, (resp.status_code, resp.text)
    print("invalid direction:", resp.status_code, resp.json())

    # (c) non-image text file -> 400
    resp = requests.post(
        f"{BASE_URL}/translate",
        files={"image": ("note.txt", b"this is not an image", "text/plain")},
        data={"direction": "blue_to_grumpy"},
        timeout=30,
    )
    assert resp.status_code == 400, (resp.status_code, resp.text)
    print("text upload:", resp.status_code, resp.json())

    # unreadable bytes labelled as image -> 400
    resp = requests.post(
        f"{BASE_URL}/translate",
        files={"image": ("bad.jpg", b"not an image", "image/jpeg")},
        data={"direction": "blue_to_grumpy"},
        timeout=30,
    )
    assert resp.status_code == 400, (resp.status_code, resp.text)
    print("unreadable image:", resp.status_code, resp.json())

    # oversized upload (> 10 MB) -> 413
    big = b"\xff" * (11 * 1024 * 1024)
    resp = requests.post(
        f"{BASE_URL}/translate",
        files={"image": ("big.jpg", big, "image/jpeg")},
        data={"direction": "blue_to_grumpy"},
        timeout=30,
    )
    assert resp.status_code == 413, (resp.status_code, resp.text)
    print("oversized upload:", resp.status_code, resp.json())
    print("API tests passed")


if __name__ == "__main__":
    main()
