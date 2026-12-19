"""FastAPI service exposing /health and /translate for CycleGAN inference."""
from __future__ import annotations

import base64
import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.infer import DIRECTIONS, load_config, load_generators, translate
from src.utils import get_device

MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
DEFAULT_CKPT = "checkpoints/baseline/latest.pt"
READ_CHUNK_BYTES = 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load generators once at startup from CKPT_PATH and store them on app.state."""
    ckpt_path = Path(os.environ.get("CKPT_PATH", DEFAULT_CKPT))
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    device = get_device()
    img_size = int(load_config(ckpt_path).get("img_size", 256))
    g_ab, g_ba = load_generators(ckpt_path, device)
    app.state.ckpt_path = ckpt_path
    app.state.device = device
    app.state.img_size = img_size
    app.state.g_ab = g_ab
    app.state.g_ba = g_ba
    print(f"loaded {ckpt_path} (img_size={img_size}, n_blocks from config) on {device}", flush=True)
    yield


app = FastAPI(title="Grumpify", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


async def _read_limited(file: UploadFile) -> bytes:
    """Read an upload in chunks, raising HTTP 413 as soon as it exceeds MAX_UPLOAD_BYTES."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413, detail=f"File exceeds the {MAX_UPLOAD_MB:g} MB upload limit"
            )
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/health")
def health() -> dict[str, str]:
    """Return service status and the device the generators are running on."""
    return {"status": "ok", "device": str(app.state.device)}


@app.post("/translate")
async def translate_endpoint(
    image: UploadFile = File(...), direction: str = Form(...)
) -> dict:
    """Translate an uploaded image (multipart) and return base64 PNG + metadata."""
    if direction not in DIRECTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid direction {direction!r}; expected one of {list(DIRECTIONS)}",
        )
    content_type = (image.content_type or "").lower()
    if not content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type {content_type!r}; expected an image file",
        )
    data = await _read_limited(image)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty")
    try:
        pil = Image.open(io.BytesIO(data))
        pil.load()
        pil = pil.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}") from exc
    input_size = list(pil.size)
    t0 = time.perf_counter()
    result = translate(
        pil, direction, app.state.g_ab, app.state.g_ba, app.state.device,
        img_size=app.state.img_size,
    )
    inference_ms = (time.perf_counter() - t0) * 1000.0
    buf = io.BytesIO()
    result.save(buf, format="PNG")
    metadata = {
        "direction": direction,
        "input_size": input_size,
        "output_size": list(result.size),
        "model": "cyclegan-resnet",
        "checkpoint": app.state.ckpt_path.name,
        "inference_ms": round(inference_ms, 2),
        "device": str(app.state.device),
    }
    return {
        "generated_image": base64.b64encode(buf.getvalue()).decode("ascii"),
        "metadata": metadata,
    }


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
