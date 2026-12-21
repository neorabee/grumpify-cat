# Grumpify

Unpaired image-to-image translation between **Russian Blue** (domain A) and **Grumpy Cat** (domain B)
using a PyTorch CycleGAN (ResNet generators + PatchGAN discriminators), plus a FastAPI backend
(`POST /translate`) and a plain HTML/JS single-page frontend.

- `blue_to_grumpy` uses generator `G_AB`; `grumpy_to_blue` uses `G_BA`.
- The trained baseline checkpoint is `checkpoints/baseline/latest.pt` (256x256, 9 residual blocks, 200 epochs).
- All commands below are run from the project root (`grumpify/`).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On an NVIDIA GPU machine, if `python -c "import torch; print(torch.cuda.is_available())"` prints `False`,
install the CUDA wheels (NVIDIA driver required) and re-check:

```bash
pip install torch==2.16.0+cu132 torchvision==0.29.2+cu132 \
  --index-url https://download.pytorch.org/whl/cu132 \
  --extra-index-url https://pypi.org/simple
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Note: `pytorch-fid` 0.3.0 calls `scipy.linalg.sqrtm(..., disp=False)`, which was removed in SciPy 1.17+.
If FID fails with `sqrtm() got an unexpected keyword argument 'disp'`, install the compatible SciPy:
`pip install 'scipy==1.16.3'`.

## Prepare the data

The supplied archive (`cat/grumpifycat.zip`) contains `grumpifycat/trainA` (Russian Blue) and
`grumpifycat/trainB` (Grumpy Cat). Extract it so the raw folders are at:

```
cat/grumpifycat/trainA/
cat/grumpifycat/trainB/
```

Then copy a seeded 90/10 train/test split into `data/` (the raw dataset in `cat/` is never modified):

```bash
python src/prepare_data.py
```

This creates `data/trainA`, `data/testA`, `data/trainB`, `data/testB` with seed 42, holding out 10% per
domain (at least 10 images when available), skipping unreadable files and printing the skipped count.
With the supplied dataset the split is trainA=78, testA=10, trainB=193, testB=21. `data/` is gitignored.

## Train

GPU defaults match the baseline (256x256, batch 1, 9 residual blocks, 100 constant + 100 decay epochs,
lr 2e-4, lambda_cyc 10, lambda_id 5, pool size 50, seed 42):

```bash
mkdir -p outputs/baseline
python src/train.py --run_name baseline | tee outputs/baseline/train.log
```

The script writes checkpoints (`latest.pt` and `epoch_XXX.pt` every 5 epochs, plus `config.json`) to
`checkpoints/baseline/`, per-epoch sample grids to `outputs/baseline/epoch_XXX.png`, and TensorBoard
logs to `runs/baseline/`. On a CPU-only machine use the shorter schedule from the runbook
(noticeably slower):

```bash
python src/train.py --run_name baseline --img_size 128 --n_blocks 6 --epochs_const 30 --epochs_decay 30
```

To resume an interrupted run from its last saved epoch:

```bash
python src/train.py --run_name baseline --resume checkpoints/baseline/latest.pt
```

Keep the same schedule/architecture flags when resuming. TensorBoard can be opened with
`tensorboard --logdir runs/baseline`, and the loss curves can be plotted from the training log:

```bash
python src/plot_losses.py --log outputs/baseline/train.log --out outputs/baseline/loss_curves.png
```

## Evaluate

Translate all test images in both directions and compute cycle-reconstruction L1/SSIM (test sets only;
no training images are evaluated):

```bash
python src/evaluate.py
```

Defaults: checkpoint `checkpoints/baseline/latest.pt`, data `data/`, output `outputs/eval/`. It writes
`outputs/eval/A2B/`, `B2A/`, `recA/`, `recB/`, comparison grids `grid_A2B.png` and `grid_B2A.png`, and
`metrics.json`. To evaluate another checkpoint, pass `--ckpt` and `--out_dir`, for example
`python src/evaluate.py --ckpt checkpoints/baseline/latest.pt --out_dir outputs/eval/my_run`.

FID with `pytorch-fid` (use CPU `--device cpu` to avoid extra GPU memory; testB only has 21 images and
testA 10, so FID is unreliable on the test sets — the larger train sets are shown as a stable reference):

```bash
python -m pytorch_fid outputs/eval/A2B data/testB --device cpu
python -m pytorch_fid outputs/eval/A2B data/trainB --device cpu
python -m pytorch_fid outputs/eval/B2A data/testA --device cpu
python -m pytorch_fid outputs/eval/B2A data/trainA --device cpu
```

The script `python tests/fid_eval.py --baselines` runs the same pairs (plus untranslated baselines) and
writes `outputs/eval/fid.json`.

## Run the API

With the venv activated, start the server from the project root:

```bash
uvicorn api.main:app --port 8000
```

Environment variables: `CKPT_PATH` (default `checkpoints/baseline/latest.pt`) and `MAX_UPLOAD_MB`
(default `10`). If port 8000 is already in use on your machine, choose another port, for example
`uvicorn api.main:app --port 8001`, and use that port in the URLs below.

The generators are loaded once at startup on the best available device (`cuda`, `mps`, or `cpu`).
Endpoints:

- `GET /health` returns `{"status": "ok", "device": "<device>"}`.
- `POST /translate` takes multipart form fields `image` (file) and `direction`
  (`blue_to_grumpy` or `grumpy_to_blue`) and returns
  `{"generated_image": "<base64 PNG without data-URI prefix>", "metadata": {"direction", "input_size",
  "output_size", "model", "checkpoint", "inference_ms", "device"}}`.
  It rejects invalid directions, non-image types and unreadable files with HTTP 400, and files over
  `MAX_UPLOAD_MB` with HTTP 413.

Quick checks while the server runs in another terminal:

```bash
curl localhost:8000/health
curl -F image=@data/testA/Russian_Blue_146_cat0.jpg -F direction=blue_to_grumpy localhost:8000/translate
```

API test script (with the server running; if you used another port set `API_URL`):

```bash
python tests/test_api.py
API_URL=http://localhost:8001 python tests/test_api.py
```

## Open the frontend

With the API server running, open <http://localhost:8000/> in a browser (or the port you chose, e.g.
<http://localhost:8001/>). The FastAPI app serves `frontend/index.html` at `/`.

The page is a minimal dark single-page UI with sharp corners and no backend details shown. Drag
an image onto the centre box (or click it to browse). Translating starts immediately using the
selected direction (`Russian Blue -> Grumpy Cat` or `Grumpy Cat -> Russian Blue`). On desktop the
original and generated images are shown side by side; on phones the generated image appears below
the original and the page scrolls to it automatically. A **Download** link sits above the result,
**Choose another image** resets the page, and changing direction re-runs the current image. Upload,
network, and 400/413 errors appear as plain text above the box.
