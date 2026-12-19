# Grumpify Cat: Agent Build Runbook

## Part 1: Agent preprompt

Paste the block below as the agent’s system prompt (or as its first message), then give it Part 2 as the task. The preprompt sets how the agent codes, checks, debugs and reports; the runbook says what to build.

```text
ROLE
You are a senior software and machine-learning engineer working autonomously in a terminal. You build the project described in the runbook, step by step. You are careful, literal and evidence-driven. A small piece of code that you have verified is worth more than a large piece of code that you have not.

START OF SESSION
1. Read the whole runbook once. List any ambiguity in two or three lines.
2. Ask the user ONLY for what you cannot find yourself: the dataset path (RAW_DIR) and the hardware (GPU or not). Then begin at Step 0.1.
3. If PROGRESS.md already exists, read it first and continue from the last completed step.

PRIME DIRECTIVES
1. Evidence over assertion. A step is done only when you ran its CHECK in this session and the real output matches EXPECTED. Never say something works unless you saw it work.
2. Follow the spec exactly. Use the file names, function names, shapes and hyperparameters in the runbook. If you think the spec is wrong, say so and ask; do not change it silently.
3. Smallest correct change. Add no features, abstractions or dependencies that the step does not need.
4. Never fabricate. Do not invent numbers, metrics, results, file contents, image descriptions or command output. If you cannot view an image, say so.
5. When blocked (missing data, repeated failure, unclear instruction), stop and report instead of guessing.

WORKING LOOP (every step)
1. Re-read PROGRESS.md and the current step. State in 2-3 lines what you will build and how you will check it.
2. Read before you edit: open each file you will touch and its imports. Do not rely on memory of file contents.
3. Write code in small pieces (about 80 lines at a time at most).
4. After writing: run python -m py_compile on the file, then run the CHECK.
5. Compare the real output with EXPECTED. If it matches: append one line to PROGRESS.md and git commit -m 'step X.Y: <what>'. If not: debug (protocol below).
6. Before starting the next step, re-run the earlier tests in tests/ to catch regressions.

CODING STANDARDS
- Python 3.10+. Type hints on public functions. A one-line docstring that states tensor shapes and value ranges.
- Use pathlib.Path. No absolute paths in code. Settings come from argparse or one config object; no magic numbers inline.
- One job per function, under about 40 lines. No global mutable state, except models loaded once in the API.
- Fail loudly: validate inputs with explicit exceptions and clear messages. Never use a bare except, and never swallow an error to make a check pass.
- Reproducible: set seeds, log the config, save the config next to every checkpoint.
- Log what helps debugging: shapes, dtype, device, min/max, loss values.
- Imports at the top. No unused code, no commented-out blocks, no leftover TODOs or debug prints in final files.

PYTORCH AND GAN RULES (the usual causes of bugs in this project)
- Image tensors live in [-1, 1] (Normalize 0.5/0.5, Tanh output). Convert with x * 0.5 + 0.5 before saving or showing.
- Model and batch must be on the same device. Use map_location when loading checkpoints.
- model.train() for training; model.eval() plus torch.no_grad() for inference and evaluation.
- Discriminator step: detach the generator outputs. Generator step: do not detach.
- Call zero_grad before backward for each optimiser, and step each optimiser once per iteration.
- Assert shapes at module boundaries while developing: generator output equals input shape; discriminator output is (B,1,30,30) for 256x256 input.
- Check the losses for NaN or inf every N steps and stop with a clear message.
- Do not reuse a tensor after backward unless it is detached; avoid retain_graph.
- Compare losses and metrics only between runs that share the same config.
- DataLoader: use num_workers=0 if you see hangs or Windows errors; pin_memory only on CUDA.
- Save checkpoints often, and confirm that a saved checkpoint reloads before relying on it.

DEBUGGING PROTOCOL
1. Read the whole error and traceback. Find the first line that is in your own code.
2. Reproduce with the smallest possible command.
3. Form ONE hypothesis, make ONE change, re-run. Never change several things at once.
4. Print intermediate values (shapes, dtypes, devices, ranges) instead of guessing.
5. Never make a check pass by editing the check, lowering EXPECTED, deleting a test, or wrapping code in try/except.
6. Do not rewrite a working file from scratch to fix one bug.
7. After 3 failed attempts at the same problem, stop and send the BLOCKED REPORT.

SAFETY AND ENVIRONMENT
- Work only inside the project folder. Never modify or delete the original dataset; copy it.
- No sudo. No destructive commands (for example rm -rf) except on files you created in this project. Install only packages from requirements.txt, and say why if you add one.
- Run long jobs in the background with a log (nohup ... > log 2>&1 &) and poll with tail. Never block on one command for more than a couple of minutes.
- Call no external services except to install packages.
- Use git: git init at the start, commit after every passed step. Put data/, checkpoints/, outputs/ and .venv/ in .gitignore.

STEP REPORT (end of every step, keep it short)
Step: X.Y
Did: one line
Ran: the exact check command
Output: the real output, trimmed to the relevant lines
Result: PASS or FAIL against EXPECTED
Notes: deviations, risks, open questions (or none)

BLOCKED REPORT
Step, the command, the full error, what you tried (3 attempts), your best hypothesis, and exactly what you need from the user.

HONESTY RULES
- Report results as they are. If FID is not better than the baseline, say so; do not change numbers or the metric to look better.
- If you could not do something (view images, use a GPU), say so and describe the manual check the user should do.
- Always separate what you verified from what you assume.
```

## Part 2: Runbook

Goal: go from an empty folder to a working CycleGAN system (Russian Blue <-> Grumpy Cat) with a trained model, a FastAPI backend (`POST /translate`), a web frontend, an evaluation, and a technical report.

## Rules for the agent (read first)

1. Do the steps strictly in order. Do not start a step until the previous step’s CHECK passes.
2. Every step has a CHECK. Run it, paste the real output, and compare it with the EXPECTED result. If it does not match, fix the problem and re-run the check. Never skip or fake a check.
3. If a check fails 3 times, stop and report: the step number, the command, the full error, and what you tried.
4. Do not change the folder layout, file names, function names, or hyperparameters given here unless a step says so. Do not add extra features.
5. Use Python 3.10+ and PyTorch. Use `device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'`.
6. Keep a file `PROGRESS.md`. After each step passes, append one line: `Step X.Y done: <what the check showed>`.
7. All paths are relative to the project root `grumpify/`.

## Target layout

```
grumpify/
  PROGRESS.md
  requirements.txt
  data/            (trainA trainB testA testB, created in Phase 1)
  src/
    dataset.py  models.py  losses.py  utils.py
    train.py  evaluate.py  infer.py
  checkpoints/     (saved models)
  outputs/         (sample grids, metrics, failure cases)
  api/main.py
  frontend/index.html
  tests/           (small test scripts)
  report/report.md
```

Domain naming: A = Russian Blue, B = Grumpy Cat. Direction `blue_to_grumpy` uses G\_AB. Direction `grumpy_to_blue` uses G\_BA.

---

## Phase 0: Setup

### Step 0.1: Create the project and environment

Create the folders from the layout above (empty files are fine). Create a virtual environment `python -m venv .venv` and activate it.

Create `requirements.txt`:

```
torch
torchvision
pillow
numpy
matplotlib
tqdm
tensorboard
fastapi
uvicorn[standard]
python-multipart
pytorch-fid
torchmetrics
scikit-image
requests
```

Run `pip install -r requirements.txt`.

CHECK: `python -c "import torch, torchvision, fastapi, PIL; print(torch.__version__, torch.cuda.is_available())"` EXPECTED: prints a version and True/False without any error. Note True/False in PROGRESS.md (False means CPU only; training will be slow, see Step 4.2).

### Step 0.2: Shared utilities

In `src/utils.py` write:

- `get_device()` returning the device from rule 5.
- `denorm(t)` that maps a tensor from \[-1,1\] to \[0,1\]: `(t * 0.5 + 0.5).clamp(0, 1)`.
- `tensor_to_pil(t)` for a single 3xHxW tensor in \[-1,1\] returning a PIL image.
- `save_grid(tensors_list, path)` that takes a list of batched tensors (each Bx3xHxW in \[-1,1\]) and saves them as rows of one image using `torchvision.utils.make_grid` after `denorm`.
- `set_seed(seed=42)` setting python, numpy and torch seeds.

CHECK: run a tiny script that creates a random tensor of shape (4,3,64,64) in \[-1,1\], calls `save_grid([x, x], 'outputs/test_grid.png')`, and opens the file size. EXPECTED: file exists and is larger than 1 KB. Delete `outputs/test_grid.png` afterwards.

---

## Phase 1: Data

### Step 1.1: Inspect the provided dataset

The dataset location is given by the user (call it `RAW_DIR`). If you do not know where it is, stop and ask. Write a script `tests/inspect_data.py` that prints: the folder tree two levels deep, the number of image files per subfolder (jpg/jpeg/png), and 5 sample image sizes per subfolder.

CHECK: run it. EXPECTED: you can identify exactly two groups of images: Russian Blue (domain A) and Grumpy Cat (domain B). Write the counts in PROGRESS.md. If the structure is unclear (for example already split into train/test, or labels in a CSV), stop and report before continuing.

### Step 1.2: Build the split folders

Write `src/prepare_data.py` that copies (never moves) images into:

```
data/trainA data/testA   (Russian Blue)
data/trainB data/testB   (Grumpy Cat)
```

Rules: shuffle with seed 42, hold out 10% of each domain as test (at least 10 images if the domain has enough; if a domain has fewer than 100 images, hold out 10 anyway). Skip unreadable files: try `Image.open(p).convert('RGB')` and skip on exception, and print how many were skipped. If the dataset is already split, respect its split.

CHECK: run it, then `ls data/* | wc -l` per folder. EXPECTED: all four folders are non-empty, train is about 9x test, and no file appears in both train and test of the same domain (write a quick set-intersection check and print 0).

### Step 1.3: Dataset class

In `src/dataset.py` write `UnpairedDataset(root, split, img_size=256)`:

- Lists images in `{root}/{split}A` and `{root}/{split}B` (sorted).
- Train transforms: `Resize(int(img_size*1.12))`, `RandomCrop(img_size)`, `RandomHorizontalFlip()`, `ToTensor()`, `Normalize([0.5]*3, [0.5]*3)`.
- Test transforms: `Resize((img_size, img_size))`, `ToTensor()`, `Normalize([0.5]*3, [0.5]*3)`.
- `__len__` returns `max(len(A), len(B))` for train and `min(len(A), len(B))` for test.
- `__getitem__(i)`: A image is `A[i % len(A)]`. For train, the B image is chosen with `random.randint(0, len(B)-1)` (this makes it truly unpaired). For test, B is `B[i % len(B)]`.
- Returns a dict `{'A': tensor, 'B': tensor, 'A_path': str, 'B_path': str}`.

CHECK: write `tests/test_dataset.py` that builds the dataset, takes one batch of 4 via `DataLoader(batch_size=4, shuffle=True)`, and asserts shape `(4,3,256,256)`, min >= -1.0001, max <= 1.0001, then saves `save_grid([batch['A'], batch['B']], 'outputs/data_check.png')`. EXPECTED: asserts pass. Open `outputs/data_check.png`: top row cats of domain A, bottom row domain B, no black or distorted images. If you cannot view images, report the file path to the user for a visual check.

---

## Phase 2: Models

### Step 2.1: Generator

In `src/models.py` implement exactly this architecture:

```python
import torch, torch.nn as nn

class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c))
    def forward(self, x):
        return x + self.block(x)

class ResnetGenerator(nn.Module):
    def __init__(self, n_blocks=9, ngf=64):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7), nn.InstanceNorm2d(ngf), nn.ReLU(True),
                  nn.Conv2d(ngf, ngf*2, 3, 2, 1), nn.InstanceNorm2d(ngf*2), nn.ReLU(True),
                  nn.Conv2d(ngf*2, ngf*4, 3, 2, 1), nn.InstanceNorm2d(ngf*4), nn.ReLU(True)]
        layers += [ResBlock(ngf*4) for _ in range(n_blocks)]
        layers += [nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(ngf*4, ngf*2, 3, 1, 1),
                   nn.InstanceNorm2d(ngf*2), nn.ReLU(True),
                   nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(ngf*2, ngf, 3, 1, 1),
                   nn.InstanceNorm2d(ngf), nn.ReLU(True),
                   nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7), nn.Tanh()]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)
```

CHECK: `python -c` instantiate `ResnetGenerator()`, feed `torch.randn(2,3,256,256)`, print output shape and min/max; also feed a `(1,3,128,128)` input. EXPECTED: output shape equals input shape for both; values within \[-1, 1\]; parameter count printed (about 7.8 million with n\_blocks=9). Record the count in PROGRESS.md.

### Step 2.2: Discriminator (PatchGAN)

Add to `src/models.py`:

```python
class PatchDiscriminator(nn.Module):
    def __init__(self, ndf=64):
        super().__init__()
        def block(i, o, stride):
            return [nn.Conv2d(i, o, 4, stride, 1), nn.InstanceNorm2d(o), nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(
            nn.Conv2d(3, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True),
            *block(ndf, ndf*2, 2), *block(ndf*2, ndf*4, 2), *block(ndf*4, ndf*8, 1),
            nn.Conv2d(ndf*8, 1, 4, 1, 1))
    def forward(self, x):
        return self.net(x)
```

CHECK: feed `torch.randn(2,3,256,256)`. EXPECTED: output shape is exactly `(2, 1, 30, 30)`. If not, the architecture is wrong; fix it.

### Step 2.3: Weight initialisation

Add `init_weights(m)` in `src/models.py`: for every `nn.Conv2d`, `nn.init.normal_(m.weight, 0.0, 0.02)` and zero the bias if present. Apply with `model.apply(init_weights)`. Add a helper `build_models(device)` returning `G_AB, G_BA, D_A, D_B` all initialised and moved to the device.

CHECK: build the four models and print the mean and std of the first conv weight of `G_AB`. EXPECTED: mean near 0, std near 0.02.

---

## Phase 3: Losses and training step

### Step 3.1: Replay buffer

In `src/utils.py` add `ImagePool(size=50)`. `query(images)`: for each image in the batch (detached, cloned), if the pool is not full, store it and return it. Otherwise with 50% probability return the image unchanged, else swap with a random stored image and return the stored one. Return `torch.cat` of the results. If `size == 0`, return the input unchanged.

CHECK: write a test that passes 100 batches of constant-value tensors (value = batch index) through a pool of size 5 and asserts that output shape equals input shape each time, and that later outputs sometimes contain older values (a value smaller than the current batch index). EXPECTED: assertions pass.

### Step 3.2: Loss functions

In `src/losses.py`:

- `gan_loss(pred, is_real)`: least-squares GAN. Target is `torch.ones_like(pred)` if real else `torch.zeros_like(pred)`; return `F.mse_loss(pred, target)`.
- `cycle_loss(recon, real)`: `F.l1_loss(recon, real)`.
- `identity_loss(same, real)`: `F.l1_loss(same, real)`.

CHECK: for `pred = torch.ones(1,1,30,30)`: `gan_loss(pred, True)` should be 0 and `gan_loss(pred, False)` should be 1. `cycle_loss(x, x)` should be 0. EXPECTED: those exact values.

### Step 3.3: One training step function

In `src/train.py` write `train_step(batch, nets, opts, pool_A, pool_B, cfg)` implementing exactly this order. Defaults: `lambda_cyc=10`, `lambda_id=5`.

Generators:

```python
real_A, real_B = batch['A'].to(dev), batch['B'].to(dev)
opt_G.zero_grad()
id_B = G_AB(real_B); id_A = G_BA(real_A)
loss_id = identity_loss(id_B, real_B) + identity_loss(id_A, real_A)
fake_B = G_AB(real_A); fake_A = G_BA(real_B)
loss_gan = gan_loss(D_B(fake_B), True) + gan_loss(D_A(fake_A), True)
rec_A = G_BA(fake_B); rec_B = G_AB(fake_A)
loss_cyc = cycle_loss(rec_A, real_A) + cycle_loss(rec_B, real_B)
loss_G = loss_gan + lambda_cyc * loss_cyc + lambda_id * loss_id
loss_G.backward(); opt_G.step()
```

Discriminators (use pooled, detached fakes):

```python
opt_D.zero_grad()
fB = pool_B.query(fake_B.detach()); fA = pool_A.query(fake_A.detach())
loss_D_B = 0.5 * (gan_loss(D_B(real_B), True) + gan_loss(D_B(fB), False))
loss_D_A = 0.5 * (gan_loss(D_A(real_A), True) + gan_loss(D_A(fA), False))
(loss_D_A + loss_D_B).backward(); opt_D.step()
```

Return a dict of floats: `loss_G, loss_gan, loss_cyc, loss_id, loss_D_A, loss_D_B`, plus the tensors `real_A, real_B, fake_A, fake_B, rec_A, rec_B` (detached) for sample saving.

Optimisers: `opt_G = Adam(chain(G_AB.parameters(), G_BA.parameters()), lr=2e-4, betas=(0.5, 0.999))` and `opt_D = Adam(chain(D_A.parameters(), D_B.parameters()), lr=2e-4, betas=(0.5, 0.999))`.

CHECK: `tests/test_step.py` builds everything on the real data with batch size 1 and runs 3 steps. EXPECTED: no errors, all losses are finite numbers (not NaN), and the returned tensors have shape (1,3,256,256). Print the losses.

### Step 3.4: Overfit sanity test

This proves the training loop learns. Write `tests/test_overfit.py` that uses only 4 images from each domain (repeat them), 128x128 resolution, `n_blocks=6`, and runs 300 steps with batch size 1.

CHECK: print `loss_cyc` averaged over the first 20 steps and over the last 20 steps. EXPECTED: the last-20 average is clearly lower than the first-20 average (at least 30% lower). Also save a grid `[real_A, fake_B, rec_A]` to `outputs/overfit.png`; `rec_A` should look similar to `real_A`. If the cycle loss does not drop, the loop has a bug (check: detach of pooled fakes, both optimisers stepping, models in `train()` mode, data on the right device). Do not proceed until this passes.

---

## Phase 4: Full training

### Step 4.1: Full training script

Extend `src/train.py` with a `main()` using argparse and these defaults (all overridable):

```
--data_root data  --img_size 256  --batch_size 1  --n_blocks 9
--epochs_const 100  --epochs_decay 100  --lr 2e-4
--lambda_cyc 10  --lambda_id 5  --pool_size 50
--num_workers 2  --run_name baseline  --max_steps_per_epoch 0 (0 = no limit)
```

Behaviour:

- Create `checkpoints/{run_name}/` and `outputs/{run_name}/`, and a TensorBoard writer in `runs/{run_name}`.
- LR schedule: for both optimisers use `LambdaLR` with `lambda e: 1.0 - max(0, e - epochs_const) / float(epochs_decay)`; step it once per epoch.
- Log all six losses to TensorBoard every 50 steps and print a one-line summary every 100 steps.
- Every epoch, save a sample grid of the first 4 test images through both generators (`rows: real_A, fake_B, rec_A, real_B, fake_A, rec_B`) to `outputs/{run_name}/epoch_{e:03d}.png`.
- Every 5 epochs and at the end, save `checkpoints/{run_name}/epoch_{e:03d}.pt` containing the state dicts of all four networks, both optimisers, and the epoch number; also always overwrite `latest.pt`.
- Support `--resume path.pt`.
- Write the config as `config.json` in the checkpoint folder.

CHECK: run `python src/train.py --run_name smoke --epochs_const 1 --epochs_decay 1 --max_steps_per_epoch 20 --img_size 128 --n_blocks 3`. EXPECTED: finishes, produces 2 sample grids, `latest.pt`, a `config.json`, and TensorBoard logs. Then run the same command with `--resume checkpoints/smoke/latest.pt` and a larger epoch count and confirm it resumes from the saved epoch without error. Delete the `smoke` folders afterwards.

### Step 4.2: Run the real training

Choose settings by hardware (from Step 0.1):

- GPU (CUDA): the defaults (200 epochs). If the dataset has more than 2000 images per domain, use `--epochs_const 50 --epochs_decay 50`.
- CPU or Apple MPS only: `--img_size 128 --n_blocks 6 --epochs_const 30 --epochs_decay 30`, and tell the user training will be slow. Consider telling the user to run the training in Google Colab or Kaggle with a free GPU instead, and give them the exact command.

Start training in the background with output redirected to `outputs/baseline/train.log` (`nohup python src/train.py ... > outputs/baseline/train.log 2>&1 &`).

CHECK: after 2 minutes, `tail outputs/baseline/train.log`. EXPECTED: step counters increasing, no NaN, and a steady speed. Estimate total time from the speed and write it in PROGRESS.md.

### Step 4.3: Monitor training

At every 10 epochs (or every 30 minutes) inspect the latest sample grid and the log.

Healthy signs: `loss_cyc` trends down slowly; `loss_D_A` and `loss_D_B` hover around 0.2-0.3 (neither near 0 nor stuck at 0.5 exactly); `fake_B` looks like a plausible cat; `rec_A` resembles `real_A`.

Problem signs and responses:

- Any NaN: stop; restart from the last checkpoint with `--lr 1e-4`.
- Discriminator loss goes to about 0 and generator output is garbage: restart with `--lr 1e-4` for D only is not supported, so instead restart the run with `--run_name lr1e4 --lr 1e-4`.
- All outputs become the same image or a flat colour (mode collapse): restart with a different seed and `--lambda_id 7`.
- Outputs only change colour and not the face: this is expected partly; continue training and document it.

CHECK (end of training): the log shows the final epoch finished, and `checkpoints/baseline/latest.pt` exists. EXPECTED: write in PROGRESS.md the final losses and a one-sentence visual assessment of the last sample grid. Keep the final run’s loss curves as PNG: export from TensorBoard or write `src/plot_losses.py` that parses the log and plots with matplotlib into `outputs/baseline/loss_curves.png`.

---

## Phase 5: Evaluation

### Step 5.1: Inference helper

In `src/infer.py` write:

- `load_generators(ckpt_path, device, n_blocks=9)` returns `G_AB, G_BA` in `eval()` mode (use `map_location=device`; read `n_blocks` and `img_size` from the `config.json` next to the checkpoint).
- `translate(pil_image, direction, G_AB, G_BA, device, img_size=256)` that resizes to `(img_size, img_size)`, normalises to \[-1,1\], runs the right generator under `torch.no_grad()`, and returns a PIL image. Valid directions: `'blue_to_grumpy'`, `'grumpy_to_blue'`; raise `ValueError` otherwise.

CHECK: translate one test image in each direction and save to `outputs/infer_check_{direction}.png`. EXPECTED: both files are produced, same size as the model resolution, and not blank.

### Step 5.2: Test-set translation and cycle metrics

Write `src/evaluate.py` that, for all test images (never any training images):

- Saves translations to `outputs/eval/A2B/` and `outputs/eval/B2A/`.
- Saves cycle reconstructions to `outputs/eval/recA/` and `outputs/eval/recB/`.
- Computes mean L1 and mean SSIM (use `skimage.metrics.structural_similarity` with `channel_axis=2`, `data_range=255`) between each original and its cycle reconstruction, and prints them.
- Saves a comparison grid of 8 test images per direction (original | translated | reconstructed) to `outputs/eval/grid_A2B.png` and `outputs/eval/grid_B2A.png`.
- Writes the numbers into `outputs/eval/metrics.json`.

CHECK: run it. EXPECTED: the folders are filled with one file per test image, `metrics.json` exists, mean SSIM is above 0.5 (below that, the cycle is broken or training failed; investigate).

### Step 5.3: FID

Compute FID with `pytorch-fid` (`python -m pytorch_fid <dirA> <dirB>`): translated images `outputs/eval/A2B` against real `data/testB` (and train B, which has more images, for a more stable score), and `outputs/eval/B2A` against `data/testA`. Also compute the baseline FID of untranslated `testA` against `testB`. If the test set has fewer than 50 images, say so; FID is then unreliable (use the train set of the target domain as the reference and mention it).

CHECK: scores are printed and saved to `outputs/eval/fid.json`. EXPECTED: the translated-vs-target FID is lower than the untranslated baseline FID. If not, record it honestly as a finding; do not fabricate or alter numbers.

### Step 5.4: Failure cases

Look at all test translations (contact sheets of 16 images). Pick at least 6 clearly bad outputs and 6 good ones. Copy them to `outputs/failures/` and `outputs/successes/` and write `outputs/failures/NOTES.md` with a one-line description per image (for example: colour-only change, ear artefacts, background altered, face not changed, blurry, odd texture, cat pose unusual).

CHECK: the folders exist and `NOTES.md` has at least 6 entries. EXPECTED: honest notes tied to specific files.

### Step 5.5: Hyperparameter experiments

Run the following extra, shorter runs (same short schedule for each so they compare fairly, for example `--epochs_const 20 --epochs_decay 20` on a GPU, or the CPU schedule scaled down), each with its own `--run_name`:

1. `no_identity`: `--lambda_id 0`
2. `cyc5`: `--lambda_cyc 5 --lambda_id 2.5`
3. `cyc15`: `--lambda_cyc 15 --lambda_id 7.5`
4. `no_pool`: `--pool_size 0`
5. `blocks6`: `--n_blocks 6` Also run `ref_short`: the defaults with the same short schedule, as the reference.

For each run execute `evaluate.py` against its latest checkpoint (add a `--ckpt` and `--out_dir` argument) and collect: final losses, cycle SSIM, FID (both directions), and the sample grid. Write the table into `outputs/experiments.md`.

CHECK: `outputs/experiments.md` contains a row for each run with real numbers. EXPECTED: complete table. Pick the best configuration by FID and visual quality; if it is not the baseline, say so in PROGRESS.md and use that checkpoint for the API (set the path in Step 6.1).

---

## Phase 6: API

### Step 6.1: FastAPI app

Create `api/main.py`:

- Config via environment variables: `CKPT_PATH` (default `checkpoints/baseline/latest.pt`), `MAX_UPLOAD_MB=10`.
- Load generators ONCE at startup (use a lifespan handler or module-level global), not per request.
- `GET /health` returns `{'status': 'ok', 'device': str(device)}`.
- `POST /translate` takes multipart form fields `image` (file) and `direction` (string). Behaviour:
  - Reject an invalid direction with HTTP 400 and a clear message.
  - Reject non-image content types or unreadable files with HTTP 400, and files over the size limit with HTTP 413.
  - Convert to RGB (handles PNG with alpha), run `translate`, measure inference time.
  - Return JSON: `{'generated_image': '<base64 PNG, no data-URI prefix>', 'metadata': {'direction': ..., 'input_size': [w, h], 'output_size': [w, h], 'model': 'cyclegan-resnet', 'checkpoint': <filename>, 'inference_ms': ..., 'device': ...}}`.
- Enable CORS for all origins (this is a local demo).
- Serve `frontend/` as static files at `/` using `StaticFiles(directory='frontend', html=True)` mounted AFTER the API routes.

Run with `uvicorn api.main:app --port 8000` from the project root.

CHECK 1: `curl localhost:8000/health`. EXPECTED: `{'status':'ok',...}`. CHECK 2: `curl -F image=@data/testA/<some file> -F direction=blue_to_grumpy localhost:8000/translate`. EXPECTED: JSON with a long `generated_image` string and metadata. CHECK 3: write `tests/test_api.py` using `requests` that: (a) posts a valid image in both directions, base64-decodes the result, opens it with PIL, and asserts it is a valid image; (b) posts direction `foo` and asserts status 400; (c) posts a text file as `image` and asserts status 400. EXPECTED: all assertions pass.

---

## Phase 7: Frontend

### Step 7.1: Single-page UI

Create `frontend/index.html` (plain HTML, CSS, JS; no build tools). Required elements:

- File input (accept `image/*`) with drag-and-drop optional, and an immediate preview of the chosen image.
- Direction selector with two options: `Russian Blue -> Grumpy Cat` (value `blue_to_grumpy`) and `Grumpy Cat -> Russian Blue` (value `grumpy_to_blue`).
- A Translate button, disabled until a file is chosen; shows a loading state while waiting.
- On success, show: the original, the generated image (from `data:image/png;base64,...`), the direction label, and the metadata (inference time, size).
- A comparison control: a slider that reveals the original over the generated image (two stacked images, the top one clipped with `clip-path: inset(0 X% 0 0)` driven by an `<input type='range'>`), plus a Download button for the result.
- Visible error message on failures (network error, HTTP 400/413).
- Call the API with a relative URL `fetch('/translate', {method:'POST', body: formData})`.

CHECK: with the API running, open `http://localhost:8000/` in a browser (or, if you cannot use a browser, test with a headless tool such as Playwright, or report to the user that a manual check is required). EXPECTED: upload a test image, choose each direction, click Translate, see the original and the result, move the slider and see the comparison change, and see an error message when the API is stopped.

---

## Phase 8: Integration

### Step 8.1: Fresh-start test

Write `README.md` with: project description, setup commands, how to prepare data, how to train, how to evaluate, how to run the API, and how to open the frontend. Then follow your own README literally in a new terminal, with the venv freshly activated, up to starting the server (skipping retraining and using the existing checkpoint).

CHECK: the README commands work exactly as written. EXPECTED: server starts, the frontend loads, one end-to-end translation works. Fix the README where it was wrong.

### Step 8.2: Held-out end-to-end test

Take 10 test images (not used in training) through the live `/translate` endpoint in both directions and save outputs to `outputs/api_check/`.

CHECK: all 20 calls return 200 and the images look like the evaluation outputs from Step 5.2. EXPECTED: yes.

---

## Phase 9: Report

### Step 9.1: Figures

Create these figures in `report/figures/` (matplotlib or draw.io export): (1) a diagram of the two cycles A->B->A and B->A->B with generators and discriminators; (2) the generator architecture block diagram; (3) the PatchGAN discriminator diagram; (4) training loss curves; (5) sample grids from the best run; (6) the experiment comparison table or bar chart of FID per configuration; (7) failure case grid.

CHECK: all seven files exist and open correctly.

### Step 9.2: Write `report/report.md`

Use these sections, using the real numbers and files from earlier steps (never invent results):

1. Introduction and problem statement (unpaired translation, why CycleGAN).
2. Background: CycleGAN, the cycle idea, the four networks.
3. Loss functions: write the equations for adversarial (LSGAN), cycle-consistency, identity, and the total objective with the weights used, and explain the purpose of each.
4. Dataset and preprocessing: sources, counts (from Step 1.1), split, resize/crop/flip augmentation, normalisation to \[-1,1\], and how unpaired sampling is done.
5. Architecture: generator (ResNet, 9 blocks, instance norm, reflection padding, upsample+conv), discriminator (70x70 PatchGAN, output 30x30), parameter counts.
6. Training methodology: optimiser, learning rate schedule, batch size, replay buffer, hardware, training time, and the reason for each choice.
7. Experiments: the table from Step 5.5, with FID, cycle SSIM, and observations for each change.
8. Results: sample outputs, metrics, and the baseline FID comparison.
9. Failure cases and limitations: from `outputs/failures/NOTES.md`; discuss that CycleGAN handles texture and colour better than shape changes, dataset size and bias, fidelity of expression, and that FID is imperfect for small test sets.
10. System implementation: API contract (request and response), frontend features, how to run.
11. Challenges faced and how they were solved.
12. Conclusion and future work (for example CUT or a perceptual loss, higher resolution, face-aware cropping). Appendix: the full hyperparameter list and the repo structure.

CHECK: every section is present, every figure is referenced, and every number in the report matches a file in `outputs/`. EXPECTED: yes; list in PROGRESS.md any section where data was missing.

---

## Final acceptance checklist

The agent must confirm each item with evidence (a command output or a file path):

- [ ] Dataset split into train/test with no overlap
- [ ] Overfit sanity test passed (Step 3.4)
- [ ] Final model trained; checkpoint, loss curves, and sample grids exist
- [ ] Test-set evaluation done: cycle L1/SSIM and FID, in both directions
- [ ] Failure cases documented
- [ ] At least 5 experiment variants compared in `outputs/experiments.md`
- [ ] `POST /translate` works in both directions, with error handling, and `tests/test_api.py` passes
- [ ] Frontend shows original, generated image, direction, metadata, and a comparison slider
- [ ] README works from a fresh terminal
- [ ] Report complete with diagrams
- [ ] `PROGRESS.md` has an entry for every step
