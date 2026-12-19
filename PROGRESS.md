# PROGRESS

- Step 0.1 done: created layout + .venv; `python -c "import torch, torchvision, fastapi, PIL; print(torch.__version__, torch.cuda.is_available())"` printed `2.16.0+cpu False`. CPU-only torch wheel installed because no NVIDIA driver is loaded (`/dev/nvidia*` absent, no `nvidia-smi`); torch.cuda.is_available()=False.
- Step 0.2 done: src/utils.py (get_device, denorm, tensor_to_pil, save_grid, set_seed); grid check wrote outputs/test_grid.png (100366 bytes > 1 KB) and removed it.
- Step 1.1 done: `tests/inspect_data.py` on `cat/grumpifycat` shows exactly two groups: trainA (Russian Blue) 88 images, trainB (Grumpy Cat) 214 images; samples are 286x286 RGB. No pre-existing test split or CSV labels.
- Step 1.2 done: split copied to data/: trainA=78/testA=10, trainB=193/testB=21, 0 skipped; overlap=0 both domains; ratios 7.80 (A, min-10 rule) and 9.19 (B).
- Step 1.3 done: UnpairedDataset train batch A/B shape (4,3,256,256), range [-1,1]; outputs/data_check.png visually checked: top row Russian Blue, bottom row Grumpy Cat, no black/distorted images.
- Step 2.1 done: exact ResnetGenerator outputs same shape for (2,3,256,256) and (1,3,128,128), values in [-1,1]; parameter count = 11,378,179 (n_blocks=9). Spec text says about 7.8M, but exact given architecture gives 11.38M; 7.8M corresponds to n_blocks=6 (7,839,235) — architecture left exactly as specified.
- Step 2.2 done: PatchDiscriminator on (2,3,256,256) outputs exactly (2,1,30,30); params 2,764,737.
- Step 2.3 done: init_weights + build_models; G_AB first conv weight (64,3,7,7) mean=-0.000165 std=0.0199; all params on cpu.
- Step 3.1 done: ImagePool(size=5) test over 100 constant batches kept shape (2,3,8,8) and returned older stored values; size=0 returned input unchanged.
- Step 3.2 done: gan_loss(ones, True)=0, gan_loss(ones, False)=1, cycle_loss(x,x)=0, identity_loss(x,x)=0.
- Step 3.3 done: tests/test_step.py ran 3 real-data steps at 256px on cpu; all losses finite (step3 loss_G=24.29 loss_gan=4.06 loss_cyc=1.38 loss_id=1.29 loss_D_A=1.77 loss_D_B=2.18) and returned tensors shape (1,3,256,256).
- Step 3.4 done: overfit test (4+4 images, 128px, n_blocks=6, 300 steps) loss_cyc first-20=0.7622 last-20=0.3022 (60.4% lower); outputs/overfit.png viewed: row3 rec_A matches real_A pose/structure with colour artefacts.
- Step 4.1 done: smoke run (2 epochs, 20 steps each, 128px, n_blocks=3) produced epoch_000/001.png, latest.pt, config.json, runs/smoke tfevents; resume from latest.pt with 3 epochs started at epoch 2 and finished without error; smoke artifacts deleted.
- Step 4.2 done: NVIDIA driver 620.73.04 active; reinstalled torch 2.16.0+cu132, torch.cuda.is_available()=True (RTX 3060 Laptop GPU, 6 GB). Baseline training launched with GPU defaults (200 epochs, 256px, n_blocks=9, batch 1) in background to outputs/baseline/train.log. After ~2 min: epoch 1 step 200 at 82.4s, ~0.41 s/step, 193 steps/epoch -> 38,600 steps ~ 4.4 h estimated; losses finite, steady speed.
