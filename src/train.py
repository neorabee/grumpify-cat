"""CycleGAN training step plus full argparse training script."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from itertools import chain
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import UnpairedDataset
from src.losses import cycle_loss, gan_loss, identity_loss
from src.models import build_models
from src.utils import ImagePool, get_device, save_grid, set_seed

LOSS_KEYS = ("loss_G", "loss_gan", "loss_cyc", "loss_id", "loss_D_A", "loss_D_B")
NET_KEYS = ("G_AB", "G_BA", "D_A", "D_B")


def train_step(
    batch: dict[str, Any],
    nets: dict[str, nn.Module],
    opts: dict[str, torch.optim.Optimizer],
    pool_A: ImagePool,
    pool_B: ImagePool,
    cfg: Any,
) -> dict[str, Any]:
    """Run one G then D update; tensors are Bx3xHxW in [-1,1]; returns losses+images."""
    dev = cfg.device
    g_ab, g_ba, d_a, d_b = nets["G_AB"], nets["G_BA"], nets["D_A"], nets["D_B"]
    opt_g, opt_d = opts["opt_G"], opts["opt_D"]
    real_A, real_B = batch["A"].to(dev), batch["B"].to(dev)
    for name, t in (("A", real_A), ("B", real_B)):
        if t.ndim != 4 or t.shape[1] != 3:
            raise ValueError(f"batch {name} must be Bx3xHxW, got {tuple(t.shape)}")

    opt_g.zero_grad()
    id_B = g_ab(real_B)
    id_A = g_ba(real_A)
    loss_id = identity_loss(id_B, real_B) + identity_loss(id_A, real_A)
    fake_B = g_ab(real_A)
    fake_A = g_ba(real_B)
    if fake_B.shape != real_B.shape or fake_A.shape != real_A.shape:
        raise ValueError("Generator output shape must match input shape")
    loss_gan = gan_loss(d_b(fake_B), True) + gan_loss(d_a(fake_A), True)
    rec_A = g_ba(fake_B)
    rec_B = g_ab(fake_A)
    loss_cyc = cycle_loss(rec_A, real_A) + cycle_loss(rec_B, real_B)
    loss_G = loss_gan + cfg.lambda_cyc * loss_cyc + cfg.lambda_id * loss_id
    saved = {
        "real_A": real_A.detach(), "real_B": real_B.detach(),
        "fake_A": fake_A.detach(), "fake_B": fake_B.detach(),
        "rec_A": rec_A.detach(), "rec_B": rec_B.detach(),
    }
    loss_G.backward()
    opt_g.step()

    opt_d.zero_grad()
    fB = pool_B.query(saved["fake_B"])
    fA = pool_A.query(saved["fake_A"])
    loss_D_B = 0.5 * (gan_loss(d_b(saved["real_B"]), True) + gan_loss(d_b(fB), False))
    loss_D_A = 0.5 * (gan_loss(d_a(saved["real_A"]), True) + gan_loss(d_a(fA), False))
    (loss_D_A + loss_D_B).backward()
    opt_d.step()

    return {
        "loss_G": float(loss_G.item()), "loss_gan": float(loss_gan.item()),
        "loss_cyc": float(loss_cyc.item()), "loss_id": float(loss_id.item()),
        "loss_D_A": float(loss_D_A.item()), "loss_D_B": float(loss_D_B.item()),
        **saved,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse training hyperparameters and paths."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--n_blocks", type=int, default=9)
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--grad_checkpoint", action="store_true")
    parser.add_argument("--epochs_const", type=int, default=100)
    parser.add_argument("--epochs_decay", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda_cyc", type=float, default=10.0)
    parser.add_argument("--lambda_id", type=float, default=5.0)
    parser.add_argument("--pool_size", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--run_name", type=str, default="baseline")
    parser.add_argument("--max_steps_per_epoch", type=int, default=0)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--checkpoint_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.epochs_decay <= 0:
        raise ValueError("epochs_decay must be positive")
    return args


def build_optimizers(
    nets: dict[str, nn.Module], lr: float, epochs_const: int, epochs_decay: int
) -> tuple[dict[str, torch.optim.Optimizer], dict[str, torch.optim.lr_scheduler.LambdaLR]]:
    """Build Adam optimisers and LambdaLR schedulers for G and D."""
    opt_g = torch.optim.Adam(
        chain(nets["G_AB"].parameters(), nets["G_BA"].parameters()), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(
        chain(nets["D_A"].parameters(), nets["D_B"].parameters()), lr=lr, betas=(0.5, 0.999))

    def lr_lambda(e: int) -> float:
        return 1.0 - max(0, e - epochs_const) / float(epochs_decay)

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda=lr_lambda)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda=lr_lambda)
    return {"opt_G": opt_g, "opt_D": opt_d}, {"sched_G": sched_g, "sched_D": sched_d}


def save_checkpoint(
    path: Path,
    nets: dict[str, nn.Module],
    opts: dict[str, torch.optim.Optimizer],
    scheds: dict[str, torch.optim.lr_scheduler.LambdaLR],
    epoch: int,
) -> None:
    """Save all four nets, both optimisers/schedulers and the epoch number."""
    state: dict[str, Any] = {k: nets[k].state_dict() for k in NET_KEYS}
    state.update({k: opts[k].state_dict() for k in ("opt_G", "opt_D")})
    state.update({k: scheds[k].state_dict() for k in ("sched_G", "sched_D")})
    state["epoch"] = int(epoch)
    torch.save(state, path)


def load_checkpoint(
    path: str | Path,
    nets: dict[str, nn.Module],
    opts: dict[str, torch.optim.Optimizer],
    scheds: dict[str, torch.optim.lr_scheduler.LambdaLR],
    device: torch.device,
) -> int:
    """Load checkpoint into nets/opts/scheds with map_location and return saved epoch."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    for k in NET_KEYS:
        nets[k].load_state_dict(ckpt[k])
    for k in ("opt_G", "opt_D"):
        opts[k].load_state_dict(ckpt[k])
    for k in ("sched_G", "sched_D"):
        scheds[k].load_state_dict(ckpt[k])
    return int(ckpt["epoch"])


@torch.no_grad()
def save_sample_grid(
    test_batch: dict[str, Any], nets: dict[str, nn.Module], device: torch.device, path: Path
) -> None:
    """Save rows real_A, fake_B, rec_A, real_B, fake_A, rec_B from 4 test images."""
    modes = {k: nets[k].training for k in NET_KEYS}
    for m in nets.values():
        m.eval()
    real_A = test_batch["A"].to(device)
    real_B = test_batch["B"].to(device)
    fake_B = nets["G_AB"](real_A)
    rec_A = nets["G_BA"](fake_B)
    fake_A = nets["G_BA"](real_B)
    rec_B = nets["G_AB"](fake_A)
    rows = [t.cpu() for t in (real_A, fake_B, rec_A, real_B, fake_A, rec_B)]
    save_grid(rows, path)
    for k in NET_KEYS:
        nets[k].train(modes[k])


def format_losses(losses: dict[str, float]) -> str:
    """Format the six losses as one line."""
    return " ".join(f"{k}={losses[k]:.4f}" for k in LOSS_KEYS)


def run_training(
    args: argparse.Namespace,
    device: torch.device,
    nets: dict[str, nn.Module],
    opts: dict[str, torch.optim.Optimizer],
    scheds: dict[str, torch.optim.lr_scheduler.LambdaLR],
    pools: dict[str, ImagePool],
    loader: DataLoader,
    test_batch: dict[str, Any],
    writer: SummaryWriter,
    ckpt_dir: Path,
    out_dir: Path,
    start_epoch: int,
) -> None:
    """Run training epochs with logging, sample grids and checkpoint saves."""
    total_epochs = args.epochs_const + args.epochs_decay
    global_step = start_epoch * len(loader)
    t0 = time.time()
    for epoch in range(start_epoch, total_epochs):
        for i, batch in enumerate(loader):
            if args.max_steps_per_epoch and i >= args.max_steps_per_epoch:
                break
            out = train_step(batch, nets, opts, pools["A"], pools["B"], args)
            global_step += 1
            losses = {k: out[k] for k in LOSS_KEYS}
            if not all(math.isfinite(v) for v in losses.values()):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {global_step}: {losses}")
            if global_step % 50 == 0:
                for k, v in losses.items():
                    writer.add_scalar(f"loss/{k}", v, global_step)
            if global_step % 100 == 0:
                lr = opts["opt_G"].param_groups[0]["lr"]
                print(f"epoch {epoch} step {global_step} {format_losses(losses)} "
                      f"lr_G={lr:.2e} elapsed={time.time() - t0:.1f}s", flush=True)
        scheds["sched_G"].step()
        scheds["sched_D"].step()
        save_sample_grid(test_batch, nets, device, out_dir / f"epoch_{epoch:03d}.png")
        if (epoch + 1) % 5 == 0 or epoch == total_epochs - 1:
            if args.checkpoint_every > 0 and (
                (epoch + 1) % args.checkpoint_every == 0 or epoch == total_epochs - 1
            ):
                save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", nets, opts, scheds, epoch)
            save_checkpoint(ckpt_dir / "latest.pt", nets, opts, scheds, epoch)
            print(f"saved checkpoint epoch {epoch} to {ckpt_dir}", flush=True)
    print(f"training finished: {global_step} steps, epochs {start_epoch}..{total_epochs - 1}, "
          f"{time.time() - t0:.1f}s", flush=True)


def main(argv: list[str] | None = None) -> None:
    """Build everything from config, optionally resume, and train."""
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device()
    args.device = device
    ckpt_dir = Path("checkpoints") / args.run_name
    out_dir = Path("outputs") / args.run_name
    log_dir = Path("runs") / args.run_name
    for d in (ckpt_dir, out_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "device": str(device)}
    (ckpt_dir / "config.json").write_text(json.dumps(config, indent=2))
    print("config:", json.dumps(config), flush=True)

    train_ds = UnpairedDataset(args.data_root, "train", args.img_size)
    test_ds = UnpairedDataset(args.data_root, "test", args.img_size)
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=device.type == "cuda")
    test_batch = next(iter(DataLoader(test_ds, batch_size=4, shuffle=False)))

    nets = dict(zip(NET_KEYS, build_models(
        device, n_blocks=args.n_blocks, ngf=args.ngf, use_checkpoint=args.grad_checkpoint
    )))
    for m in nets.values():
        m.train()
    opts, scheds = build_optimizers(nets, args.lr, args.epochs_const, args.epochs_decay)
    pools = {"A": ImagePool(args.pool_size), "B": ImagePool(args.pool_size)}
    start_epoch = 0
    if args.resume:
        start_epoch = load_checkpoint(args.resume, nets, opts, scheds, device) + 1
        print(f"resumed from {args.resume}; starting at epoch {start_epoch}", flush=True)

    writer = SummaryWriter(log_dir=str(log_dir))
    try:
        run_training(args, device, nets, opts, scheds, pools, loader, test_batch,
                     writer, ckpt_dir, out_dir, start_epoch)
    finally:
        writer.close()


if __name__ == "__main__":
    main()
