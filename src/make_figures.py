"""Generate the seven report figures from real project outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.plot_losses import LOSS_KEYS, parse_log

FIG_DIR = Path("report/figures")
BASELINE_EPOCH = 199


def draw_box(ax, x, y, w, h, text, fc, fs=10.5, bold=False):
    """Draw a rounded labelled box centred at (x, y)."""
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
        fc=fc, ec="#445064", lw=1.2, zorder=2)
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="#1c2430",
            weight="bold" if bold else "normal", zorder=3)


def draw_arrow(ax, xy1, xy2, color="#445064", ls="-", rad=0.0, lw=1.4):
    """Draw a FancyArrowPatch between two axes points."""
    arr = FancyArrowPatch(
        xy1, xy2, arrowstyle="-|>", mutation_scale=14, color=color,
        linestyle=ls, linewidth=lw, connectionstyle=f"arc3,rad={rad}",
        shrinkA=2, shrinkB=2, zorder=1)
    ax.add_patch(arr)


def fig_cycles() -> None:
    """Figure 1: the A->B->A and B->A->B cycles with generators and discriminators."""
    fig = plt.figure(figsize=(14, 8.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14)
    ax.set_ylim(0.4, 11.2)
    ax.axis("off")
    ax.text(7, 10.85, "CycleGAN: two unpaired translation cycles and four networks",
            ha="center", va="center", fontsize=15, weight="bold")
    rows = [
        {"y": 8.8, "real": "Real A\n(Russian Blue)", "g1": "G_AB", "g2": "G_BA",
         "fake": "Fake B", "rec": "Rec A", "d": "D_B", "dtext": "LSGAN: real B vs fake B",
         "cyc": "Cycle loss: L1(rec_A, real_A)", "dir": "A -> B -> A",
         "real_c": "#dbe7ff", "fake_c": "#ffe3c2", "d_y": 10.1, "d_below": False,
         "arc_y": 8.38, "label_y": 7.55, "title_y": 9.85},
        {"y": 4.3, "real": "Real B\n(Grumpy Cat)", "g1": "G_BA", "g2": "G_AB",
         "fake": "Fake A", "rec": "Rec B", "d": "D_A", "dtext": "LSGAN: real A vs fake A",
         "cyc": "Cycle loss: L1(rec_B, real_B)", "dir": "B -> A -> B",
         "real_c": "#ffe3c2", "fake_c": "#dbe7ff", "d_y": 3.0, "d_below": True,
         "arc_y": 4.72, "label_y": 6.05, "title_y": 4.85},
    ]
    for r in rows:
        y = r["y"]
        ax.text(0.25, r["title_y"] - (0.0 if r["d_below"] else -0.25), r["dir"],
                fontsize=11.5, weight="bold", color="#445064")
        draw_box(ax, 1.35, y, 1.7, 0.72, r["real"], r["real_c"], fs=9.5)
        draw_box(ax, 3.65, y, 1.5, 0.72, r["g1"], "#d6f5e3", fs=11, bold=True)
        draw_box(ax, 6.0, y, 1.7, 0.72, r["fake"], r["fake_c"], fs=10)
        draw_box(ax, 8.35, y, 1.5, 0.72, r["g2"], "#d6f5e3", fs=11, bold=True)
        draw_box(ax, 10.7, y, 1.7, 0.72, r["rec"], r["real_c"], fs=10)
        for x1, x2 in ((2.2, 2.9), (4.4, 5.15), (6.85, 7.6), (9.1, 9.85)):
            draw_arrow(ax, (x1, y), (x2, y))
        draw_box(ax, 6.0, r["d_y"], 1.5, 0.45, r["d"], "#fbd7e2", fs=10.5, bold=True)
        if r["d_below"]:
            draw_arrow(ax, (6.0, y - 0.36), (6.0, r["d_y"] + 0.24), ls="--")
        else:
            draw_arrow(ax, (6.0, y + 0.36), (6.0, r["d_y"] - 0.24), ls="--")
        ax.text(6.95, r["d_y"], r["dtext"], ha="left", va="center", fontsize=8.8, color="#445064")
        # dashed cycle-consistency feedback arc from Rec back to Real
        if r["d_below"]:
            # arc above bottom row: endpoints on top edge, bow upward
            draw_arrow(ax, (10.7 - 0.5, y + 0.36), (1.35 + 0.5, y + 0.36),
                       color="#6a4c93", ls="--", rad=0.22)
        else:
            # arc below top row: endpoints on bottom edge, bow downward
            draw_arrow(ax, (10.7 - 0.5, y - 0.36), (1.35 + 0.5, y - 0.36),
                       color="#6a4c93", ls="--", rad=-0.22)
        ax.text(6.0, r["label_y"], r["cyc"], ha="center", va="center", fontsize=10,
                color="#6a4c93")
    ax.text(7.0, 1.45,
            "Adversarial (LSGAN): D_A scores real_A vs fake_A; D_B scores real_B vs fake_B",
            ha="center", va="center", fontsize=9.5, color="#1c2430")
    ax.text(7.0, 0.95,
            "Cycle: lambda_cyc * (L1(rec_A, real_A) + L1(rec_B, real_B));   "
            "Identity: lambda_id * (L1(G_AB(real_B), real_B) + L1(G_BA(real_A), real_A))",
            ha="center", va="center", fontsize=9.5, color="#1c2430")
    ax.text(7.0, 0.55, "G_AB maps A -> B (Russian Blue -> Grumpy Cat); G_BA maps B -> A",
            ha="center", va="center", fontsize=9, color="#445064")
    fig.savefig(FIG_DIR / "fig1_cyclegan_cycles.png", dpi=140)
    plt.close(fig)


def stack_diagram(blocks: list[tuple[str, str, str]], title: str, footer: str, path: Path) -> None:
    """Draw a vertical architecture stack with arrows between blocks."""
    n = len(blocks)
    fig = plt.figure(figsize=(13.5, 1.25 * n + 2.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    top = n * 1.25 + 2.1
    ax.set_ylim(0, top)
    ax.axis("off")
    ax.text(5, top - 0.45, title, ha="center", va="center", fontsize=15, weight="bold")
    for i, (heading, detail, color) in enumerate(blocks):
        y = (n - i) * 1.25 + 0.45
        draw_box(ax, 5, y, 9.3, 0.92, "", color)
        ax.text(5, y + 0.18, heading, ha="center", va="center", fontsize=10.8, weight="bold")
        ax.text(5, y - 0.2, detail, ha="center", va="center", fontsize=9.2, color="#36465a")
        if i < n - 1:
            draw_arrow(ax, (5, y - 0.47), (5, y - 0.77))
    ax.text(5, 0.55, footer, ha="center", va="center", fontsize=9.5, color="#445064")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_generator() -> None:
    """Figure 2: ResNet generator architecture block diagram."""
    blocks = [
        ("Input: 3 x 256 x 256", "RGB image normalized to [-1, 1]", "#e9edf2"),
        ("ReflectionPad2d(3) -> Conv2d 7x7 (3 -> 64) -> InstanceNorm2d -> ReLU", "64 x 256 x 256", "#d9f2e3"),
        ("Conv2d 3x3, stride 2 (64 -> 128) -> InstanceNorm2d -> ReLU", "128 x 128 x 128", "#d9f2e3"),
        ("Conv2d 3x3, stride 2 (128 -> 256) -> InstanceNorm2d -> ReLU", "256 x 64 x 64", "#d9f2e3"),
        ("9x ResBlock(256)", "ReflectionPad2d(1) -> Conv2d 3x3 -> IN -> ReLU -> ReflectionPad2d(1) -> Conv2d 3x3 -> IN, residual add  |  256 x 64 x 64", "#d6e9fb"),
        ("Upsample x2 (nearest) -> Conv2d 3x3 (256 -> 128) -> InstanceNorm2d -> ReLU", "128 x 128 x 128", "#d9f2e3"),
        ("Upsample x2 (nearest) -> Conv2d 3x3 (128 -> 64) -> InstanceNorm2d -> ReLU", "64 x 256 x 256", "#d9f2e3"),
        ("ReflectionPad2d(3) -> Conv2d 7x7 (64 -> 3) -> Tanh", "Output: 3 x 256 x 256 in [-1, 1]", "#e9edf2"),
    ]
    stack_diagram(blocks,
                  "ResNet generator (src/models.py, ngf=64, n_blocks=9)",
                  "Total parameters: 11,378,179.  Convs 1 and 8 use 7x7 kernels with reflection padding; "
                  "the two stride-2 convs reach 64x64, and two nearest-neighbour upsample+conv stages restore 256x256.",
                  FIG_DIR / "fig2_generator_architecture.png")


def fig_discriminator() -> None:
    """Figure 3: PatchGAN discriminator architecture block diagram."""
    blocks = [
        ("Input: 3 x 256 x 256", "real or generated image in [-1, 1]", "#e9edf2"),
        ("Conv2d 4x4, stride 2 (3 -> 64) -> LeakyReLU(0.2)", "64 x 128 x 128", "#d9f2e3"),
        ("Conv2d 4x4, stride 2 (64 -> 128) -> InstanceNorm2d -> LeakyReLU(0.2)", "128 x 64 x 64", "#d9f2e3"),
        ("Conv2d 4x4, stride 2 (128 -> 256) -> InstanceNorm2d -> LeakyReLU(0.2)", "256 x 32 x 32", "#d9f2e3"),
        ("Conv2d 4x4, stride 1 (256 -> 512) -> InstanceNorm2d -> LeakyReLU(0.2)", "512 x 31 x 31", "#d9f2e3"),
        ("Conv2d 4x4, stride 1 (512 -> 1)", "Output: 1 x 30 x 30 patch scores", "#e9edf2"),
    ]
    stack_diagram(blocks,
                  "PatchGAN discriminator (src/models.py, ndf=64)",
                  "Total parameters: 2,764,737.  Each of the 30x30 output values scores a 70x70 input patch; "
                  "trained with LSGAN MSE loss against targets of ones (real) and zeros (fake).",
                  FIG_DIR / "fig3_discriminator_architecture.png")


def fig_losses() -> None:
    """Figure 4: baseline training loss curves parsed from the real training log."""
    steps, losses = parse_log(Path("outputs/baseline/train.log"))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, key in zip(axes.flat, LOSS_KEYS):
        ax.plot(steps, losses[key], linewidth=1.1)
        ax.set_title(key)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        ax.text(0.99, 0.95, f"final {losses[key][-1]:.4f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5, color="#445064")
    fig.suptitle("Baseline training losses (200 epochs, 38,600 steps, logged every 100 steps)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_training_losses.png", dpi=130)
    plt.close(fig)


def fig_sample_grids() -> None:
    """Figure 5: sample grids of the best run (baseline) in both directions."""
    a2b = np.asarray(Image.open("outputs/eval/grid_A2B.png").convert("RGB"))
    b2a = np.asarray(Image.open("outputs/eval/grid_B2A.png").convert("RGB"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 13.5))
    panels = [
        (axes[0], a2b, "A -> B: Russian Blue -> Grumpy Cat (8 test images)"),
        (axes[1], b2a, "B -> A: Grumpy Cat -> Russian Blue (8 test images)"),
    ]
    for ax, img, title in panels:
        ax.imshow(img)
        ax.set_title(title, fontsize=11, pad=24)
        ax.text(0.5, 1.012, "original  |  translated  |  reconstructed", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=9.5, color="#445064")
        ax.axis("off")
    fig.suptitle("Baseline (best run) sample grids: original | translated | reconstructed", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIG_DIR / "fig5_sample_grids.png", dpi=120)
    plt.close(fig)


def fig_experiments() -> None:
    """Figure 6: grouped FID bar chart for the Step 5.5 short experiments."""
    runs = ["ref_short", "no_identity", "cyc5", "cyc15", "no_pool", "blocks6"]
    labels = ["ref_short\n(defaults)", "no_identity\n(lambda_id=0)", "cyc5\n(5 / 2.5)",
              "cyc15\n(15 / 7.5)", "no_pool\n(pool_size=0)", "blocks6\n(n_blocks=6)"]
    fid_a, fid_b = [], []
    for run in runs:
        data = json.loads(Path(f"outputs/eval/exp_{run}/fid.json").read_text())
        fid_a.append(data["A2B_vs_trainB"])
        fid_b.append(data["B2A_vs_trainA"])
    x = np.arange(len(runs))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    bars_a = ax.bar(x - width / 2, fid_a, width, label="A -> B (FID vs trainB, 193 imgs)", color="#4c7bd9")
    bars_b = ax.bar(x + width / 2, fid_b, width, label="B -> A (FID vs trainA, 78 imgs)", color="#e08a3c")
    for bars in (bars_a, bars_b):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("FID (lower is better)")
    ax.set_ylim(0, max(fid_a + fid_b) * 1.16)
    ax.set_title("Step 5.5 short experiments (40 epochs, 128x128): FID per configuration")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.5, 0.015,
             "Full baseline (200 epochs, 256x256, different schedule, not shown): A->B vs trainB = 119.1, "
             "B->A vs trainA = 113.3",
             ha="center", fontsize=9, color="#445064")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / "fig6_experiment_fid.png", dpi=130)
    plt.close(fig)


def fig_failures() -> None:
    """Figure 7: grid of the documented failure cases with captions."""
    failures = [
        ("A2B", "Russian_Blue_14_cat0.png", "red/green blotches, overexposed eyes"),
        ("A2B", "Russian_Blue_203_cat0.png", "smeared face, asymmetric eyes, colour bleed"),
        ("A2B", "Russian_Blue_244_cat0.png", "blurry, glowing eye, melted whiskers/ears"),
        ("A2B", "Russian_Blue_36_cat0.png", "white glare, mostly colour-only change"),
        ("A2B", "Russian_Blue_47_cat0.png", "double-face ghosting, edge artefacts"),
        ("B2A", "C5j0CC9U4AAOXAX_cat0.png", "ghostly double exposure, ring-like eyes"),
        ("B2A", "DEeSs4JVYAAAPGi_cat0.png", "ghosted face, duplicated eye outlines"),
        ("B2A", "DPVM9tqUMAEqV0S_cat0.png", "smeared soft face, uneven eyes"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 11))
    for ax, (direction, name, note) in zip(axes.flat, failures):
        img = Image.open(Path("outputs/failures") / name).convert("RGB").resize((256, 256))
        ax.imshow(np.asarray(img))
        ax.set_title(f"{name}\n({direction}) {note}", fontsize=8.5)
        ax.axis("off")
    fig.suptitle("Baseline failure cases on the test set (outputs/failures/)", fontsize=14)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.02, wspace=0.04, hspace=0.22)
    fig.savefig(FIG_DIR / "fig7_failures.png", dpi=120)
    plt.close(fig)


def main() -> None:
    """Create all seven report figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_cycles()
    fig_generator()
    fig_discriminator()
    fig_losses()
    fig_sample_grids()
    fig_experiments()
    fig_failures()
    for path in sorted(FIG_DIR.glob("fig*.png")):
        with Image.open(path) as im:
            im.verify()
        print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
